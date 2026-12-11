"""Small independent reliability models with JSON-compatible parameters."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


EPSILON = 1e-7
RULE = {
    "crop_tenengrad": 1, "crop_p90_p10": 1, "crop_dark_fraction": -1,
    "crop_bright_fraction": -1, "box_fraction": 1, "crop_noise_proxy": -1,
}


@dataclass(frozen=True)
class Samples:
    split: str
    sources: tuple
    rows: tuple
    labels: tuple

    def __post_init__(self):
        if not len(self.sources) == len(self.rows) == len(self.labels) or not self.rows:
            raise ValueError("Expected nonempty aligned sample rows")
        if not set(self.labels) <= {0, 1}:
            raise ValueError("Expected binary correctness labels")

    def matrix(self, features):
        values = np.array([[row[name] for name in features] for row in self.rows], dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite model input")
        return values


def require_split(samples, split, *earlier):
    if samples.split != split or any(set(samples.sources) & set(prior.sources) for prior in earlier):
        raise ValueError(f"Expected isolated {split} sources")


def standardize(values):
    mean = values.mean(axis=0)
    scale = values.std(axis=0)
    return mean, np.where(scale > 1e-12, scale, 1.)


def binary_loss(logits, labels):
    return float(np.mean(np.logaddexp(0, logits) - labels * logits))


def as_logits(probabilities):
    return logit(np.clip(probabilities, EPSILON, 1 - EPSILON))


def fit_logistic(x, labels, penalty):
    labels = np.asarray(labels, dtype=np.float64)
    if len(np.unique(labels)) != 2:
        raise ValueError("Both outcomes are required for logistic fitting")

    def objective(weights):
        z = x @ weights[:-1] + weights[-1]
        error = expit(z) - labels
        return (binary_loss(z, labels) + penalty/2 * (weights[:-1] @ weights[:-1]),
                np.r_[x.T @ error / len(x) + penalty * weights[:-1], error.mean()])

    solution = minimize(objective, np.zeros(x.shape[1] + 1), method="L-BFGS-B", jac=True,
                        options={"maxiter": 500, "gtol": 1e-8, "ftol": 1e-12})
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution.x


def make_mlp(inputs, width):
    import torch
    return torch.nn.Sequential(torch.nn.Linear(inputs, width), torch.nn.ReLU(), torch.nn.Linear(width, 1))


def fit_mlp(x, labels, dx, dev_labels, width):
    import torch

    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5052)
        model = make_mlp(x.shape[1], width)
    train_x, train_y, dev_x, dev_y = [torch.tensor(a, dtype=torch.float32)
                                     for a in (x, labels, dx, dev_labels)]
    optimizer = torch.optim.Adam(model.parameters(), lr=.005, weight_decay=.001)
    loss = torch.nn.BCEWithLogitsLoss()
    generator = torch.Generator().manual_seed(5053)
    history, best = [], None
    for epoch in range(1, 101):
        model.train()
        for indices in torch.randperm(len(x), generator=generator).split(128):
            optimizer.zero_grad()
            loss(model(train_x[indices]).flatten(), train_y[indices]).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            train_loss = loss(model(train_x).flatten(), train_y).item()
            dev_loss = loss(model(dev_x).flatten(), dev_y).item()
        history.append({"epoch": epoch, "train_loss": train_loss, "development_loss": dev_loss})
        if best is None or dev_loss < best["development_loss"] - 1e-6:
            best = {**history[-1], "tensors": {key: val.tolist() for key, val in model.state_dict().items()}}
        if epoch - best["epoch"] >= 12:
            break
    return best, history


def train_models(training, development, groups):
    require_split(training, "train")
    require_split(development, "development", training)
    if set(training.labels) != {0, 1} or set(development.labels) != {0, 1}:
        raise ValueError("Both outcomes are needed for training and development")
    models = {"raw": {"type": "raw", "features": ["confidence"]},
              "rule": {"type": "rule", "features": list(RULE),
                       "reference": np.quantile(training.matrix(RULE), np.linspace(0, 1, 101), axis=0).T.tolist()}}
    trials = {}
    for group, features in groups.items():
        x, dx = training.matrix(features), development.matrix(features)
        mean, scale = standardize(x)
        x, dx = (x - mean) / scale, (dx - mean) / scale
        shared = {"features": list(features), "mean": mean.tolist(), "scale": scale.tolist()}
        candidates = []
        for penalty in (.001, .01, .1):
            weights = fit_logistic(x, training.labels, penalty)
            dev_loss = binary_loss(dx @ weights[:-1] + weights[-1], np.asarray(development.labels))
            candidates.append({"type": "logistic", **shared, "penalty": penalty,
                               "weights": weights.tolist(), "development_loss": dev_loss})
        models[f"logistic_{group}"] = min(candidates, key=lambda a: a["development_loss"])
        trials[f"logistic_{group}"] = [{k: row[k] for k in ("penalty", "development_loss")} for row in candidates]
        candidates = []
        histories = []
        for width in (8, 16):
            best, trace = fit_mlp(x, training.labels, dx, development.labels, width)
            candidates.append({"type": "mlp", **shared, "width": width, **best})
            histories.append({"width": width, "best_epoch": best["epoch"], "history": trace})
        models[f"mlp_{group}"] = min(candidates, key=lambda a: a["development_loss"])
        trials[f"mlp_{group}"] = histories
    return models, trials


def predict_logits(model, x):
    kind = model["type"]
    if kind == "raw":
        return as_logits(x[:, 0])
    if kind == "rule":
        ranks = []
        for col, reference, direction in zip(x.T, model["reference"], RULE.values()):
            reference = np.asarray(reference)
            lower = np.searchsorted(reference, col, side="left")
            upper = np.searchsorted(reference, col, side="right")
            ranks.append(.5 + direction * ((lower + upper) / (2 * len(reference)) - .5))
        return as_logits(np.mean(ranks, axis=0))
    scaled = (x - model["mean"]) / model["scale"]
    if kind == "logistic":
        weights = np.asarray(model["weights"])
        return scaled @ weights[:-1] + weights[-1]
    if kind != "mlp":
        raise ValueError("Unknown reliability model")
    weights = model["tensors"]
    hidden = np.maximum(scaled @ np.asarray(weights["0.weight"]).T + weights["0.bias"], 0.)
    return (hidden @ np.asarray(weights["2.weight"]).T + weights["2.bias"]).ravel()


def probability(model, x):
    return x[:, 0].copy() if model["type"] == "raw" else expit(predict_logits(model, x))
