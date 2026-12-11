"""Train and freeze independently scored CPU/GPU research experiments."""
from argparse import ArgumentParser
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
import json

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from generic_vision.data import CLASSES, Objects, digest
from generic_vision.metrics import confusion, summarize
from generic_vision.models import build, segmentation_loss
from visual_quality.artifacts import save_json


@dataclass(frozen=True)
class Config:
    task: str
    size: int = 64
    augment: bool = True
    loss: str = "bce_dice"
    encoder: str | None = None
    frozen: bool = False
    epochs: int = 14
    patience: int = 6
    batch: int = 16
    seed: int = 8081
    lr: float = .002
    decay: float = .0001

    def __post_init__(self):
        if (self.task not in ("classification", "segmentation") or not 16 <= self.size <= 512
                or self.size % 8 or not 1 <= self.batch <= 256 or not 1 <= self.epochs <= 1000
                or not 1 <= self.patience <= self.epochs or not 0 < self.lr <= .1
                or not 0 <= self.decay <= 1 or self.loss not in ("bce", "bce_dice")
                or self.frozen and not self.encoder):
            raise ValueError("Invalid Phase 8 training configuration")


def loader(data, config, *, training=False):
    generator = torch.Generator().manual_seed(config.seed+data.epoch)
    return DataLoader(data, batch_size=config.batch, shuffle=training, generator=generator, num_workers=0)


def predictions(logits, task):
    return (logits >= 0).to(torch.int64) if task == "segmentation" else logits.argmax(1)


def batch_loss(logits, targets, config):
    return (F.cross_entropy(logits, targets) if config.task == "classification"
            else segmentation_loss(logits, targets, config.loss))


def epoch(model, batches, config, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    if config.frozen:
        model.encoder.eval()
    matrix = np.zeros((2, 2) if config.task == "segmentation" else (len(CLASSES),)*2, dtype=np.int64)
    total, samples = 0., 0
    with torch.set_grad_enabled(training):
        for x, y in batches:
            x, y = x.to(device, memory_format=torch.channels_last), y.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = batch_loss(logits, y, config)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            if training:
                loss.backward()
                optimizer.step()
            pred = predictions(logits.detach(), config.task).cpu().numpy()
            matrix += confusion(y.cpu().numpy(), pred, len(matrix), ignore=config.task == "segmentation")
            total += float(loss.detach())*len(x)
            samples += len(x)
    return {"loss": total/samples, **summarize(matrix)}


def checkpoint(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_local(path):
    path = Path(path)
    if not path.is_file() or path.stat().st_size > 32*2**20:
        raise ValueError("Expected bounded local trusted checkpoint")
    return torch.load(path, map_location="cpu", weights_only=True)


def focus(metrics, task):
    return metrics["iou"][1] if task == "segmentation" else metrics["macro_f1"]


def counts(model):
    return {"total": sum(p.numel() for p in model.parameters()),
            "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad)}


def train(root, runs, name, config, device, *, resume=False):
    path = runs/name
    path.mkdir(parents=True, exist_ok=resume)
    binding = {"config": asdict(config), "manifest_sha256": digest(root/"manifest.json"),
               "pretrained_sha256": digest(runs/config.encoder/"best.pt") if config.encoder else None}
    binding_path = path/"binding.json"
    if binding_path.exists():
        if json.loads(binding_path.read_bytes()) != binding:
            raise ValueError("Resume settings or frozen source changed")
    else:
        save_json(binding_path, binding)
    torch.manual_seed(config.seed)
    model = build(config.task)
    if config.encoder:
        pretrained = load_local(runs/config.encoder/"best.pt")
        if pretrained["binding"]["manifest_sha256"] != binding["manifest_sha256"]:
            raise ValueError("Transfer source must use the frozen training cohort")
        model.encoder.load_state_dict({k.removeprefix("encoder."): v for k, v in pretrained["weights"].items()
                                       if k.startswith("encoder.")})
    if config.frozen:
        model.encoder.requires_grad_(False)
    model.to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                                  lr=config.lr, weight_decay=config.decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config.epochs)
    initial_encoder = {k: p.detach().cpu().clone() for k, p in model.encoder.named_parameters()}
    history, best, best_epoch = [], -1., 0
    if resume and (path/"last.pt").is_file():
        state = load_local(path/"last.pt")
        if state["binding"] != binding:
            raise ValueError("Resume settings or frozen source changed")
        model.load_state_dict(state["weights"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        history, best, best_epoch = state["history"], state["best"], state["best_epoch"]
    training = Objects(root, "train", config.task, config.size, augment=config.augment, seed=config.seed)
    validation = Objects(root, "val", config.task, config.size)
    started = perf_counter()
    for number in range(len(history)+1, config.epochs+1):
        if number-best_epoch > config.patience and best_epoch:
            break
        training.epoch = number
        train_row = epoch(model, loader(training, config, training=True), config, device, optimizer)
        val_row = epoch(model, loader(validation, config), config, device)
        history.append({"epoch": number, "lr": optimizer.param_groups[0]["lr"],
                        "train": train_row, "validation": val_row})
        schedule.step()
        score = focus(val_row, config.task)
        if score > best:
            best, best_epoch = score, number
            checkpoint(path/"best.pt", {"weights": model.state_dict(), "binding": binding, "epoch": number})
        checkpoint(path/"last.pt", {"weights": model.state_dict(), "binding": binding, "history": history,
                                    "optimizer": optimizer.state_dict(), "schedule": schedule.state_dict(),
                                    "best": best, "best_epoch": best_epoch})
        print(f"{name} {number}/{config.epochs} val={score:.4f}", flush=True)
    selected = load_local(path/"best.pt")
    changed = sum(int((p != selected["weights"]["encoder."+k]).sum()) for k, p in initial_encoder.items())
    result = {"name": name, **binding, "history": history, "selected_epoch": best_epoch,
              "validation_metric": best, "parameters": counts(model), "encoder_values_changed": changed,
              "checkpoint_sha256": digest(path/"best.pt"), "checkpoint_bytes": (path/"best.pt").stat().st_size,
              "wall_seconds_this_invocation": perf_counter()-started, "device": str(device)}
    if not (path/"training.json").exists():
        save_json(path/"training.json", result)
    return result


def plan(root, runs, device, epochs, batch, *, resume=False):
    runs.mkdir(parents=True, exist_ok=True)
    config = dict(epochs=epochs, patience=min(6, epochs), batch=batch)
    finished = {}

    def run(name, task, **kwargs):
        settings = Config(task, **config, **kwargs)
        log = runs/name/"training.json"
        if resume and log.exists():
            result = json.loads(log.read_bytes())
            if (result["config"] != asdict(settings) or result["manifest_sha256"] != digest(root/"manifest.json")
                    or result["checkpoint_sha256"] != digest(runs/name/"best.pt")):
                raise ValueError(f"Existing experiment binding changed: {name}")
        else:
            result = train(root, runs, name, settings, device, resume=resume)
        finished[name] = result
        return result

    seg = "segmentation"
    a = run("unet_bce", seg, loss="bce")
    b = run("unet_dice", seg)
    pretrained = max((a,b), key=lambda row: row["validation_metric"])["name"]
    run("unet_noaug", seg, augment=False)
    run("unet_80", seg, size=80)
    cls = "classification"
    run("cnn_scratch", cls)
    run("cnn_noaug", cls, augment=False)
    run("cnn_frozen", cls, encoder=pretrained, frozen=True)
    run("cnn_finetune", cls, encoder=pretrained)
    run("unet_transfer", seg, encoder="cnn_scratch")
    selected = {task: max((row for row in finished.values() if row["config"]["task"] == task),
                          key=lambda row: row["validation_metric"])["name"] for task in (cls, seg)}
    save_json(runs/"frozen.json", {"schema": 1, "selected": selected,
                                   "manifest_sha256": digest(root/"manifest.json"), "runs": finished})


def init_device(name, threads):
    if not 1 <= threads <= 32:
        raise ValueError("Set 1–32 CPU threads")
    torch.set_num_threads(threads)
    cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True)
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but PyTorch reports it unavailable")
    return device


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--epochs", default=14, type=int)
    parser.add_argument("--batch", default=16, type=int)
    parser.add_argument("--threads", default=3, type=int)
    parser.add_argument("--resume", action="store_true")
    opts = parser.parse_args()
    plan(opts.root, opts.runs, init_device(opts.device, opts.threads), opts.epochs, opts.batch, resume=opts.resume)
