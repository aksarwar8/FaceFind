"""Check published research hashes and optionally the local historical/model inventory."""
from argparse import ArgumentParser
from hashlib import file_digest
import json
from pathlib import Path


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def verify_entries(root, entries, *, optional_models=False):
    checked, missing = 0, []
    root = root.resolve()
    for name, expected in entries.items():
        path = (root/name).resolve()
        if not path.is_relative_to(root) or len(expected) != 64:
            raise ValueError(f"Invalid checksum entry: {name}")
        if optional_models and name.startswith("data/") and not path.exists():
            missing.append(name)
        elif digest(path) != expected:
            raise ValueError(f"SHA-256 mismatch: {name}")
        else:
            checked += 1
    return {"checked": checked, "unavailable": missing}


def verify(root, *, local=False):
    research = root/"docs/research"
    pins = lambda name: {line for line in (root/name).read_text().splitlines() if "==" in line}
    if pins("requirements-runtime.txt") != {pin for pin in pins("requirements.txt") if not pin.startswith("pytest==")}:
        raise ValueError("Runtime dependency pins differ from the historical app environment")
    result = {}
    for phase in (7, 8, 9, 10):
        directory = research/f"phase{phase}"
        register = directory/"checksums.json"
        entries = read(register)["files"]
        if set(entries) != {p.name for p in directory.iterdir() if p.is_file() and p != register}:
            raise ValueError(f"Unlisted or missing Phase {phase} evidence files")
        result[f"phase_{phase}"] = verify_entries(directory, entries)
    baseline = read(research/"roadmap-baseline.json")
    if local:
        result["historical"] = verify_entries(root, baseline["historical_artifacts"])
        result["model_assets"] = verify_entries(root, baseline["model_hashes"], optional_models=True)
        result["unchanged_runtime"] = verify_entries(root, {key: value for key, value in
            baseline["runtime_sources"].items() if key not in ("app.py", "api/routes.py", "api/images.py",
                                                              "api/upload_route.py")})
        exported = read(research/"phase8/export.json")
        entries = {f"data/benchmarks/phase8/exports/{task}.onnx": row["onnx_sha256"]
                   for task, row in exported["models"].items()}
        trained = read(research/"phase8/frozen.json")
        entries.update({f"data/benchmarks/phase8/runs/{name}/best.pt": row["checkpoint_sha256"]
                        for name, row in trained["runs"].items()})
        result["phase8_weights_and_exports"] = verify_entries(root, entries)
    else:
        result["bundled_models"] = verify_entries(root, {key: value for key, value in baseline["model_hashes"].items()
                                                         if key.startswith("models/")})
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true")
    opts = parser.parse_args()
    print(json.dumps(verify(Path.cwd(), local=opts.local), indent=2))
