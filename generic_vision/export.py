"""Export selected generic models and measure CPU parity and runtime."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
import json

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch

from generic_vision.data import Objects, digest, source_image, transform
from generic_vision.evaluate import checked_model
from generic_vision.train import init_device
from scripts.evaluation.benchmark_phase3 import get_peak
from visual_quality.artifacts import save_json


def timers(call, images):
    for image in images[:4]:
        call(image)
    durations = []
    for image in images:
        start = perf_counter()
        call(image)
        durations.append((perf_counter()-start)*1000)
    return {"mean_ms": float(np.mean(durations)), "p50_ms": float(np.percentile(durations, 50)),
            "p95_ms": float(np.percentile(durations, 95)), "images_per_second": len(durations)*1000/sum(durations),
            "images": len(durations)}


def session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


@torch.inference_mode()
def export(root, runs, dest):
    frozen = json.loads((runs/"frozen.json").read_bytes())
    if frozen["manifest_sha256"] != digest(root/"manifest.json"):
        raise ValueError("Export data do not match the frozen study")
    dest.mkdir(parents=True, exist_ok=False)
    records = {}
    for task, name in frozen["selected"].items():
        start = perf_counter()
        model, config = checked_model(runs, frozen["runs"][name])
        torch_cold = (perf_counter()-start)*1000
        data = Objects(root, "test", task, config.size)
        path = dest/f"{task}.onnx"
        x = torch.stack([data[i][0] for i in range(4)])
        torch.onnx.export(model, x[:1], path, input_names=["rgb"], output_names=["logits"],
                          dynamic_axes={"rgb": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17, dynamo=False)
        onnx.checker.check_model(str(path), full_check=True)
        start = perf_counter()
        runtime = session(path)
        ort_cold = (perf_counter()-start)*1000

        def forward(item):
            return runtime.run(["logits"], {"rgb": item.numpy()})[0]

        n = len(data)
        images = [data[i][0][None] for i in range(n)]
        outputs, max_error, same_decisions = {}, 0., True
        for batch_size in (1, 4):
            for i in range(0, n, batch_size):
                sample = torch.cat(images[i:i+batch_size])
                pytorch, exported = model(sample).numpy(), forward(sample)
                max_error = max(max_error, float(np.max(np.abs(pytorch-exported))))
                if task == "classification":
                    a, b = [np.argsort(-value, axis=1, kind="stable") for value in (pytorch, exported)]
                else:
                    a, b = pytorch >= 0, exported >= 0
                same_decisions = same_decisions and bool(np.array_equal(a,b))
            outputs[str(batch_size)] = list(exported.shape[1:])
        if max_error > 1e-4 or not same_decisions:
            raise ValueError(f"{task} failed inference parity ({max_error=}, {same_decisions=})")
        records[task] = {"experiment": name, "onnx_sha256": digest(path), "onnx_bytes": path.stat().st_size,
                         "checkpoint_sha256": frozen["runs"][name]["checkpoint_sha256"], "size": config.size,
                         "onnx_cold_ms": ort_cold, "torch_cold_ms": torch_cold, "max_abs_error": max_error,
                         "full_ranking_or_pixel_decisions_equal": same_decisions, "output_shapes": outputs,
                         "onnx": timers(forward, images), "torch": timers(model, images)}
    save_json(dest/"export.json", {"models": records, "onnxruntime": ort.__version__, "torch": str(torch.__version__),
                                  "opencv": cv2.__version__, "threads": 3, "process_peak_bytes": get_peak(),
                                  "scope": "one process for both backends and both models, CPU model-only warm runs"})


def predict(onnx_path, image_path, task, out):
    model = session(onnx_path)
    spec = model.get_inputs()[0]
    size = spec.shape[-1]
    if spec.shape[1:] != [3, size, size] or not isinstance(size, int):
        raise ValueError("Unsupported fixed spatial ONNX input")
    image = source_image(image_path.read_bytes())
    tensor, _ = transform(image, None, size)
    logits = model.run(["logits"], {"rgb": tensor[None].numpy()})[0][0]
    if task == "classification" and logits.shape == (4,):
        from generic_vision.data import CLASSES
        return {"label": CLASSES[int(np.argmax(logits))], "class_logits": dict(zip(CLASSES, logits.tolist(), strict=True))}
    if task != "segmentation" or logits.shape != (size, size) or out is None:
        raise ValueError("Segmentation requires matching logits and an output mask path")
    raster = cv2.resize((logits >= 0).astype(np.uint8)*255, image.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    success, png = cv2.imencode(".png", raster)
    if not success:
        raise OSError("Could not encode PNG mask")
    with out.open("xb") as stream:
        stream.write(png.tobytes())
    return {"mask": out.name, "height": raster.shape[0], "width": raster.shape[1]}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    exp = sub.add_parser("export")
    for name in ("root", "runs", "destination"):
        exp.add_argument(name, type=Path)
    demo = sub.add_parser("predict")
    demo.add_argument("onnx", type=Path)
    demo.add_argument("image", type=Path)
    demo.add_argument("task", choices=("classification", "segmentation"))
    demo.add_argument("--mask", type=Path)
    args = parser.parse_args()
    init_device("cpu", 3)
    if args.command == "export":
        export(args.root, args.runs, args.destination)
    else:
        print(json.dumps(predict(args.onnx, args.image, args.task, args.mask)))
