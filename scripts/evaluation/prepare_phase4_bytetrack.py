"""Prepare the pinned upstream tracking-only package without YOLOX or PyTorch."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess


COMMIT = "d1bf0191adff59bc8fcfeaa0b33d3d1642552a99"


def prepare(checkout, destination):
    def read(name):
        return subprocess.check_output(["git", "-C", str(checkout), "show", f"{COMMIT}:{name}"]).decode()

    files = {name: read("yolox/tracker/" + name) for name in
             ("byte_tracker.py", "matching.py", "kalman_filter.py", "basetrack.py")}
    for name, source in files.items():
        source = source.replace("from yolox.tracker import", "from . import")
        source = source.replace("import torch\n", "").replace("import torch.nn.functional as F\n", "")
        source = source.replace("np.float)", "np.float64)").replace("np.float,", "np.float64,")
        files[name] = source.replace("from cython_bbox import bbox_overlaps as bbox_ious",
                                     "from video_tracking.bytetrack import inclusive_iou as bbox_ious")
    files["LICENSE"] = read("LICENSE")
    files["__init__.py"] = f'"""FoundationVision ByteTrack compatibility build, {COMMIT}."""\n'
    package = destination / "facefind_bytetrack_reference"
    package.mkdir(parents=True)
    for name, source in files.items():
        (package / name).write_text(source, encoding="utf-8")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare(args.checkout, args.destination)
