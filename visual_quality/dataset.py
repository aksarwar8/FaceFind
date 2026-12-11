"""COCO source selection and deterministic, single-factor raster degradations."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import cv2
import numpy as np


CLASSES = ("dog", "cat", "car", "clock", "bottle", "keyboard")
SPLITS = ("train", "development", "calibration", "test")
QUOTAS = (9, 4, 5, 6)
ROOT = "https://s3.amazonaws.com/images.cocodataset.org"
LEVELS = {
    "gaussian": (.8, 2., 5.),
    "motion": (5, 13, 25),
    "resolution": (.65, .35, .15),
    "underexposure": (.75, .50, .25),
    "overexposure": (1.25, 1.65, 2.25),
    "contrast": (.80, .55, .30),
    "noise": (5., 15., 35.),
    "jpeg": (65, 30, 10),
    "occlusion": (.20, .45, .70),
}


def stable_seed(*parts):
    return int.from_bytes(sha256("/".join(map(str, parts)).encode()).digest()[:8], "big")


def verify_isolation(rows):
    """Check group membership across all splits, including duplicate source bytes."""
    seen = {}
    for row in rows:
        if row["split"] not in SPLITS:
            raise ValueError("Invalid split")
        keys = [("source", row["source"])]
        if "sha256" in row:
            keys.append(("sha256", row["sha256"]))
        for key in keys:
            if seen.setdefault(key, row["split"]) != row["split"]:
                raise ValueError(f"Cross-split source leakage: {key}")


def select_sources(coco):
    names = {cat["id"]: cat["name"] for cat in coco["categories"]}
    licenses = {license["id"]: license for license in coco["licenses"]}
    annotated = defaultdict(list)
    for annotation in coco["annotations"]:
        annotated[annotation["image_id"]].append(annotation)
    candidates = defaultdict(list)
    for source in coco["images"]:
        if source["license"] not in (4, 5):
            continue
        annotations = annotated[source["id"]]
        if any(names[a["category_id"]] == "person" or
               (a["iscrowd"] and names[a["category_id"]] in CLASSES) for a in annotations):
            continue
        truth = []
        for annotation in annotations:
            name = names[annotation["category_id"]]
            if name in CLASSES:
                x, y, w, h = annotation["bbox"]
                box = [max(x, 0), max(y, 0), min(x+w, source["width"]), min(y+h, source["height"])]
                if box[2] > box[0] and box[3] > box[1]:
                    truth.append({"id": annotation["id"], "class": name, "box": box})
        row = {**source, "source": source["id"], "truth": sorted(truth, key=lambda a: a["id"]),
               "license_terms": licenses[source["license"]]}
        for name in {a["class"] for a in truth}:
            candidates[name].append(row)

    used = set()
    result = []
    for name in CLASSES:
        pool = sorted((row for row in candidates[name] if row["source"] not in used),
                      key=lambda row: (stable_seed(5050, name, row["source"]), row["source"]))
        if len(pool) < sum(QUOTAS):
            raise ValueError(f"Insufficient {name} sources: {len(pool)}")
        start = 0
        for split, quota in zip(SPLITS, QUOTAS):
            for row in pool[start:start + quota]:
                used.add(row["source"])
                result.append({**row, "anchor_class": name, "split": split})
            start += quota
    return result


def read_source(path):
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8),
                         cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f"Invalid source JPEG: {path}")
    return image


def _perceptual_hash(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    block = cv2.dct(cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32))[:8, :8].ravel()[1:]
    return sum(int(value > np.median(block)) << i for i, value in enumerate(block))


def prepare(archive, directory):
    with ZipFile(archive) as zipped:
        labels = zipped.read("annotations/instances_val2017.json")
    sources = select_sources(json.loads(labels))
    directory.mkdir(parents=True, exist_ok=True)

    def obtain(row):
        filename = f"{row['source']:012d}.jpg"
        path = directory / filename
        if not path.exists():
            for attempt in range(3):
                try:
                    with urlopen(f"{ROOT}/val2017/{filename}", timeout=30) as response:
                        original = response.read()
                    temporary = path.with_suffix(".part")
                    temporary.write_bytes(original)
                    temporary.replace(path)
                    break
                except OSError:
                    if attempt == 2:
                        raise
        image = read_source(path)
        if image.shape[:2] != (row["height"], row["width"]):
            raise ValueError(f"Annotation/raster geometry mismatch: {path}")
        return {**row, "sha256": sha256(path.read_bytes()).hexdigest(), "phash": _perceptual_hash(image)}

    with ThreadPoolExecutor(max_workers=12) as pool:
        sources = list(pool.map(obtain, sources))
    verify_isolation(sources)
    neighbors = []
    for i, a in enumerate(sources):
        for b in sources[i+1:]:
            distance = (a["phash"] ^ b["phash"]).bit_count()
            if distance <= 6:
                neighbors.append([a["source"], b["source"], distance, a["split"], b["split"]])
    return {"annotation_sha256": sha256(labels).hexdigest(), "near_neighbors": neighbors, "sources": sources}


def conditions(split):
    yield "original", 0
    for kind, levels in LEVELS.items():
        if split != "test" and kind == "motion":
            continue
        for level in range(1, len(levels) + 1 if split == "test" else len(levels)):
            yield kind, level


def degrade(image, kind, level, source):
    """Return the new raster and all parameters necessary to reconstruct it."""
    if (image.dtype != np.uint8 or not image.size
            or (image.ndim != 2 and (image.ndim != 3 or image.shape[2] != 3))):
        raise ValueError("Expected a nonempty grayscale or BGR uint8 image")
    if kind == "original" and level == 0:
        return image.copy(), {}
    if kind not in LEVELS or level not in (1, 2, 3):
        raise ValueError("Unknown degradation or severity")
    value = LEVELS[kind][level-1]
    seed = stable_seed(5050, source, kind, level)
    rng = np.random.default_rng(seed)
    params = {"value": value, "seed": seed}
    h, w = image.shape[:2]
    if kind == "gaussian":
        out = cv2.GaussianBlur(image, (0, 0), value)
    elif kind == "motion":
        angle = float(rng.uniform(0, np.pi))
        center = value // 2
        offset = np.rint(center * np.array([np.cos(angle), np.sin(angle)])).astype(int)
        kernel = np.zeros((value, value), np.float32)
        cv2.line(kernel, tuple(center-offset), tuple(center+offset), 1)
        out = cv2.filter2D(image, -1, kernel / kernel.sum())
        params["angle_rad"] = angle
    elif kind == "resolution":
        size = (max(1, round(w*value)), max(1, round(h*value)))
        out = cv2.resize(cv2.resize(image, size, interpolation=cv2.INTER_AREA),
                         (w, h), interpolation=cv2.INTER_LINEAR)
        params["intermediate_wh"] = size
    elif kind in ("underexposure", "overexposure"):
        out = np.clip(np.rint(image.astype(np.float32)*value), 0, 255).astype(np.uint8)
    elif kind == "contrast":
        out = np.clip(np.rint(127.5 + (image.astype(np.float32)-127.5)*value), 0, 255).astype(np.uint8)
    elif kind == "noise":
        out = np.clip(np.rint(image + rng.normal(0, value, size=image.shape)), 0, 255).astype(np.uint8)
    elif kind == "jpeg":
        ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, value])
        if not ok:
            raise RuntimeError("JPEG encode failed")
        out = cv2.imdecode(buffer, cv2.IMREAD_GRAYSCALE if image.ndim == 2 else cv2.IMREAD_COLOR)
    else:
        side_w, side_h = max(1, round(w*value)), max(1, round(h*value))
        left, top = int(rng.integers(w-side_w+1)), int(rng.integers(h-side_h+1))
        out = image.copy()
        out[top:top+side_h, left:left+side_w] = 127
        params["occluder_xyxy"] = [left, top, left+side_w, top+side_h]
    return out, params
