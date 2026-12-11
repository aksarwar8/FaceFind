"""Acquire and consume the frozen Phase 8 COCO object panel."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
import json

import cv2
import numpy as np
from torch.utils.data import Dataset
import torch

from visual_quality.artifacts import save_json
from visual_quality.dataset import ROOT, _perceptual_hash, stable_seed

CLASSES = ("car", "train", "cat", "dog")
QUOTAS = {"train": 96, "val": 20, "test": 24}
ARCHIVE_SHA = "113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268"
SOURCE = "annotations/instances_train2017.json"


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def candidates(coco):
    names = {row["id"]: row["name"] for row in coco["categories"]}
    by_image = defaultdict(list)
    for row in coco["annotations"]:
        by_image[row["image_id"]].append(row)
    groups = defaultdict(list)
    for source in coco["images"]:
        if source["license"] not in (4, 5):
            continue
        labels = by_image[source["id"]]
        categories = {names[a["category_id"]] for a in labels}
        targets = categories.intersection(CLASSES)
        if len(targets) != 1 or "person" in categories:
            continue
        target = targets.pop()
        objects = [row for row in labels if names[row["category_id"]] == target]
        if any(a["iscrowd"] or not isinstance(a["segmentation"], list) or not a["segmentation"]
               for a in objects):
            continue
        if sum(a["area"] for a in objects) >= .04*source["width"]*source["height"]:
            groups[target].append((source, objects))
    return {name: sorted(group, key=lambda row: stable_seed(8080, name, row[0]["id"]))
            for name, group in groups.items()}


def source_image(raw):
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None or max(image.shape[:2]) > 4096:
        raise ValueError("Invalid or oversized source image")
    return image


def polygon_mask(objects, height, width):
    from pycocotools import mask

    polygons = [item for row in objects for item in row["segmentation"]]
    if not polygons or any(len(p) < 6 or len(p) % 2 or not np.isfinite(p).all() for p in polygons):
        raise ValueError("Invalid COCO polygons")
    raster = mask.decode(mask.merge(mask.frPyObjects(polygons, height, width)))
    if raster.shape != (height, width) or not np.isin(raster, [0, 1]).all() or not raster.any():
        raise ValueError("Invalid or empty COCO mask")
    return raster


def download(root, source):
    image_id = source["id"]
    path = root / f"{image_id:012d}.jpg"
    if not path.exists():
        for attempt in range(3):
            try:
                with urlopen(f"{ROOT}/train2017/{path.name}", timeout=20) as response:
                    raw = response.read(8*2**20+1)
                if len(raw) > 8*2**20:
                    raise ValueError("COCO image exceeds the acquisition byte limit")
                source_image(raw)
                temporary = path.with_suffix(".part")
                temporary.write_bytes(raw)
                temporary.replace(path)
                break
            except OSError:
                if attempt == 2:
                    raise
    raw = path.read_bytes()
    image = source_image(raw)
    if image.shape[:2] != (source["height"], source["width"]):
        raise ValueError(f"COCO geometry mismatch {image_id}")
    return (sha256(raw).hexdigest(), _perceptual_hash(image),
            _perceptual_hash(cv2.flip(image, 1)))


def validate_manifest(manifest):
    if manifest["schema"] != 1 or manifest["classes"] != list(CLASSES):
        raise ValueError("Unknown generic vision dataset")
    seen_ids, seen_bytes, hashes = set(), set(), []
    for row in manifest["rows"]:
        source, checksum, phash = row["id"], row["sha256"], row["phash"]
        if (type(source) is not int or source < 0 or row["label"] not in CLASSES or row["split"] not in QUOTAS
                or row["license"] not in (4, 5) or source in seen_ids or checksum in seen_bytes
                or any((value ^ old).bit_count() <= 6 for value in (phash, row["mirrored_phash"]) for old in hashes)):
            raise ValueError("Invalid split metadata or duplicate/near-duplicate source")
        seen_ids.add(source)
        seen_bytes.add(checksum)
        hashes.append(phash)


def prepare(archive, root):
    if (root/"manifest.json").exists():
        raise FileExistsError("Use a fresh root for a new manifest")
    if digest(archive) != ARCHIVE_SHA:
        raise ValueError("COCO annotation archive fingerprint mismatch")
    root.mkdir(parents=True, exist_ok=True)
    (root/"images").mkdir(exist_ok=True)
    (root/"masks").mkdir(exist_ok=True)
    with ZipFile(archive) as container:
        metadata = container.read(SOURCE)
    groups = candidates(json.loads(metadata))
    rows, found, hashes = [], set(), []
    rejected = 0
    splits = [split for split, n in QUOTAS.items() for _ in range(n)]
    with ThreadPoolExecutor(max_workers=10) as pool:
        for name in CLASSES:
            accepted = 0
            group = groups[name]
            start = 0
            while start < len(group) and accepted < len(splits):
                batch = group[start:start+min(16, len(splits)-accepted)]
                start += len(batch)
                downloads = [pool.submit(download, root/"images", row[0]) for row in batch]
                for (source, objects), future in zip(batch, downloads, strict=True):
                    checksum, phash, mirror = future.result()
                    if checksum in found or any((n ^ old).bit_count() <= 6 for n in (phash, mirror) for old in hashes):
                        rejected += 1
                        continue
                    mask = polygon_mask(objects, source["height"], source["width"])
                    valid, encoded = cv2.imencode(".png", mask)
                    if not valid:
                        raise RuntimeError("Could not encode mask")
                    mask_path = root/"masks"/f"{source['id']:012d}.png"
                    mask_path.write_bytes(encoded.tobytes())
                    rows.append({**source, "label": name, "split": splits[accepted], "sha256": checksum,
                                 "mask_sha256": digest(mask_path), "phash": phash, "mirrored_phash": mirror,
                                 "annotation_ids": [row["id"] for row in objects]})
                    hashes.append(phash)
                    found.add(checksum)
                    accepted += 1
            if accepted != len(splits):
                raise ValueError(f"Insufficient eligible {name} sources")
            print(f"Froze {accepted} {name} sources", flush=True)
    manifest = {"schema": 1, "classes": list(CLASSES), "rows": rows, "annotation_sha256": sha256(metadata).hexdigest(),
                "annotation_archive_sha256": ARCHIVE_SHA, "rejected_duplicates": rejected}
    validate_manifest(manifest)
    save_json(root/"manifest.json", manifest)


def transform(image, mask, size, rng=None):
    if (image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8
            or mask is not None and (mask.shape != image.shape[:2] or not np.isin(mask, [0, 1]).all())):
        raise ValueError("Invalid raster or categorical mask")
    image = cv2.cvtColor(cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    if mask is not None:
        mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
    if rng is not None:
        if rng.random() < .5:
            image = image[:, ::-1]
            if mask is not None:
                mask = mask[:, ::-1]
        y, x = rng.integers(0, 9, size=2)
        image = cv2.copyMakeBorder(image, 4, 4, 4, 4, cv2.BORDER_REFLECT_101)[y:y+size, x:x+size]
        if mask is not None:
            mask = cv2.copyMakeBorder(mask, 4, 4, 4, 4, cv2.BORDER_REFLECT_101)[y:y+size, x:x+size]
        image = np.clip(image.astype(np.float32)*rng.uniform(.85, 1.15)+rng.uniform(-14, 14), 0, 255)
    x = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1), dtype=np.float32))/127.5-1
    return x, (None if mask is None else torch.from_numpy(np.ascontiguousarray(mask, dtype=np.int64)))


class Objects(Dataset):
    def __init__(self, root, split, task, size, *, augment=False, seed=8081):
        if split not in QUOTAS or task not in ("classification", "segmentation") or augment and split != "train":
            raise ValueError("Invalid split, task or evaluation augmentation")
        manifest = json.loads((root/"manifest.json").read_bytes())
        validate_manifest(manifest)
        self.rows = [row for row in manifest["rows"] if row["split"] == split]
        if not self.rows or any(sum(row["label"] == name for row in self.rows) != QUOTAS[split] for name in CLASSES):
            raise ValueError("Frozen split class quotas changed")
        self.root, self.size, self.task, self.augment, self.seed = root, size, task, augment, seed
        self.epoch = 0
        self.data = [self._load(row) for row in self.rows]

    def _load(self, row):
        stem = f"{row['id']:012d}"
        image = self.root/"images"/f"{stem}.jpg"
        raw = image.read_bytes()
        if sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError(f"Image checksum failed for {stem}")
        raster = source_image(raw)
        if self.task == "classification":
            return cv2.resize(raster, (self.size, self.size), interpolation=cv2.INTER_AREA), CLASSES.index(row["label"])
        mask = self.root/"masks"/f"{stem}.png"
        raw_mask = mask.read_bytes()
        if sha256(raw_mask).hexdigest() != row["mask_sha256"]:
            raise ValueError(f"Mask checksum failed for {stem}")
        target = cv2.imdecode(np.frombuffer(raw_mask, np.uint8), cv2.IMREAD_UNCHANGED)
        if target is None or target.shape != raster.shape[:2] or not np.isin(target, [0, 1]).all():
            raise ValueError(f"Invalid categorical mask {stem}")
        return (cv2.resize(raster, (self.size, self.size), interpolation=cv2.INTER_AREA),
                cv2.resize(target, (self.size, self.size), interpolation=cv2.INTER_NEAREST))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        image, target = self.data[index]
        rng = np.random.default_rng(stable_seed(self.seed, self.epoch, index)) if self.augment else None
        mask = target if self.task == "segmentation" else None
        x, y = transform(image, mask, self.size, rng)
        return x, target if mask is None else y


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    prepare(args.archive, args.root)
