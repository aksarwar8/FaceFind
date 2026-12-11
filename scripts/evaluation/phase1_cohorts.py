"""Read existing held-out aligned crops without making new biometric caches."""
import hashlib
from pathlib import Path

import numpy as np

from .compare_facefind_e2e import select_target
from .phase1_common import EVAL, SOURCE, lfw_path, read


class AlignedCohort:
    def __init__(self):
        self.detections = read(SOURCE / "detections_system_b.json")["detections"]
        self.by_file = {}
        for original in self.detections:
            path = Path(original)
            self.by_file[(path.parent.name, path.name)] = original
        self.cache = SOURCE / "cache" / "system_b"

    def crop(self, recorded):
        disk = lfw_path(recorded)
        original = self.by_file[(disk.parent.name, disk.name)]
        rows = self.detections[original]
        # The LFW funneled portrait inputs in this manifest are 250 by 250.
        _, index = select_target(rows, 250, 250)
        if index is None:
            raise ValueError("A known usable LFW crop has no selected face")
        key = hashlib.sha256(f"{original}#{index}".encode()).hexdigest()
        with np.load(self.cache / f"{key}.npz", allow_pickle=False) as item:
            crop = item["aligned_bgr"]
        if crop.shape != (112, 112, 3) or crop.dtype != np.uint8:
            raise ValueError("Invalid saved AdaFace crop")
        return crop

    def calibration(self):
        manifest = read(SOURCE / "calibration_results.json")["selected_split"]
        return [self.crop(row["gallery"]) for row in manifest["known"][:32]]

    def test(self):
        manifest = read(EVAL / "open_set_run_20261123_v2" / "reproducibility_manifest.json")
        calibration = read(SOURCE / "calibration_results.json")["selected_split"]
        identity = lambda name: " ".join(name.replace("_", " ").casefold().split())
        cal_ids = {identity(item["identity"]) for part in ("known", "unknown") for item in calibration[part]}
        test_ids = {identity(name) for part in ("known", "unknown") for name in manifest[part]}
        if cal_ids & test_ids or set(manifest["known"]) & set(manifest["unknown"]):
            raise ValueError("Phase 1 identities overlap")
        if set(manifest["known"]) != set(manifest["gallery_identities"]):
            raise ValueError("Held-out gallery and known probe identities disagree")
        one = manifest["known"]
        other = manifest["unknown"]
        gallery = [self.crop(row["gallery_image"]) for row in one.values()]
        labels = {name: index for index, name in enumerate(one)}
        known = [(self.crop(path), labels[name]) for name, row in one.items() for path in row["probe_images"]]
        unknown = [(self.crop(path), -1) for paths in other.values() for path in paths]
        return gallery, known + unknown
