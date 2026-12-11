"""Freeze a bounded KITTI window manifest from the publisher's ZIP archives."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
from pathlib import Path
from threading import local
from zipfile import ZipFile
import json
from zlib import crc32

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from visual_quality.artifacts import save_json


BASE = "https://s3.eu-central-1.amazonaws.com/avg-kitti/"
IMAGE_URL = BASE + "data_tracking_image_2.zip"
IMAGE_SIZE = 15_813_146_295
IMAGE_ETAG = '"5eed58a54608975e5c81b610b8461f2b-1886"'
ARCHIVES = {
    "labels.zip": ("data_tracking_label_2.zip",
                   "6ad1fa0125e3cddcbe4d182e41cd12a854a11b0c733b26c706595f6db5c254e0"),
    "devkit.zip": ("devkit_tracking.zip",
                   "17091016def85820bc18a7a350b625f3431b585b6903f778beaf49cbf444270c"),
    "oxts.zip": ("data_tracking_oxts.zip",
                 "0b93e47a01d9479b7aeffcad50c0a08566f723119b6dfb7a11da3466acaf02de"),
}
SEQUENCES = tuple(f"{i:04d}" for i in range(21))
WINDOW = 60
SEQMAP = "devkit/python/data/tracking/evaluate_tracking.seqmap.training"
WORKER = local()


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def session():
    client = requests.Session()
    client.mount("https://", HTTPAdapter(max_retries=Retry(
        total=4, backoff_factor=.5, status_forcelist=(429, 500, 502, 503, 504))))
    return client


class ImageArchive:
    """Provide seek/read for zipfile using verified, bounded HTTP ranges."""
    def __init__(self, client):
        self.client = client
        self.position = 0
        self.offset = 0
        self.buffer = b""

    def seek(self, offset, whence=0):
        self.position = (0, self.position, IMAGE_SIZE)[whence] + offset
        return self.position

    def tell(self):
        return self.position

    def seekable(self):
        return True

    def prefetch(self, start, end):
        if not 0 <= start < end <= IMAGE_SIZE or end-start > 96 * 2**20:
            raise ValueError("Unexpected KITTI archive range")
        # The query identifies the range to intermediaries that cache by URL.
        headers = {"Range": f"bytes={start}-{end-1}", "If-Match": IMAGE_ETAG}
        expected = f"bytes {start}-{end-1}/{IMAGE_SIZE}"
        with self.client.get(IMAGE_URL, params={"range": f"{start}-{end-1}"}, headers=headers,
                             timeout=(15, 120), stream=True) as response:
            if (response.status_code != 206 or response.headers.get("Content-Range") != expected
                    or response.headers.get("ETag") != IMAGE_ETAG):
                raise ValueError(f"Unexpected KITTI range response for {expected}: {response.status_code}")
            buffer = response.raw.read(end-start+1)
        if len(buffer) != end-start:
            raise ValueError(f"Incomplete KITTI archive range {expected}")
        self.offset, self.buffer = start, buffer

    def read(self, size=-1):
        start = self.position
        stop = IMAGE_SIZE if size < 0 else min(IMAGE_SIZE, start+size)
        if stop <= start:
            return b""
        if not self.offset <= start <= stop <= self.offset+len(self.buffer):
            self.prefetch(start, max(stop, min(start+2**20, IMAGE_SIZE)))
        self.position = stop
        return self.buffer[start-self.offset:stop-self.offset]


def window(start, stop):
    count = min(WINDOW, stop-start+1)
    first = start+(stop-start+1-count)//2
    return range(first, first+count)


def _init_worker(central):
    WORKER.source = ImageArchive(session())
    WORKER.source.offset, WORKER.source.buffer = central
    WORKER.archive = ZipFile(WORKER.source)


def _acquire_ranges(root, members, bounds):
    frames = []
    missing = []
    for member in members:
        path = root / member.filename
        if path.exists():
            blob = path.read_bytes()
            if len(blob) != member.file_size or crc32(blob) != member.CRC:
                raise ValueError(f"Mismatched existing frame {path}")
            frames.append((member.filename, sha256(blob).hexdigest()))
        else:
            missing.append(member)
    if missing:
        WORKER.source.prefetch(*bounds)
    for member in missing:
        blob = WORKER.archive.read(member.filename)
        path = root / member.filename
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(blob)
        frames.append((member.filename, sha256(blob).hexdigest()))
    return frames


def ranges(members, next_offset):
    selected = sorted(members, key=lambda member: member.header_offset)
    group, first, end = [], 0, 0
    for member in selected:
        start = member.header_offset
        stop = next_offset[start]
        if group and (start > end or stop-first > 8*2**20):
            yield group, (first, end)
            group = []
        if not group:
            first = start
        group.append(member)
        end = stop
    if group:
        yield group, (first, end)


def prepare(root):
    root.mkdir(parents=True, exist_ok=True)
    if (root / "manifest.json").exists():
        raise FileExistsError("Use a fresh workspace to freeze another manifest")
    with session() as client:
        for name, (upstream, checksum) in ARCHIVES.items():
            path = root / name
            if not path.exists():
                response = client.get(BASE+upstream, timeout=(15, 90))
                response.raise_for_status()
                if sha256(response.content).hexdigest() != checksum:
                    raise ValueError(f"Unexpected SHA-256 for {name}")
                with path.open("xb") as stream:
                    stream.write(response.content)
            if digest(path) != checksum:
                raise ValueError(f"Unexpected SHA-256 for {name}")
        source = ImageArchive(client)
        source.prefetch(IMAGE_SIZE-8*2**20, IMAGE_SIZE)
        central = source.offset, source.buffer
        with ZipFile(source) as archive, ZipFile(root/"devkit.zip") as devkit, ZipFile(root/"labels.zip") as labels:
            rows = [line.split() for line in devkit.read(SEQMAP).decode().splitlines() if len(line.split()) == 4]
            if len(rows) != len(SEQUENCES) or {row[0] for row in rows} != set(SEQUENCES):
                raise ValueError("Unexpected KITTI sequence map")
            offsets = sorted(info.header_offset for info in archive.infolist()) + [archive.start_dir]
            next_offset = dict(zip(offsets, offsets[1:]))
            clips, selected = [], []
            for seq, _, start, stop in sorted(rows):
                label = f"training/label_02/{seq}.txt"
                members = [(i, archive.getinfo(f"training/image_02/{seq}/{i:06d}.png"))
                           for i in window(int(start), int(stop))]
                selected.extend(f for _, f in members)
                clips.append({"sequence": seq, "label": label, "label_sha256": sha256(labels.read(label)).hexdigest(),
                              "frames": [{"index": i, "path": f.filename} for i, f in members]})
            jobs = [(root, group, bounds) for group, bounds in ranges(selected, next_offset)]
    with ThreadPoolExecutor(max_workers=12, initializer=_init_worker, initargs=(central,)) as pool:
        checksums = dict(pair for group in pool.map(lambda job: _acquire_ranges(*job), jobs) for pair in group)
    for clip in clips:
        for frame in clip["frames"]:
            frame["sha256"] = checksums[frame["path"]]
    save_json(root/"manifest.json", {"schema": 1, "fps": 10, "clips": clips,
                                    "image_archive": {"url": IMAGE_URL, "etag": IMAGE_ETAG, "size": IMAGE_SIZE},
                                    "archives": {name: {"url": BASE+remote, "sha256": checksum}
                                                 for name, (remote, checksum) in ARCHIVES.items()}})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    prepare(parser.parse_args().root)
