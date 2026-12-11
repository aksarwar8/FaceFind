"""Shared pinned-environment, cohort and output helpers for Phase 1."""
import ctypes
from ctypes import wintypes
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess

import cv2
import numpy as np
import onnxruntime as ort


ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "data/private/evaluation"
SOURCE = EVAL / "final_end_to_end_comparison_20261124_01"
LFW = ROOT / "data/benchmarks/lfw/lfw"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2, allow_nan=False)
        file.write("\n")


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def lfw_path(recorded):
    # Remap checkout paths without permitting arbitrary input paths.
    name = Path(recorded.replace("\\", "/"))
    path = LFW / name.parent.name / name.name
    if not path.is_file():
        raise FileNotFoundError("An original LFW input is unavailable")
    return path


def assert_pins():
    expected = {"insightface": "2.1"}
    for name in ("requirements.txt", "requirements-research.txt"):
        for line in (ROOT / name).read_text().splitlines():
            if line.strip() and not line.startswith("#"):
                package, pinned = line.split("==")
                expected[package] = pinned
    actual = {name: version(name) for name in expected}
    if actual != expected:
        raise RuntimeError(f"Phase 1 requires repository pins; mismatches: "
                           f"{ {k: v for k, v in actual.items() if v != expected[k]} }")
    return actual


def describe_ms(v):
    if not v:
        return None
    return {"n": len(v), "mean_ms": statistics.fmean(v), "p50_ms": statistics.median(v),
            "p95_ms": float(np.percentile(v, 95)), "sd_ms": statistics.pstdev(v)}


def elapsed_ms(start_ns, end_ns):
    return (end_ns - start_ns) / 1e6


def peak_rss_bytes():
    if os.name == "nt":
        class MemoryCounters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (field, ctypes.c_size_t) for field in ("peak", "working_set", "quota_peak_paged",
                    "quota_paged", "quota_peak_nonpaged", "quota_nonpaged", "pagefile", "peak_pagefile")]
        counters = MemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
        get_memory.argtypes = [wintypes.HANDLE, ctypes.POINTER(MemoryCounters), wintypes.DWORD]
        get_memory.restype = wintypes.BOOL
        get_process = ctypes.windll.kernel32.GetCurrentProcess
        get_process.restype = wintypes.HANDLE
        if get_memory(get_process(), ctypes.byref(counters), counters.cb):
            return int(counters.peak)
        return None
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss * (1 if platform.system() == "Darwin" else 1024))


def environment():
    from face_engine.research_models import ADAFACE_MODEL, SCRFD_MODEL
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
    windows = None
    if os.name == "nt":
        command = ("$c=Get-CimInstance Win32_Processor; $o=Get-CimInstance Win32_OperatingSystem; "
                   "@{cpu=$c.Name; physical_cores=$c.NumberOfCores; logical_cores=$c.NumberOfLogicalProcessors;"
                   "os=$o.Caption; os_version=$o.Version; free_kib=$o.FreePhysicalMemory;"
                   "total_kib=$o.TotalVisibleMemorySize}|ConvertTo-Json -Compress")
        windows = json.loads(subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", command], text=True))
    return {"commit": git("rev-parse", "HEAD"), "working_tree": git("status", "--short"),
            "packages": assert_pins(), "windows": windows, "platform": platform.platform(),
            "python": platform.python_version(), "opencv": cv2.__version__,
            "opencv_threads": cv2.getNumThreads(), "ort": ort.__version__,
            "available_providers": ort.get_available_providers(),
            "models": {p.name: {"sha256": sha256(p), "bytes": p.stat().st_size}
                       for p in (ADAFACE_MODEL, SCRFD_MODEL)}}
