"""Record public advisory metadata for declared and selected transitive Python dependencies."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen
import json
import re

from visual_quality.artifacts import save_json


def lookup(name):
    installed = version(name)
    release = installed.partition("+")[0]
    url = f"https://pypi.org/pypi/{name}/{release}/json"
    try:
        with urlopen(url, timeout=12) as response:
            payload = json.load(response)
        rows = [{key: item[key] for key in ("id", "aliases", "fixed_in", "link") if key in item}
                for item in payload["vulnerabilities"] if not item.get("withdrawn")]
        return {"installed": installed, "public_release": release, "advisories": rows}
    except (URLError, KeyError, TimeoutError, ValueError) as error:
        return {"installed": installed, "public_release": release, "error": type(error).__name__}


def audit(destination):
    names = set()
    for file in ("requirements-runtime.txt", "requirements.txt", "requirements-research.txt", "requirements-training.txt"):
        names.update(re.findall(r"^([a-zA-Z0-9_.-]+)==", Path(file).read_text(encoding="utf-8"), re.M))
    names.update(("anyio", "h11", "pydantic-core", "idna", "urllib3", "certifi"))
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = dict(zip(sorted(names), pool.map(lookup, sorted(names)), strict=True))
    save_json(destination, {"checked_at_utc": datetime.now(timezone.utc).isoformat(), "packages": results,
                            "scope": "PyPI per-release reported advisories, public manifests and selected transitives"})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    audit(parser.parse_args().destination)
