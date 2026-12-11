"""Record final local regression, documentation and integrity checks."""
from argparse import ArgumentParser
from pathlib import Path
import json
import re
import subprocess
from urllib.parse import unquote, urlsplit

from scripts.evaluation.phase6_publish import regression
from scripts.evaluation.verify_roadmap import digest, read, verify


DOCS = ("README.md", "ARCHITECTURE.md", "RESEARCH.md", "FACEFIND_PROJECT_CONTEXT.md", "docs/OPERATIONS.md",
        "docs/research/FINAL_RESEARCH_REPORT.md", "docs/research/PHASE8_PYTORCH_VISION_TRAINING.md",
        "docs/research/PHASE9_PRODUCTION_ENGINEERING.md", "docs/research/MODEL_GOVERNANCE.md",
        "docs/research/IMPLEMENTATION_PROGRESS.md", "docs/architecture/ROADMAP_DIAGRAMS.md")


def slug(title):
    title = re.sub(r"<[^>]*>", "", title).lower().strip()
    return "".join(c if c != " " else "-" for c in title if c.isalnum() or c in " _-")


def check_links(root, final):
    files = [root/name for name in DOCS]+sorted((root/"docs/portfolio").glob("*.md"))
    failures, paths, anchors = [], 0, 0
    for path in files:
        source = path.read_text(encoding="utf-8")
        if re.search(r"^(?:<<<<<<<|>>>>>>>) ", source, re.M):
            failures.append(f"Merge conflict marker in {path}")
        for match in re.finditer(r"\[[^\]\n]+\]\(([^)\s]+)\)", source):
            url = urlsplit(match[1])
            if url.scheme or url.netloc:
                continue
            target = (path.parent/unquote(url.path)).resolve() if url.path else path.resolve()
            paths += 1
            if target != final.resolve() and not target.exists():
                failures.append(f"{path.relative_to(root)} -> {match[1]}")
                continue
            if url.fragment and target.suffix == ".md":
                content = target.read_text(encoding="utf-8")
                names = {slug(line) for line in re.findall(r"^#{1,6}\s+(.+)$", content, re.M)}
                names.update(re.findall(r'<(?:a|span)\s+(?:id|name)="([^"]+)"', content))
                anchors += 1
                if unquote(url.fragment) not in names:
                    failures.append(f"{path.relative_to(root)} -> {match[1]}")
    if failures:
        raise ValueError("\n".join(failures))
    return {"markdown_files": len(files), "internal_links": paths, "markdown_fragments": anchors}


def audit(logs, final):
    root = Path.cwd()
    evidence = verify(root, local=True)
    registry = read(root/"docs/research/phase10/evidence.json")
    for experiment in registry["experiments"]:
        source = root/"docs/research"/experiment["artifact"]
        if digest(source) != experiment["artifact_sha256"]:
            raise ValueError(f"Evidence source changed: {experiment['id']}")
    suite = regression(logs/"python.txt", logs/"javascript.txt")
    container = read(logs/"container-repeat.json")
    demo = json.loads((logs/"sort-demo.json").read_text(encoding="utf-8-sig"))
    if not container["checks"]["preview"]["png_decoded"] or demo["frames"] != 80:
        raise ValueError("Final integration repeat did not meet its smoke contract")
    links = check_links(root, final)
    diff = subprocess.run(["git", "diff", "--check"], capture_output=True, check=True)
    subprocess.run(["git", "diff", "--cached", "--check"], capture_output=True, check=True)
    baseline = read(root/"docs/research/roadmap-baseline.json")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if head != baseline["git_head"]:
        raise ValueError("Git HEAD changed since the baseline")
    if not final.exists():
        final.touch()
    status = subprocess.check_output(["git", "status", "--porcelain=v1", "--untracked-files=all"], text=True).splitlines()
    # The first baseline line was captured after stripping outer shell whitespace.
    original = {item.lstrip() for item in baseline["working_tree"]}
    current = {item.lstrip() for item in status}
    # The release audit moved these existing local archives out of Git's candidate list.
    ignored_archives = {f"?? {name}" for name in ("FaceFind-review.zip", "widerface_single_face_diagnostic_seed42_01.zip")
                        if (root/name).is_file() and subprocess.run(
                            ["git", "check-ignore", "-q", "--", name], check=False).returncode == 0}
    result = {"schema": 1, "git_head": head, "working_tree": status,
              "initial_entries_preserved": original <= current | ignored_archives,
              "introduced_status_entries": [item for item in status if item.lstrip() not in original],
              "regressions": suite, "artifact_verification": evidence, "documentation": links,
              "evidence_source_links_verified": len(registry["experiments"]),
              "git_diff_check_exit_code": diff.returncode, "container_repeat": container["checks"],
              "generic_sort_demo": {"frames": demo["frames"], "calls": demo["detector_calls"],
                                    "stop_reason": demo["stop_reason"], "output_sha256": digest(logs/"sort-demo.avi")},
              "hosted_ci": "not run", "public_deployment": "not performed"}
    if not result["initial_entries_preserved"]:
        raise ValueError("Pre-existing status entries changed unexpectedly")
    final.write_text(json.dumps(result, indent=2, sort_keys=True)+"\n", encoding="utf-8")
    return {"regressions": suite, "verification": evidence, "documentation": links}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path)
    parser.add_argument("final", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.logs, args.final), indent=2))
