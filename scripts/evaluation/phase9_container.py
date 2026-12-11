"""Run a bounded loopback-only smoke check of the locally built application image."""
from argparse import ArgumentParser
from base64 import b64decode
from io import BytesIO
from pathlib import Path
import json
import os
import subprocess
from time import monotonic, sleep
from urllib.request import Request, urlopen

from PIL import Image

from scripts.evaluation.phase9_bench import BOUNDARY, multipart
from visual_quality.artifacts import save_json


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True).strip()


def smoke(image, destination):
    name = f"facefind-phase9-smoke-{os.getpid()}"
    info, = json.loads(docker("image", "inspect", image))
    identifier = docker("run", "--rm", "--detach", "--name", name, "--read-only",
                        "--tmpfs", "/tmp:rw,nosuid,noexec,size=128m", "--cpus", "2", "--memory", "1g",
                        "--health-interval", "2s", "--health-start-period", "2s", "--publish", "127.0.0.1::8000", image)
    try:
        record, = json.loads(docker("inspect", identifier))
        mapping, = record["NetworkSettings"]["Ports"]["8000/tcp"]
        if mapping["HostIp"] != "127.0.0.1":
            raise ValueError("Smoke container did not bind exclusively to local loopback")
        base = f"http://127.0.0.1:{mapping['HostPort']}"
        deadline = monotonic()+40
        while monotonic() < deadline:
            status, = json.loads(docker("inspect", identifier))
            if status["State"].get("Health", {}).get("Status") == "healthy":
                break
            if not status["State"]["Running"]:
                raise RuntimeError("Local smoke container stopped before readiness")
            sleep(1.0)
        else:
            raise RuntimeError("Local smoke container did not pass its readiness check")
        checks = {"local_scope": True, "healthcheck": status["State"]["Health"]["Status"]}
        for path in ("/", "/api/live", "/api/ready", "/api/health"):
            with urlopen(base+path, timeout=5) as response:
                checks[path] = response.status
                if path == "/api/health":
                    checks["bundled_pipeline"] = json.load(response)["active_pipeline_id"]
        photo = BytesIO()
        Image.new("RGB", (24, 16), (70, 90, 140)).save(photo, format="PNG")
        upload = Request(base+"/api/image/preview", data=multipart(photo.getvalue()),
                         headers={"Content-Type": "multipart/form-data; boundary="+BOUNDARY.decode()})
        with urlopen(upload, timeout=5) as response:
            result = json.load(response)
            prefix, encoded = result["preview"].split(",", 1)
            with Image.open(BytesIO(b64decode(encoded, validate=True))) as rendered:
                rendered.load()
                if prefix != "data:image/png;base64" or rendered.format != "PNG" or rendered.size != (24, 16):
                    raise ValueError("Docker smoke preview did not decode to the expected PNG")
            checks["preview"] = {"status": response.status, "width": result["width"], "height": result["height"],
                                 "no_store": response.headers["Cache-Control"] == "no-store",
                                 "request_id_present": bool(response.headers["X-Request-ID"]), "png_decoded": True}
        inspect = ("import json,os,pathlib,importlib.util; p=pathlib.Path('/app'); "
                   "print(json.dumps(dict(uid=os.getuid(), private=(p/'data').exists(), "
                   "training=(p/'generic_vision').exists(), pytest=importlib.util.find_spec('pytest') is not None, "
                   "models=sorted(f.name for f in (p/'models/face').glob('*.onnx')))))")
        filesystem = json.loads(docker("exec", identifier, "python", "-c", inspect))
        if (filesystem["uid"] == 0 or filesystem["private"] or filesystem["training"] or filesystem["pytest"]
                or filesystem["models"] != ["face_detection_yunet_2023mar.onnx", "face_recognition_sface_2021dec.onnx"]
                or checks["bundled_pipeline"] != "yunet_sface" or
                checks["preview"] != {"status": 200, "width": 24, "height": 16, "no_store": True,
                                      "request_id_present": True, "png_decoded": True}):
            raise ValueError("Bundled local packaging or HTTP contract smoke failed")
        save_json(destination, {"image": image, "image_id": info["Id"], "image_bytes": info["Size"],
                                "docker_server": docker("version", "--format", "{{.Server.Version}}"),
                                "checks": checks, "filesystem": filesystem})
    finally:
        subprocess.run(["docker", "stop", "--timeout", "5", identifier], check=False, capture_output=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    smoke(args.image, args.destination)
