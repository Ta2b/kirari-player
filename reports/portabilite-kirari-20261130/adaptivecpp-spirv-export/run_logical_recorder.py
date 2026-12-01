#!/usr/bin/env python3
"""CPU preflight and explicitly reserved GPU qualification of RC11 Recorder."""
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys

here = Path(__file__).resolve().parent
root = here.parents[2]
base = root / "build/chantier-nvidia/portable-syclomatic-pool-20261130/adaptive-vulkan-ce-v1/logical-descriptor-v1"
out = base / "recorder/v2"
pre = out / "preflight.json"
quality = out / "gpu-quality-v1"
build = root / "build/chantier-nvidia/upgrade-11.5-20261130/build/src/gpu/vulkan"
files = {
    out / "pool-recorder": "7946c5c236556a7a38e09d4ad97ec85f32fd6c87562f97306ab1b86fb9645980",
    here / "pool_logical_recorder.cpp": "32b5870a2bc1ff7319ad246d2c9b459371a6ad3a33ebdd981f9f849040f84cd4",
    base / "logical-main-reflected.spv": "b57c6dcd7b3d7f0134e4277de3e743e387c4077126755dc92b5654915f51603f",
    build / "compute/libkirari_vk_compute.a": "b429d6ceb0a57eb10a53ae2961a7944e70382afa902f767034a83abf5d2c139e",
    build / "backend/libkirari_vk_backend.a": "1d0b15606c00045f70f11a440a499602b4809e20fca4a16c2d7f176e746c79b3",
}


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify():
    for path, digest in files.items():
        assert sha(path) == digest, f"changed {path}"
    fixtures = json.loads((here / "bda-preflight-v1.json").read_text())["fixtures"]
    for item in fixtures.values():
        for field in [item["shape"], item["input"], item["oracle"], item["runtime_ref"]["native"]]:
            assert sha(field["path"]) == field["sha256"] and Path(field["path"]).stat().st_size == field["bytes"]
        assert item["oracle"]["sha256"] == item["runtime_ref"]["native"]["sha256"]
    return fixtures


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def main():
    args = sys.argv[1:]
    fixtures = verify()
    if args == ["preflight"]:
        r = subprocess.run(["spirv-val", "--target-env", "vulkan1.2", str(base / "logical-main-reflected.spv")],
                           capture_output=True, text=True, timeout=15, check=True)
        assert not r.stdout and not r.stderr
        save(pre, {"scope": "external VkDevice adopted into exact RC11 Recorder; CPU preflight only",
                   "files": {str(p): h for p, h in files.items()},
                   "commands": {name: sha(out / name) for name in ("compile.log", "link.log")},
                   "fixture_receipt_sha256": sha(here / "bda-preflight-v1.json"),
                   "gpu_accessed": False, "spirv_val_vulkan1_2": True})
        print("PASS recorder exact RC11 CPU preflight")
        return
    assert args == ["--local-authorized", "quality"] and pre.exists() and not quality.exists()
    receipt = json.loads(pre.read_text())
    assert receipt["fixture_receipt_sha256"] == sha(here / "bda-preflight-v1.json")
    assert receipt["files"] == {str(p): h for p, h in files.items()}
    fds = []
    rows = []
    try:
        for path in (Path("/run/user/1000/kirari-banc-zml-1000.lock"), root / "build/chantier-nvidia/rtx.lock"):
            f = path.open("a")
            fds.append(f)
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        quality.mkdir()
        for name, item in fixtures.items():
            argv = [str(out / "pool-recorder"), "--authorized-owner", str(base / "logical-main-reflected.spv"),
                    item["folder"], item["runtime_ref"]["native"]["path"]]
            log = quality / (name + ".log")
            save(quality / (name + ".command.json"), argv)
            with log.open("x") as f:
                result = subprocess.run(argv, stdout=f, stderr=subprocess.STDOUT, timeout=60)
            text = log.read_text()
            row = {"fixture": name, "elements": item["elements"], "exit": result.returncode, "log_sha256": sha(log),
                   "exact": result.returncode == 0 and "PASS RC11 Recorder" in text and "BDA=OFF Int64=ON" in text}
            rows.append(row)
            print(text, end="")
            if not row["exact"]:
                break
    finally:
        for f in reversed(fds):
            f.close()
    verify()
    complete = len(rows) == len(fixtures) and all(row["exact"] for row in rows)
    save(quality / "summary.json", {"complete": complete, "preflight_sha256": sha(pre), "rows": rows})
    raise SystemExit(0 if complete else 3)


if __name__ == "__main__":
    main()
