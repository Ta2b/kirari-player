#!/usr/bin/env python3
"""Relie la sonde de rejeu sur des entrées RIFE réelles déjà qualifiées."""
import json
from pathlib import Path
import subprocess

from build_replay import BUILD, HERE, OUT, OVERLAY, PRIVATE, SOURCES, UPGRADE, sha, run


def main():
    report = json.loads((HERE / "private-build-v1.json").read_text())
    reference = json.loads((PRIVATE / "stage-build-v1.json").read_text())
    archive = OUT / "libkirari_vk_backend.a"
    assert sha(archive) == report["archive_sha256"]
    data = UPGRADE / "rife-motion-b2-stage-v1"
    files = {}
    for scene in ("stress1080", "nia1080"):
        folder = data / "425-1080" / scene
        assert sha(folder / "input.f16") == reference["fixture_sha256"][scene]
        files[scene] = {suffix: sha(folder / f"{suffix}.f16") for suffix in ("input", "flow", "mask")}
    compile = reference["commands"]["rife_fused_chain_test.cpp"][:]
    compile[1] = f"-I{OVERLAY}"
    tests = SOURCES.parent / "tests/unit/vk_backend"
    compile.insert(1, f"-I{tests}")
    compile.insert(1, f'-DKIRARI_REPLAY_DATA="{data}"')
    obj = OUT / "replay_probe.cpp.o"
    compile[compile.index("-c") + 1] = str(HERE / "replay_probe.cpp")
    compile[compile.index("-o") + 1] = str(obj)
    run(compile, OUT / "replay_probe.cpp.log")
    exe = OUT / "rife-replay-probe"
    link = [word for word in reference["commands"]["link"] if not
            ("/kirari_vk_backend_tests.dir/" in word and not word.endswith(("/backend_rig.cpp.o", "/net_rig.cpp.o")))
            and not word.endswith("rife_fused_test.cpp.o") and not word.endswith("rife_fused_chain_test.cpp.o")]
    link[link.index("-o") + 1] = str(exe)
    lib = next(i for i, word in enumerate(link) if word.endswith("/libkirari_vk_backend.a"))
    link[lib] = str(archive)
    link.insert(lib, str(obj))
    run(link, OUT / "replay_probe_link.log")
    test_list = subprocess.run([exe, "[.rife-replay-private]", "--list-tests"],
                               capture_output=True, text=True, cwd=BUILD)
    if test_list.returncode or "composition" not in test_list.stdout:
        raise RuntimeError(test_list.stdout + test_list.stderr)
    receipt = {"scope": "sonde réelle compilée, filtre énuméré sur CPU seulement",
               "probe": str(exe), "probe_sha256": sha(exe), "archive_sha256": sha(archive),
               "fixtures": files, "compile": compile, "link": link, "gpu_accessed": False,
               "test_filter": "[.rife-replay-private]", "test_list": test_list.stdout.strip()}
    (HERE / "probe-build-v1.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")
    print(f"Sonde de rejeu compilée {exe}, SHA256 {receipt['probe_sha256']}")


if __name__ == "__main__":
    main()
