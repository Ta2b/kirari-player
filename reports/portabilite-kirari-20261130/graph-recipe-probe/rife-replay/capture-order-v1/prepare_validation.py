#!/usr/bin/env python3
"""Prépare un lanceur privé et la sonde de parité du rejeu transcrit RIFE."""

import argparse
from pathlib import Path
import subprocess

from generate import BUILD, INVENTORY, RIFE, UPGRADE, dump, load, replace_once, require, sha, verified


def prepare(work):
    receipt = load(work / "generation.json")
    require(not receipt["gpu"] and receipt["capture_nodes"] == 502, "reçu de génération différent")
    module = verified(work / "kirari_backend_vulkan.so", receipt["build"]["files"]["kirari_backend_vulkan.so"])
    archive = verified(work / "libkirari_vk_backend.a", receipt["build"]["files"]["libkirari_vk_backend.a"])
    old_module = RIFE / "build-private/kirari_backend_vulkan.so"

    def exports(path):
        rows = subprocess.check_output(["nm", "-D", "--defined-only", path], text=True, timeout=10).splitlines()
        return {row.split()[-1] for row in rows}

    require(exports(module) == exports(old_module), "symboles exportés différents")
    old = load(verified(RIFE / "probe-build-v1.json", "8339a163037e575f5079e2c1bac54046c65ceb072ed3c4fe1b3f05045b714cb1"))
    old_source = verified(RIFE / "replay_probe.cpp", "410455c193c0977f01825b0460d13e3091b6c0a78fb33bad13fd98a9cc1478e5")
    probe_data = UPGRADE / "rife-motion-b2-stage-v1" / "425-1080"
    for row in load(INVENTORY)["onnx_and_vulkan"].values():
        verified(probe_data / "cache/vulkan" / row["artifact"], row["artifact_sha256"])
    for scene, files in old["fixtures"].items():
        for suffix, digest in files.items():
            verified(probe_data / scene / f"{suffix}.f16", digest)

    probe = work / old_source.name
    old_warm = "  CHECK(dispatch(61)->submitted() == 1);"
    judge_warm = """  const auto* previous = engine->diagnostic_replay();
  REQUIRE(previous != nullptr);
  const auto submitted = previous->submitted();
  REQUIRE(backend->enqueue(*engine, inputs, outputs));
  CHECK(engine->diagnostic_replay() == previous);
  CHECK(previous->submitted() == submitted);"""
    probe.write_text(replace_once(old_source.read_text(), old_warm, judge_warm))
    obj = work / "replay_probe.cpp.o"
    cli = old["compile"][:]
    cli[cli.index("-c") + 1] = str(probe)
    cli[cli.index("-o") + 1] = str(obj)
    exe = work / "rife-capture-probe"
    replacements = {old["probe"]: exe, str(RIFE / "build-private/replay_probe.cpp.o"): obj,
                    str(RIFE / "build-private/libkirari_vk_backend.a"): archive}
    require(all(p in old["link"] for p in replacements), "lien de sonde différent")
    link = [str(replacements.get(p, p)) for p in old["link"]]
    for step, command in (("probe-compile", cli), ("probe-link", link)):
        with (work / f"{step}.log").open("w") as log:
            subprocess.run(command, cwd=BUILD, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=90)
    listing = subprocess.check_output([exe, old["test_filter"], "--list-tests"], text=True, cwd=BUILD, timeout=10)
    require("composition" in listing, "sonde absente")

    staged = work / "reader-bin"
    staged.mkdir()
    base = load(RIFE / "reader-x4-cpu-preflight.json")["models"]["vulkan-temoin"]
    original = verified(Path(base["app"]), base["app_sha256"])
    app = staged / "kirari"
    subprocess.run(["cp", "--reflink=auto", "--preserve=mode", original, app], check=True, timeout=20)
    verified(app, base["app_sha256"])
    links = {module.name: module, **{p: (original.parent / p).resolve() for p in ("models", "luts")}}
    for name, target in links.items():
        require(target.exists(), f"lanceur : {target} absent")
        (staged / name).symlink_to(target, target_is_directory=target.is_dir())
    dump(work / "validation.json", {"gpu": False, "probe": str(exe), "probe_sha256": sha(exe), "filter": old["test_filter"],
                                    "fixture_sha256": old["fixtures"], "test_list": listing.strip(),
                                    "app": str(app), "app_sha256": sha(app), "module": str(staged / module.name),
                                    "module_sha256": sha(module), "compile": cli, "link": link})
    print("Prévol CPU PASS : sonde, six artefacts, deux fixtures et lecteur privé")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    prepare(cli.parse_args().work.resolve())
