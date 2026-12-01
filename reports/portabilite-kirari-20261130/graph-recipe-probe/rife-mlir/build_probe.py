#!/usr/bin/env python3
"""Relie les fixtures RIFE réelles et atteste leurs poids sans lancer Vulkan."""

import argparse
import json
from pathlib import Path
import subprocess

from build import CACHE, HERE, INVENTORY, UPGRADE, need, sha
from build_runtime import REPLAY, replace_once, run

DIAG = HERE.parents[1] / "rife-fused-diagnostic"
REFERENCE = DIAG / "wide-private/motion-b2-private"
STAGE = UPGRADE / "rife-motion-b2-stage-v1"
SCENES = ("stress1080", "nia1080")


def whole_probe(out):
    helpers = (DIAG / "stage_probe.inc").read_text()
    helper_body = helpers[helpers.index("namespace kirari::gpu::vk::test {"):
                          helpers.index('TEST_CASE("Diagnostic étage')]
    helpers = helpers[:helpers.index("namespace kirari::gpu::vk {")] + helper_body
    helpers += "}  // namespace kirari::gpu::vk::test\n"
    (out / "motion_helpers.inc").write_text(helpers)
    body = (REFERENCE / "probe-v1.inc").read_text()
    body = replace_once(body, '  const fs::path fixtures="/dev/shm/kirari-rife-wide-cpu-v1/fixtures";\n', "")
    body = replace_once(body, '  const auto dest=root/contract/scene;REQUIRE(fs::is_directory(dest));\n'
                        '  const auto expected=stage_file(fixtures/(scene+".f16"),11U*mplane*2U);\n'
                        '  auto backend=make_backend(root/contract/"cache",{.strict_precision=true,.rife_fused_for_tests=true});',
                        f'''  const fs::path workspace = "{out}";
  const auto dest = workspace / "quality" / scene;
  REQUIRE(fs::is_empty(dest));
  const auto expected = stage_file(root / contract / scene / "input.f16", 11U * mplane * 2U);
  auto backend = make_backend(workspace / "cache", {{.strict_precision=true, .rife_fused_for_tests=true}});''')
    body = replace_once(body, '  REQUIRE(backend->enqueue(*fused,inputs,outputs));',
                        '''  REQUIRE(backend->enqueue(*fused,inputs,outputs));
  const auto* mlir = fused->diagnostic_replay();
  REQUIRE(mlir != nullptr);
  CHECK(mlir->dispatches() == 126);
  CHECK(mlir->barriers() > 0);
  CHECK_FALSE(mlir->unknown_access());''')
    body = body.replace("[.rife_motion_b2_425_", "[.rife_mlir_quality_")
    (out / "motion_probe.inc").write_text(body)
    base_tests = UPGRADE / "rc115-stack-only-candidate/tests/unit/vk_backend"
    source = out / "motion.cpp"
    source.write_text(f'#include "{base_tests / "rife_fused_chain_test.cpp"}"\n'
                      '#include "motion_helpers.inc"\n#include "motion_probe.inc"\n')
    return source


def replay_probe(out):
    body = (REPLAY / "replay_probe.cpp").read_text()
    body = replace_once(body,
                        '  const std::array standard{file_bytes(source_fixture / "flow.f16", 4 * kPlaneBytes),\n'
                        '                            file_bytes(source_fixture / "mask.f16", kPlaneBytes)};\n'
                        '  CHECK(static_cast<bool>(read_outputs() == standard));',
                        '  const auto standard = read_outputs();')
    body = body.replace("[.rife-replay-private]", "[.rife-mlir-replay]")
    source = out / "replay.cpp"
    source.write_text(body)
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    runtime, out = args.runtime.resolve(), args.out.resolve()
    out.mkdir(exist_ok=True)
    b2 = json.loads((REFERENCE / "stage-build-v1.json").read_text())
    production = json.loads(INVENTORY.read_text())
    receipts = {scene: json.loads((REFERENCE / f"gpu-425-1080-{scene}-v1.json").read_text()) for scene in SCENES}
    fixture_hashes = {}
    for scene, receipt in receipts.items():
        folder = STAGE / "425-1080" / scene
        (out / "quality" / scene).mkdir(parents=True, exist_ok=True)
        fixture_hashes[scene] = {filename: sha(folder / filename) for filename in receipt["raw_sha256"]}
        need(fixture_hashes[scene] == receipt["raw_sha256"] and receipt["admitted_55db"],
             f"Fixture ou qualification B2 {scene}")
    cache = out / "cache/vulkan"
    cache.mkdir(parents=True, exist_ok=True)
    for row in production["onnx_and_vulkan"].values():
        name = row["artifact"]
        need(sha(CACHE / name) == row["artifact_sha256"], f"Artefact modifié {name}")
        if not (cache / name).exists():
            run(["cp", "--reflink=auto", str(CACHE / name), str(cache / name)], out / f"{name}.log")
        need(sha(cache / name) == row["artifact_sha256"], f"Copie de l'artefact {name}")
    inputs = [whole_probe(out), replay_probe(out)]
    base_tests = UPGRADE / "rc115-stack-only-candidate/tests/unit/vk_backend"
    commands = {}
    compile_base = [word for word in b2["commands"]["rife_fused_chain_test.cpp"]
                    if "rife-motion-b2-compile-" not in word]
    compile_base = [word for word in compile_base if word not in ("-c", "-o") and
                    "motion-b2-private/engine-private/overlay/src" not in word]
    objects = []
    for source in inputs:
        obj = source.with_suffix(".o")
        command = [*compile_base, f"-I{runtime / 'overlay/src'}", f"-I{base_tests}",
                   f'-DKIRARI_REPLAY_DATA="{STAGE}"', "-c", str(source), "-o", str(obj)]
        # Place the private RIFE class before the release headers in the search order.
        command.insert(1, command.pop(command.index(f"-I{runtime / 'overlay/src'}")))
        run(command, source.with_suffix(".log"))
        commands[source.name] = command
        objects.append(str(obj))
    archive = runtime / "libkirari_vk_backend.a"
    info = json.loads((runtime / "receipt.json").read_text())
    need(sha(archive) == info["archive_sha256"], "Archive privée différente")
    binary = out / "rife-mlir-probe"
    baseline = json.loads((REPLAY / "probe-build-v1.json").read_text())
    link = baseline["link"][:]
    old = next(word for word in link if word.endswith("/libkirari_vk_backend.a"))
    old_fixture = next(word for word in link if word.endswith("/replay_probe.cpp.o"))
    i = link.index(old_fixture)
    link[i:i + 2] = [*objects, str(archive)]
    need(old not in link, "Archive témoin encore liée")
    link[link.index("-o") + 1] = str(binary)
    run(link, out / "link.log")
    commands["link"] = link
    filters = ["[.rife_mlir_quality_stress]", "[.rife_mlir_quality_nia]", "[.rife-mlir-replay]"]
    listings = {name: subprocess.check_output([binary, name, "--list-tests"], cwd=UPGRADE / "build",
                                              text=True, timeout=30).strip() for name in filters}
    need(all("1 matching test case" in listing for listing in listings.values()), "Sondes de qualification absentes")
    (out / "receipt.json").write_text(json.dumps({
        "probe": str(binary), "probe_sha256": sha(binary), "archive_sha256": sha(archive), "gpu_accessed": False,
        "fixtures": fixture_hashes, "filters": listings, "commands": commands,
    }, indent=2, ensure_ascii=False) + "\n")
    print(f"Sondes RIFE MLIR reliées : {binary}")


if __name__ == "__main__":
    main()
