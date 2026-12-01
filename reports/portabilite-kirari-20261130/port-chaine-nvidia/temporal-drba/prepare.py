#!/usr/bin/env python3
"""Matérialise deux overlays source et vérifie leur provenance, sans toucher aux bases."""
from __future__ import annotations

import difflib
import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
UPGRADE = ROOT / "build/chantier-nvidia/upgrade-11.5-20261130"
RC11 = UPGRADE / "rc115-stack-only-candidate"
SCRATCH = ROOT / "build/port-chaine-nvidia-temporal-drba"
BACKEND = "src/gpu/vulkan/backend/"
COMPUTE = "src/gpu/vulkan/compute/"
TEST = "tests/unit/vk_backend/drba_fused_chain_test.cpp"


def replace(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise ValueError(f"Contexte absent ou ambigu {old!r}")
    return source.replace(old, new)


def existing_fragment(path: str, start: str, end: str) -> str:
    source = (ROOT / path).read_text()
    return source[source.index(start):source.index(end)]


def prerequisites(read) -> dict[str, str]:
    files = {"src/gpu/drba_pair12.h": (ROOT / "src/gpu/drba_pair12.h").read_text()}
    path = "src/app/play/upscale_drba.cpp"
    app = replace(read(path), '#include "core/trace.h"\n',
                  '#include "core/trace.h"\n#include "gpu/drba_pair12.h"\n')
    files[path] = replace(
        app, existing_fragment_rc(path, "  const auto fill =", "  // D6 : les mêmes images"),
        existing_fragment(path, "  const auto fill =", "  // D6 : les mêmes images"),
    )
    path = BACKEND + "kernel_ops.h"
    text = replace(read(path), "  TensorPeak = 54,\n", "  TensorPeak = 54,\n  DrbaThirdImage = 55,\n")
    text = replace(text, "OpCode::Deband,    OpCode::TensorPeak};",
                   "OpCode::Deband,    OpCode::TensorPeak, OpCode::DrbaThirdImage};")
    files[path] = replace(text, "  std::expected<void, Refusal> rife_time(",
                          "  Done write_drba_third_image(const Tensor& image, const Tensor& pair12);\n"
                          "  std::expected<void, Refusal> rife_time(")
    path = BACKEND + "kernel_slice.cpp"
    anchor = "std::expected<void, Refusal> VulkanKernelOps::rife_pair("
    fragment = existing_fragment(path, "Done VulkanKernelOps::write_drba_third_image(", anchor)
    files[path] = replace(read(path), anchor, fragment + anchor)
    path = COMPUTE + "kernel_runner.h"
    anchor = "  // Écarts de luma"
    fragment = existing_fragment(path, "  // Copie la troisième image du trio", anchor)
    files[path] = replace(read(path), anchor, fragment + anchor)
    path = COMPUTE + "kernels_window.cpp"
    anchor = "Done KernelRunner::scene_diff("
    fragment = existing_fragment(path, "Done KernelRunner::drba_third_image(", anchor)
    files[path] = replace(read(path), anchor, fragment + anchor)
    return files


def existing_fragment_rc(path: str, start: str, end: str) -> str:
    source = (RC11 / path).read_text()
    return source[source.index(start):source.index(end)]


def add_fused_writer(read) -> dict[str, str]:
    path = BACKEND + "drba_fused_engine.h"
    header = replace(read(path), '#include "gpu/backend.h"\n',
                     '#include "gpu/backend.h"\n#include "gpu/drba_pair12.h"\n')
    header = replace(header, "class DrbaFusedEngine final : public Engine {",
                     "class VulkanKernelOps;\n\n"
                     "class DrbaFusedEngine final : public Engine, public DrbaPair12Writer {")
    header = replace(header, "PipelineCache& pipelines, const DrbaFusedKey& key,",
                     "PipelineCache& pipelines, VulkanKernelOps& kernels,\n      const DrbaFusedKey& key,")
    header = replace(
        header, "  int height() const",
        "  std::expected<void, Refusal> write_third_image(const Tensor& image, const Tensor& pair12) override;\n"
        "  int height() const")
    header = replace(header, "PipelineCache& pipelines)\n"
                     "      : context_(context), memory_(memory), pipelines_(pipelines) {}",
                     "PipelineCache& pipelines,\n                  VulkanKernelOps& kernels)\n"
                     "      : context_(context), memory_(memory), pipelines_(pipelines), kernels_(kernels) {}")
    header = replace(header, "  PipelineCache& pipelines_;\n",
                     "  PipelineCache& pipelines_;\n  VulkanKernelOps& kernels_;\n")
    files = {path: header}

    path = BACKEND + "drba_fused_engine.cpp"
    engine = replace(read(path), "PipelineCache& pipelines, const DrbaFusedKey& key,",
                     "PipelineCache& pipelines, VulkanKernelOps& kernels,\n    const DrbaFusedKey& key,")
    engine = replace(engine, "new DrbaFusedEngine(context, memory, pipelines)",
                     "new DrbaFusedEngine(context, memory, pipelines, kernels)")
    engine = replace(engine, "DrbaFusedEngine::~DrbaFusedEngine() = default;\n",
                     """DrbaFusedEngine::~DrbaFusedEngine() = default;

std::expected<void, Refusal> DrbaFusedEngine::write_third_image(const Tensor& image, const Tensor& pair12) {
  return kernels_.write_drba_third_image(image, pair12);
}
""")
    engine = replace(engine, "  if (inputs.size() != 2",
                     """  const bool time_hint = std::exchange(times_only_next_, false);
  const auto kept = std::exchange(last_inputs_, std::nullopt);
  if (inputs.size() != 2""")
    engine = replace(engine,
                     """const bool times_only = std::exchange(times_only_next_, false) && last_inputs_ &&
                          same((*last_inputs_)[0], io[0]) && same((*last_inputs_)[1], io[1]);
  last_inputs_.reset();""",
                     """const bool times_only = time_hint && kept && same((*kept)[0], io[0]) &&
                          same((*kept)[1], io[1]);""")
    files[path] = engine

    path = BACKEND + "vulkan_drba_fused.cpp"
    files[path] = replace(read(path),
                          "DrbaFusedEngine::create(*context_, *memory_, *pipelines_, *key, std::move(pieces))",
                          "DrbaFusedEngine::create(*context_, *memory_, *pipelines_, *kernels_, *key,\n"
                          "                                        std::move(pieces))")
    test = replace(read(TEST), '#include "fused_reference.h"\n',
                   '#include "fused_reference.h"\n#include "gpu/drba_pair12.h"\n')
    test = replace(test, "const auto run = [&](Engine& engine, int planes) {",
                   "const auto run = [&](Engine& engine, int planes, int passes = 2) {")
    test = replace(test, "for (int i = 0; i < 2; ++i) REQUIRE",
                   "for (int i = 0; i < passes; ++i) REQUIRE")
    files[TEST] = replace(test, "  // La variante mouvement :",
                          (HERE / "chain-test.inc").read_text() + "  // La variante mouvement :")
    return files


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_patch(name: str, base: Path, files: dict[str, str]) -> dict:
    patch = HERE / (name + ".patch")
    overlay = SCRATCH / name
    parts, result = [], {}
    for rel, text in sorted(files.items()):
        before = base / rel
        after = overlay / rel
        after.parent.mkdir(parents=True, exist_ok=True)
        after.write_text(text)
        if after.suffix in {".h", ".cpp"}:
            subprocess.run(["clang-format-20", "-i", after], check=True)
        original = before.read_text().splitlines(keepends=True) if before.exists() else []
        parts.extend(difflib.unified_diff(
            original, after.read_text().splitlines(keepends=True),
            "a/" + rel if original else "/dev/null", "b/" + rel,
        ))
        result[rel] = {"base": digest(before) if before.exists() else None, "candidate": digest(after)}
    patch.write_text("".join(parts))
    with patch.open() as stream:
        subprocess.run(["patch", "--dry-run", "--batch", "--fuzz=0", "-p1"], stdin=stream, cwd=base,
                       check=True, stdout=subprocess.DEVNULL)
    return {"base": str(base.relative_to(ROOT)), "sha256": digest(patch), "files": result}


def main() -> None:
    result = {}
    for name, base, with_prerequisites in [
        ("0001-rc11-drba-pair12-rgb", RC11, True),
        ("0001-working-tree-drba-pair12-rgb", ROOT, False),
    ]:
        read = lambda rel: (base / rel).read_text()
        files = prerequisites(read) if with_prerequisites else {}
        files.update(add_fused_writer(read))
        result[name] = write_patch(name, base, files)
    (HERE / "patch-receipt.json").write_text(json.dumps(result, indent=2) + "\n")
    print("Deux patches vérifiés sans fuzz. Bases intactes.")


if __name__ == "__main__":
    main()
