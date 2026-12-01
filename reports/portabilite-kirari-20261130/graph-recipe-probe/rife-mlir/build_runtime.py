#!/usr/bin/env python3
"""Relie la chaîne RIFE MLIR aux vrais enregistrements B2 dans un module privé."""

import argparse
import difflib
import json
from pathlib import Path
import shutil
import struct
import subprocess

from build import HERE, UPGRADE, need, sha

REPLAY = HERE.parent / "rife-replay"
BASE = REPLAY / "build-private"
BACKEND = "gpu/vulkan/backend"


def replace_once(text, old, updated):
    need(text.count(old) == 1, f"Ancre non unique {old[:120]}")
    return text.replace(old, updated)


def array(name, values, hexa=False):
    items = [f"0x{value:08x}u" if hexa else f"{value}u" for value in values]
    lines = ["    " + ", ".join(items[i:i + 8]) for i in range(0, len(items), 8)]
    return f"inline constexpr std::array<std::uint32_t, {len(values)}> {name}{{\n" + ",\n".join(lines) + "\n};\n"


def make_headers(compiled, directory, receipt):
    words = {}
    for name, result in receipt["compiled_shaders"].items():
        binary = compiled / name / "shader.spv"
        need(sha(binary) == result["spirv_sha256"], f"Empreinte shader {name}")
        blob = binary.read_bytes()
        words[name] = array(name, struct.unpack(f"<{len(blob) // 4}I", blob), hexa=True)
    prefix = """#pragma once
#include <array>
#include <cstdint>
#include <span>
#include <string_view>

namespace rife_mlir {
"""
    glue = [words[name] for name in words if name.startswith("rife_motion_b2_")]
    glue += ["inline constexpr std::array<std::span<const std::uint32_t>, 4> glue{\n"
             + ", ".join(f"rife_motion_b2_glue{k}" for k in range(1, 5)) + "};\n"]
    (directory / "rife_mlir_glue.h").write_text(prefix + "\n".join(glue) + "}  // namespace rife_mlir\n")
    catalogue = [words[name] for name in words if not name.startswith("rife_motion_b2_")]
    catalogue += ["""struct Dispatch {
  std::string_view original, name;
  std::span<const std::uint32_t> constants, push, bindings, spirv;
  std::array<std::uint32_t, 3> original_groups, groups;
  std::uint32_t subgroup;
};
"""]
    exact = {}
    for item in (row for piece in receipt["pieces"].values() for row in piece["dispatches"]):
        linked = tuple(word for pair in item["linked"] for word in pair)
        key = (item["shader"], tuple(item["constants"]), tuple(item["push"]), linked,
               tuple(item["groups"]), item["subgroup"])
        target = (item["mlir_variant"], tuple(item["mlir_groups"]))
        need(exact.setdefault(key, target) == target, f"Contrat non déterministe {item['node']}")
    rows = []
    for i, (contract, target) in enumerate(exact.items()):
        shader, spec, push, bindings, groups, subgroup = contract
        name, new_groups = target
        for label, values in (("constants", spec), ("push", push), ("bindings", bindings)):
            catalogue.append(array(f"{label}_{i}", values))
        grid = lambda dims: ", ".join(f"{n}u" for n in dims)
        rows.append(f'  Dispatch{{"{shader}", "{name}", constants_{i}, push_{i}, bindings_{i}, {name}, '
                    f'{{{grid(groups)}}}, {{{grid(new_groups)}}}, {subgroup}u}}')
    catalogue.append(f"inline constexpr std::array<Dispatch, {len(rows)}> dispatches{{\n"
                     + ",\n".join(rows) + "\n};\n")
    (directory / "rife_mlir_net.h").write_text(prefix + "\n".join(catalogue) + "}  // namespace rife_mlir\n")
    return len(rows)


def net_code(text):
    text = replace_once(text, '#include "kirari_vk_backend_spirv.h"',
                        '#include "kirari_vk_backend_spirv.h"\n#include "rife_mlir_net.h"')
    text = replace_once(text, "Done NetEngine::append_to(Recorder& recorder, std::span<const BufferView> inputs,",
                        "Done NetEngine::append_to(Recorder& recorder, PipelineCache& pipelines,\n"
                        "                         std::span<const BufferView> inputs,")
    text = replace_once(text, "return append_dispatches(recorder, inputs, outputs, nullptr);",
                        "return append_dispatches(recorder, inputs, outputs, nullptr, &pipelines);")
    text = replace_once(text, "std::span<const BufferView> outputs, QueryPool* stamps) const {",
                        "std::span<const BufferView> outputs, QueryPool* stamps,\n"
                        "                                  PipelineCache* mlir) const {")
    return replace_once(text, "    if (auto ok = recorder.dispatch(*pipelines_[k], views, {}, push, d.groups); !ok) {",
                        """    const Pipeline* pipeline = pipelines_[k];
    auto groups = d.groups;
    if (mlir != nullptr) {
      const auto match = std::ranges::find_if(rife_mlir::dispatches, [&](const auto& candidate) {
        if (d.shader != candidate.original || d.groups != candidate.original_groups ||
            d.subgroup != candidate.subgroup || !std::ranges::equal(d.constants, candidate.constants) ||
            !std::ranges::equal(d.push, candidate.push) || 2 * d.bindings.size() != candidate.bindings.size())
          return false;
        for (std::size_t i = 0; i < d.bindings.size(); ++i) {
          if (static_cast<std::uint32_t>(d.bindings[i].kind) != candidate.bindings[2 * i] ||
              d.bindings[i].index != candidate.bindings[2 * i + 1])
            return false;
        }
        return true;
      });
      if (match == rife_mlir::dispatches.end())
        return mismatch(std::format("RIFE MLIR : dispatch {} absent du programme vérifié", d.shader));
      auto replacement = mlir->get({.shader = match->name,
                                    .buffers = static_cast<std::uint32_t>(views.size()),
                                    .push_bytes = static_cast<std::uint32_t>(push.size()),
                                    .spirv = match->spirv});
      if (!replacement) return std::unexpected(replacement.error());
      pipeline = *replacement;
      groups = match->groups;
    }
    if (auto ok = recorder.dispatch(*pipeline, views, {}, push, groups); !ok) {""")


def net_header(text):
    text = replace_once(text, "Done append_to(Recorder& recorder, std::span<const BufferView> inputs,",
                        "Done append_to(Recorder& recorder, PipelineCache& pipelines,\n"
                        "                 std::span<const BufferView> inputs,")
    return replace_once(text, "std::span<const BufferView> outputs, QueryPool* stamps) const;",
                        "std::span<const BufferView> outputs, QueryPool* stamps,\n"
                        "                         PipelineCache* mlir = nullptr) const;")


def rife_code(text):
    text = replace_once(text, '#include "mixed_spirv.h"', '#include "rife_mlir_glue.h"')
    for shader in ("cast", "entry", "finish"):
        text = replace_once(text, f"mixed_spirv::{shader}", f"rife_mlir::rife_motion_b2_{shader}")
    text = replace_once(text, '''  const bool early=k<=2;
  return grid_private_run(pipelines, recorder, early?"rife_motion_b2_glue_early":"rife_motion_b2_glue_late",
                     early?std::span<const std::uint32_t>(mixed_spirv::early):std::span<const std::uint32_t>(mixed_spirv::late), {}, buffers,''',
                        '''  return grid_private_run(pipelines, recorder, std::format("rife_motion_b2_glue{}", k),
                     rife_mlir::glue[static_cast<std::size_t>(k - 1)], {}, buffers,''')
    text = replace_once(text, '''  const std::array constants{motion ? 1U : 0U, !motion && warp == kernels::RifeWarp::CatmullRom ? 1U : 0U};
  return grid_private_run(pipelines, recorder, "rife_motion_b2_finish", rife_mlir::rife_motion_b2_finish, constants, buffers,''',
                        '''  if (!motion || warp != kernels::RifeWarp::Bilinear)
    return refuse(RefusalCode::InputMismatch, "RIFE MLIR : le contrat attend le flot bilinéaire");
  return grid_private_run(pipelines, recorder, "rife_motion_b2_finish", rife_mlir::rife_motion_b2_finish, {}, buffers,''')
    text = replace_once(text, "net().append_to(*recorder, std::span(&in, 1)",
                        "net().append_to(*recorder, pipelines_, std::span(&in, 1)")
    text = replace_once(text, "  context_.log().info(\"RIFE rejeu Vulkan privé", """  context_.log().info("RIFE 4.25 MLIR Vulkan : {} rejeux complets",
                      replay_modes_[0] + replay_modes_[1] + replay_modes_[2]);
  context_.log().info("RIFE rejeu Vulkan privé""")
    start = text.index("  if (std::ranges::none_of(pieces_")
    end = text.index("\n}\n\n}  // namespace", start)
    return text[:start] + """  if (std::ranges::any_of(pieces_, [](const auto& piece) { return piece->net().profiling(); }))
    return refuse(RefusalCode::FeatureUnavailable, "RIFE MLIR : horodatage par dispatch indisponible");
  auto replay = replay_for(*input, out_views, encode, first_block);
  if (!replay) {
    ++replay_refusals_;
    return std::unexpected(replay.error());
  }
  auto done = queue.submit(**replay);
  if (done) {
    encoded_from_ = *input;
    warm_ready_ = true;
    ++replay_modes_[static_cast<std::size_t>(encode)];
    replay_warm_ += first_block > 0;
    encodes_ += encode == ReplayEncode::Both ? 2U : encode == ReplayEncode::Second ? 1U : 0U;
  }
  return done;""" + text[end:]


def run(command, log):
    with log.open("w") as stream:
        subprocess.run(command, cwd=UPGRADE / "build", stdout=stream, stderr=subprocess.STDOUT,
                       check=True, timeout=60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compiled", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    compiled, out = args.compiled.resolve(), args.out.resolve()
    overlay = out / "overlay/src"
    directory = overlay / BACKEND
    directory.mkdir(parents=True, exist_ok=True)
    reference = json.loads((REPLAY / "private-build-v1.json").read_text())
    receipt_path = compiled / "receipt.json"
    receipt = json.loads(receipt_path.read_text())
    variants = make_headers(compiled, directory, receipt)
    transforms = {"rife_fused_engine.cpp": rife_code, "rife_fused_engine.h": lambda text: text,
                  "net_engine.cpp": net_code, "net_engine.h": net_header}
    diffs = []
    for filename, transform in transforms.items():
        original = (BASE / "overlay/src" / BACKEND / filename).read_text()
        updated = transform(original)
        (directory / filename).write_text(updated)
        diffs.extend(difflib.unified_diff(original.splitlines(True), updated.splitlines(True),
                                         fromfile=f"a/{BACKEND}/{filename}", tofile=f"b/{BACKEND}/{filename}"))
    (out / "runtime.patch").write_text("".join(diffs))
    objects, commands = {}, {}
    for filename in ("rife_fused_engine.cpp", "net_engine.cpp"):
        cmd = reference["commands"][filename][:]
        cmd.insert(1, f"-I{overlay}")
        cmd[cmd.index("-o") + 1] = str(out / (filename + ".o"))
        cmd[cmd.index("-c") + 1] = str(directory / filename)
        if "-Werror" not in cmd:
            cmd.insert(1, "-Werror")
        run(cmd, out / (filename + ".log"))
        commands[filename] = cmd
        objects[filename] = Path(cmd[cmd.index("-o") + 1])
    stock_archive = BASE / "libkirari_vk_backend.a"
    need(sha(stock_archive) == reference["archive_sha256"], "Archive du rejeu B2 modifiée")
    archive = out / stock_archive.name
    shutil.copyfile(stock_archive, archive)
    run(["ar", "r", str(archive), *(str(obj) for obj in objects.values())], out / "archive.log")
    link = [str(archive) if word == str(stock_archive) else word for word in reference["commands"]["link"]]
    module = out / "kirari_backend_vulkan.so"
    link[link.index("-o") + 1] = str(module)
    run(link, out / "link.log")
    commands["link"] = link
    nm = lambda path: sorted(line.split()[-1] for line in subprocess.check_output(
        ["nm", "-D", "--defined-only", path], text=True, timeout=30).splitlines())
    need(nm(module) == nm(BASE / module.name), "Symboles publics différents")
    result = {"scope": "RIFE 4.25 motion B2 1920x1088, all MLIR compute dispatches, CPU build only",
              "module": str(module), "module_sha256": sha(module), "archive_sha256": sha(archive),
              "baseline_module_sha256": sha(BASE / module.name), "shader_receipt_sha256": sha(receipt_path),
              "dispatch_contracts": variants, "public_exports": nm(module), "commands": commands,
              "gpu_accessed": False, "runtime_fallback": False}
    (out / "receipt.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(f"Module RIFE 4.25 MLIR complet : {module}")


if __name__ == "__main__":
    main()
