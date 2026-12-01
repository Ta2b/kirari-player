#!/usr/bin/env python3
"""Réutilise la sonde Vulkan MLIR pour une InstanceNormalization isolée."""

import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "span/mlir-parity/probe.cpp"
ROOT = HERE.parents[4]


def replace(text, old, updated):
    if text.count(old) != 1:
        raise ValueError(f"Ancre de la sonde absente ou ambiguë {old[:90]}")
    return text.replace(old, updated)


def main():
    out = HERE / "probe"
    out.mkdir(exist_ok=True)
    source = out / "probe.cpp"
    raw = BASE.read_text()
    raw = raw[:raw.index("U raw(")]
    raw = raw[:raw.index("constexpr std::size_t kMaxBytes")] + raw[raw.index("Uuid parse_uuid("):]
    raw = raw[:raw.index("U pattern(")] + raw[raw.index("struct Pipeline {"):]
    raw = replace(raw, "struct Pipeline {", """struct Push { U channels, spatial; float epsilon; };
static_assert(sizeof(Push) == 12);
struct Pipeline {""")
    raw = replace(raw, "const Fixture& f, std::span<MappedBuffer* const> buffers) {",
                  "const std::vector<U>& shader_words, std::span<MappedBuffer* const> buffers, "
                  "const Push& push, U batch) {")
    raw = replace(raw, "    pl.pSetLayouts = &descriptor_layout;",
                  """    pl.pSetLayouts = &descriptor_layout;
    const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push)};
    pl.pushConstantRangeCount = 1;
    pl.pPushConstantRanges = &range;""")
    raw = replace(raw, "f.shader.size()", "shader_words.size()")
    raw = replace(raw, "f.shader.data()", "shader_words.data()")
    raw = replace(raw, 'pc.stage.pName = "conv";', 'pc.stage.pName = "main";')
    raw = replace(raw, "    for (const Tile& tile : f.tiles) vkCmdDispatchBase(command, tile[0], tile[1], tile[2], 1, 1, 1);",
                  """    vkCmdPushConstants(command, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push), &push);
    vkCmdDispatch(command, push.channels, batch, 1);""")
    source.write_text(raw + "}  // namespace\n" + (HERE / "fixture.inc").read_text())
    exe = out / "probe"
    flags = ["c++", "-std=c++23", "-O2", "-Wall", "-Wextra", "-Wpedantic", "-Werror",
             "-Wno-missing-field-initializers", f"-I{ROOT / 'src'}", "-I/home/ta2b/ajp-deps/include",
             str(source), str(ROOT / "src/kernels/ref/half.cpp"), "-Wl,-l:libvulkan.so.1", "-o", str(exe)]
    with (out / "build.log").open("w") as log:
        subprocess.run(flags, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=30)
    shader = HERE / "instance_normalization.spv"
    receipt = json.loads(subprocess.check_output([exe, "--check", shader], text=True, timeout=15))
    receipt.update(command=flags, gpu_accessed=False,
                   shader_sha256=hashlib.sha256(shader.read_bytes()).hexdigest(),
                   probe_sha256=hashlib.sha256(exe.read_bytes()).hexdigest())
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("Sonde Vulkan de référence compilée, prévol CPU uniquement.")


if __name__ == "__main__":
    main()
