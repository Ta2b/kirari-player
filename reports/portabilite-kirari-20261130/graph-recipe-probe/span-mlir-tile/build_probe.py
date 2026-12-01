#!/usr/bin/env python3
"""Réutilise le prévol MLIR Vulkan pour comparer les deux grilles du seul nœud 42."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from build import CORPUS, EXACT, HERE, RECEIPT, scalar

PARITY = CORPUS.parent / "mlir-parity"
sys.path.insert(0, str(PARITY))
import parity


def replace_once(text, old, updated):
    scalar.need(text.count(old) == 1, f"Ancre de la sonde {old[:105]}")
    return text.replace(old, updated)


def specialized_probe(out):
    original = (PARITY / "probe.cpp").read_text()
    original = replace_once(original, "return queue.queueFlags & VK_QUEUE_COMPUTE_BIT;",
                            "return (queue.queueFlags & VK_QUEUE_COMPUTE_BIT) && queue.timestampValidBits;")
    original = replace_once(original, "  gpu.family = static_cast<U>(family - families.begin());",
                            "  gpu.family = static_cast<U>(family - families.begin());\n"
                            "  gpu.timestamp_bits = family->timestampValidBits;")
    original = replace_once(original, "VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;",
                            "VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |\n"
                            "        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;")
    original = replace_once(original, '"mémoire SSBO visible cohérente absente"',
                            '"mémoire SSBO locale, visible et cohérente absente"')
    original = replace_once(original, "  VkFence fence{};", "  VkFence fence{};\n  VkQueryPool timestamps{};")
    original = replace_once(original, "    if (fence) vkDestroyFence(device, fence, nullptr);",
                            "    if (fence) vkDestroyFence(device, fence, nullptr);\n"
                            "    if (timestamps) vkDestroyQueryPool(device, timestamps, nullptr);")
    original = replace_once(original, "std::span<MappedBuffer* const> buffers) {",
                            "std::span<MappedBuffer* const> buffers, bool full = false) {")
    original = replace_once(original, "    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};",
                            """    if (full) {
      VkQueryPoolCreateInfo query{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
      query.queryType = VK_QUERY_TYPE_TIMESTAMP;
      query.queryCount = 2;
      ck(vkCreateQueryPool(device, &query, nullptr, &timestamps));
    }
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};""")
    original = replace_once(original,
                            "    for (const Tile& tile : f.tiles) vkCmdDispatchBase(command, tile[0], tile[1], tile[2], 1, 1, 1);",
                            """    if (full) {
      vkCmdResetQueryPool(command, timestamps, 0, 2);
      vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, timestamps, 0);
      vkCmdDispatch(command, f.grid[0], f.grid[1], f.grid[2]);
      vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, timestamps, 1);
    } else {
      for (const Tile& tile : f.tiles) vkCmdDispatchBase(command, tile[0], tile[1], tile[2], 1, 1, 1);
    }""")
    source = out / "probe.cpp"
    source.write_text("#define main base_main\n" + original + "\n#undef main\n"
                      + (HERE / "paired_probe.inc").read_text())
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compiled", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    compiled, out = args.compiled.resolve(), args.out.resolve()
    out.mkdir(exist_ok=True)
    built = json.loads((compiled / "receipt.json").read_text())
    routes = json.loads(RECEIPT.read_text())
    job = json.loads(parity.JOBS.read_text())["pieces"][EXACT]
    config = routes["routes"][EXACT]
    along = {"ordered-scalar": built["scalar_no_contraction"], "tiled": built["tiled"]}
    binaries = {name: compiled / name / "conv.spv" for name in along}
    scalar.need(all(scalar.sha(binary) == along[name]["spirv_sha256"] for name, binary in binaries.items()),
                "SPIR-V compilés modifiés")
    scalar.need(built["route"] == EXACT and built["scalar_grid"] == [60, 68, 64]
                and built["tiled_grid"] == [15, 68, 32], "Grilles de la sonde")
    module = {"local": built["local_size"], "grid": built["scalar_grid"], "bindings": built["bindings"]}
    seed = 0x42C064
    counts = parity.write_fixture(out, job, config, module, seed)
    source = specialized_probe(out)
    binary = out / "paired_probe"
    command = ["c++", "-std=c++23", "-O2", "-Wall", "-Wextra", "-Wpedantic", "-Werror",
               "-Wno-missing-field-initializers", f"-I{scalar.ROOT / 'src'}", "-I/home/ta2b/ajp-deps/include",
               str(source), str(scalar.ROOT / "src/kernels/ref/half.cpp"), "-Wl,-l:libvulkan.so.1", "-o", str(binary)]
    subprocess.run(command, check=True, timeout=30)
    checks = {name: json.loads(subprocess.check_output([binary, "check", out, shader], text=True, timeout=10))
              for name, shader in binaries.items()}
    manifest = {"probe_sha256": scalar.sha(binary), "compile_command": command, "gpu_accessed": False,
                "fixture_salt": seed, "fixture_sha256": {name: scalar.sha(out / name)
                    for name in ("weights.bin", "bias.bin", "case.txt")},
                "source_job": job, "preflights": checks, "sparse_oracle_counts": counts,
                "bytes_in_device_local_host_visible_ssbo": counts[-1],
                "run_argv": [str(binary), "pair", "GPU_UUID", str(out), *(str(s) for s in binaries.values()), "3"]}
    (out / "receipt.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"Sonde compilée, {counts[1]} échantillons de l'oracle CPU, aucun GPU")


if __name__ == "__main__":
    main()
