"""Contrôle du SPIR-V HALO TM4 SG8, de ses tuiles et de ses barrières."""
import json
from pathlib import Path
import re
import sys


def main():
    source = Path(sys.argv[1]).read_text()
    constants = {i: int(v) for i, v in re.findall(r"^\s*(%\d+) = OpConstant %\d+ (\d+)\s*$", source, re.M)}
    assert "LocalSize 256 1 1" in source and "BuiltIn SubgroupId" in source
    assert "FPRoundingMode RTE" in source and "OpMemoryModel Logical Vulkan" in source
    f16, = re.findall(r"^\s*(%\d+) = OpTypeFloat 16\s*$", source, re.M)
    f32, = re.findall(r"^\s*(%\d+) = OpTypeFloat 32\s*$", source, re.M)
    u32, = re.findall(r"^\s*(%\d+) = OpTypeInt 32 0\s*$", source, re.M)
    uint4, = re.findall(r"^\s*(%\d+) = OpTypeVector " + u32 + r" 4\s*$", source, re.M)
    array = {name: (typ, constants[n]) for name, typ, n in re.findall(
        r"^\s*(%\d+) = OpTypeArray (%\d+) (%\d+)\s*$", source, re.M)}
    ptr = dict(re.findall(r"(%\d+) = OpTypePointer Workgroup (%\d+)", source))
    shared = [array[ptr[p]] for p in re.findall(r"OpVariable (%\d+) Workgroup", source)]
    assert sorted(shared) == sorted([(uint4, 2448), (f32, 2048)])
    coop = {name: (typ, constants[scope], constants[m], constants[n], constants[use])
            for name, typ, scope, m, n, use in re.findall(
                r"(%\d+) = OpTypeCooperativeMatrixKHR (%\d+) (%\d+) (%\d+) (%\d+) (%\d+)", source)}
    assert sorted(coop.values()) == sorted([(f16, 3, 16, 16, 0), (f16, 3, 16, 16, 1),
                                            (f32, 3, 16, 16, 2)])
    rows = [line.split("OpCooperativeMatrixLoadKHR ", 1)[1].split()
            for line in source.splitlines() if "OpCooperativeMatrixLoadKHR " in line]
    assert [(coop[row[0]][4], constants[row[3]]) for row in rows] == [(0, 2)] * 4 + [(1, 64)] * 4
    mma = re.findall(r"OpCooperativeMatrixMulAddKHR ([^\n]+)", source)
    assert len(mma) == 16 and all(len(op.split()) == 4 for op in mma)
    ct = [tuple(constants[x] for x in args) for args in re.findall(
        r"OpControlBarrier (%\d+) (%\d+) (%\d+)", source)]
    assert ct.count((2, 2, 0x108)) == 2 and ct.count((3, 3, 0x108)) == 32 and len(ct) == 34
    assert sorted(int(b) for b in re.findall(r"OpDecorate %\d+ Binding (\d+)", source)) == [0, 1, 2, 5]
    print(json.dumps({"local_threads": 256, "tile_pixels": [16, 32], "output_channels": 64,
                      "shared_a_bytes": 39168, "shared_c_bytes": 8192, "shared_bytes": 47360,
                      "global_weight_stride_half": 64, "halo_stride_uvec4": 2,
                      "mma_sites_per_tap": 16, "workgroup_barrier_sites": 2,
                      "workgroup_barriers_runtime": 5, "subgroup_barrier_sites": 32}, indent=2))


if __name__ == "__main__":
    main()
