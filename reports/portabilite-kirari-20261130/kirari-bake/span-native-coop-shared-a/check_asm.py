"""Contrôle structure du IR SPIR-V, sans pilote Vulkan."""
import json
from pathlib import Path
import re
import sys


def main():
    source = Path(sys.argv[1]).read_text()
    sg = int(sys.argv[2])
    n = 16
    line_constants = re.findall(r"^\s*(%\d+) = OpConstant %\d+ (\d+)\s*$", source, re.MULTILINE)
    constants = {i: int(v) for i, v in line_constants}
    float16, = re.findall(r"^\s*(%\d+) = OpTypeFloat 16\s*$", source, re.MULTILINE)
    matrix_pattern = r"^\s*(%\d+) = OpTypeCooperativeMatrixKHR (%\d+) (%\d+) (%\d+) (%\d+) (%\d+)\s*$"
    matrices = {}
    for name, component, scope, rows, cols, use in re.findall(matrix_pattern, source, re.MULTILINE):
        assert component == float16 and constants[scope] == 3
        matrices[name] = (constants[rows], constants[cols], constants[use])
    assert sorted(matrices.values()) == sorted([(16, 16, 0), (16, n, 1), (16, n, 2)])
    mma = [line.split("OpCooperativeMatrixMulAddKHR ", 1)[1].split()
           for line in source.splitlines() if "OpCooperativeMatrixMulAddKHR " in line]
    assert len(mma) in (1, 4)
    assert all(len(operands) == 4 and matrices[operands[0]] == (16, n, 2) for operands in mma)
    loads = len(re.findall(r"OpCooperativeMatrixLoadKHR ", source))
    stores = len(re.findall(r"OpCooperativeMatrixStoreKHR ", source))
    assert "OpMemoryModel Logical Vulkan" in source and "VulkanMemoryModelDeviceScope" in source
    assert "OpExtension \"SPV_KHR_cooperative_matrix\"" in source and "OpCapability StorageBuffer16BitAccess" in source
    barriers = re.findall(r"OpControlBarrier (%\d+) (%\d+) (%\d+)", source)
    assert len(barriers) == 4
    assert all([constants[arg] for arg in operands] == [2, 2, 0x108] for operands in barriers)
    assert loads in (2, 8) and stores in (1, 4) and "OpLoopMerge" in source
    assert len(re.findall(r"OpDecorate %\d+ Binding [0-4]\b", source)) == 5
    parameter, = re.findall(r'OpName (%\d+) "parameter"', source)
    pushes = [int(offset) for offset in re.findall(r"OpMemberDecorate " + parameter + r" \d+ Offset (\d+)", source)]
    assert pushes == [0, 4, 8, 12, 16]
    arrays = {name: constants[count] for name, count in
              re.findall(r"(%\d+) = OpTypeArray " + float16 + r" (%\d+)", source)}
    pointers = dict(re.findall(r"(%\d+) = OpTypePointer Workgroup (%\d+)", source))
    workgroup = [arrays[pointers[pointer]] for pointer in
                 re.findall(r"OpVariable (%\d+) Workgroup", source)]
    assert sorted(workgroup) == sorted((4 * 18 * 64, sg * 4 * 16 * n, sg * 4 * 16 * n))
    assert f"LocalSize {32 * sg} 1 1" in source and "FPRoundingMode RTE" in source
    assert "BuiltIn SubgroupId" in source
    print(json.dumps({"M": 16, "N": n, "K": 16, "components": "f16/f16/f16/f16",
                      "subgroups_per_group": sg, "scope": "Subgroup", "subgroup_must_be": 32, "matmuladd_static": len(mma),
                      "barriers_static": 4, "loads_static": loads, "stores_static": stores,
                      "mma_per_group_runtime": sg * 48,
                      "shared_bytes": 2 * sum(workgroup)}, indent=2))


if __name__ == "__main__":
    main()
