"""Construit et audite le HALO acc16 avec dimensions et pas spécialisés."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import re
import subprocess


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Ancre différente : {old}")
    return source.replace(old, new)


def disassemble(module, asm):
    subprocess.run(["spirv-val", "--target-env", "vulkan1.2", module], check=True)
    subprocess.run(["spirv-dis", "--raw-id", module, "-o", asm], check=True)
    return asm.read_text()


def summarize(code):
    counts = collections.Counter(re.findall(r"^\s*(?:%\d+ = )?(Op\w+)", code, re.M))
    ptrs = re.findall(r"(%\d+) = OpTypePointer PushConstant ", code)
    addresses = set(re.findall(r"(%\d+) = OpAccessChain (?:" + "|".join(ptrs) +
                               r") ", code)) if ptrs else set()
    loads = re.findall(r"OpLoad %\d+ (%\d+)", code)
    return {**{op: counts[op] for op in ("OpLoad", "OpIMul", "OpLoopMerge", "OpControlBarrier", "OpMemoryBarrier",
                                         "OpCooperativeMatrixMulAddKHR", "OpCooperativeMatrixLoadKHR",
                                         "OpCooperativeMatrixStoreKHR")},
            "load_push_constant_sites": sum(address in addresses for address in loads)}


def freeze(module, out, arguments):
    constants = " ".join(f"{i}:{value}" for i, value in enumerate(arguments))
    subprocess.run(["spirv-opt", "--set-spec-const-default-value", constants, "--freeze-spec-const",
                    "--fold-spec-const-op-composite", "--eliminate-dead-branches",
                    "--eliminate-dead-code-aggressive", module, "-o", out], check=True)
    return disassemble(out, out.with_suffix(".spvasm"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slangc", type=Path)
    parser.add_argument("network_build", type=Path)
    parser.add_argument("stock_spirv", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--epilogue-driver-unroll", action="store_true",
                        help="Laisse le pilote dérouler les deux boucles de l'épilogue")
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    source = a.network_build / "halo-acc16.slang"
    previous = a.network_build / "halo-acc16.spv"
    if sha(source) != "5ff75479f2ec771f3b73e776b9a018c4ac5ffc2253c7b2d5358ae5d09fc38686" or (
        sha(previous) != "8d354866adcb418e8f478ac36f0452f6863adf823f1620c9f1d2fcb5171f7d0a"
    ):
        raise ValueError("Source ou module Slang déjà mesuré différents")
    if sha(a.stock_spirv) != "d721004ae1539da7fb2316f797a661cf3835f6706b89c142380ccf8a32edbb17":
        raise ValueError("Module Vulkan stock différent")
    derived = replace(source.read_text(), """struct Size {
    uint width;
    uint height;
    uint input_pitch;
    uint output_pitch;
};
[[vk::push_constant]] ConstantBuffer<Size> size;""", """[[vk::constant_id(0)]] const uint width = 960;
[[vk::constant_id(1)]] const uint height = 540;
[[vk::constant_id(2)]] const uint input_pitch = 64;
[[vk::constant_id(3)]] const uint output_pitch = 64;""").replace("size.", "")
    if a.epilogue_driver_unroll:
        body, epilogue = derived.split("    uint lane = WaveGetLaneIndex();\n")
        if epilogue.count("[ForceUnroll]") != 2:
            raise ValueError("Épilogue Slang différent")
        derived = body + "    uint lane = WaveGetLaneIndex();\n" + epilogue.replace("[ForceUnroll]", "[unroll]")
    candidate = a.out / "halo-acc16.slang"
    candidate.write_text(derived)
    raw = a.out / "halo-acc16.raw.spv"
    module = a.out / "halo-acc16.spv"
    subprocess.run([a.slangc, candidate, "-target", "spirv", "-profile", "spirv_1_5", "-fp-mode", "precise",
                    "-O3", "-warnings-as-errors", "all", "-warnings-disable", "41012",
                    "-entry", "main", "-o", raw], check=True)
    assembly = a.out / "halo-acc16.spvasm"
    code = disassemble(raw, assembly)
    assembly.write_text(replace(code, "OpCapability UniformAndStorageBuffer16BitAccess",
                                "OpCapability StorageBuffer16BitAccess"))
    subprocess.run(["spirv-as", "--target-env", "spv1.5", "--preserve-numeric-ids", assembly, "-o", module],
                   check=True)
    code = disassemble(module, assembly)
    assert sorted(re.findall(r"OpDecorate %\d+ SpecId (\d+)", code)) == ["0", "1", "2", "3"]
    old = summarize(disassemble(previous, a.out / "previous.spvasm"))
    alternate = summarize(code)
    assert alternate["load_push_constant_sites"] == 0 < old["load_push_constant_sites"]
    for op in ("OpCooperativeMatrixMulAddKHR", "OpCooperativeMatrixLoadKHR"):
        assert old[op] == alternate[op], op
    if a.epilogue_driver_unroll:
        assert len(re.findall(r"^\s*OpLoopMerge %\d+ %\d+ Unroll$", code, re.M)) == 2
        assert alternate["OpCooperativeMatrixStoreKHR"] == 1
    else:
        for op in ("OpControlBarrier", "OpMemoryBarrier", "OpCooperativeMatrixStoreKHR"):
            assert old[op] == alternate[op], op
    # Constantes exactes d'un dispatch C2 dense du plan f2a1..., avant retrait des branches mortes.
    stock_args = [1,1,0,1,1,0,64,64,1,1,64,540,960,64,540,960,3,3,1,1,1,1,1,1,1,1,0,0,0,0,
                  4,256,32,16,0,0,0,0,1,0]
    stock = freeze(a.stock_spirv, a.out / "stock-dense.spv", stock_args)
    pairs = {(64, 64):12,(256,64):3,(64,256):1}
    specialized = {}
    for (x,y), count in pairs.items():
        name = f"pitch-{x}-{y}"
        ir = freeze(module, a.out / f"{name}.spv", (960,540,x,y))
        assert not re.search(r"OpSpecConstant|PushConstant", ir)
        specialized[name] = {"dispatches":count, "size_bytes":(a.out / f"{name}.spv").stat().st_size,
                             **summarize(ir)}
    replay = (Path(__file__).parent.parent / "span-slang-halo-network/replay.cpp").read_text()
    replay = replace(replay, sha(previous), sha(module))
    replay = replace(replay, """  d.push = {960, 540};
  if (alias || half) d.push.insert(d.push.end(), {d.constants[6], d.constants[7]});
  d.constants.clear();""", """  const std::uint32_t x_pitch = d.constants[6], y_pitch = d.constants[7];
  d.push = {};
  d.constants.clear();
  if (half) {
    d.constants = {960, 540, x_pitch, y_pitch};
  } else {
    d.push = {960, 540};
    if (alias) d.push.insert(d.push.end(), {x_pitch, y_pitch});
  }""")
    replay = replace(replay, '"Une substitution a modifié un contrat de liaison");',
                     '"Une substitution a modifié un contrat de liaison");\n'
                     '        if (acc16(old))\n'
                     '          need(d.push.empty() && d.constants == std::vector<std::uint32_t>{\n'
                     '              960, 540, old.constants[6], old.constants[7]}, "ABI de spécialisation différente");')
    (a.out / "replay.cpp").write_text(replay)
    (a.out / "build.py").write_text((Path(__file__).parent.parent / "span-slang-halo-network/build.py").read_text())
    (a.out / "ir.json").write_text(json.dumps({
        "gpu_run":False, "epilogue_driver_unroll":a.epilogue_driver_unroll,
        "candidate_sha256":sha(module), "stock_sha256":sha(a.stock_spirv),
        "stock_dense_specialized":summarize(stock), "previous_slang":old, "slang_with_spec_constants":alternate,
        "slang_specialized":specialized}, indent=2)+"\n")


if __name__ == "__main__":
    main()
