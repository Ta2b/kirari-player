"""Étend l'implantation HALO qualifiée aux tranches Nhwc16 d'un alias Concat."""
import argparse
import hashlib
from pathlib import Path
import re
import subprocess


def backend_storage(module, out):
    source = out.with_suffix(".source.spvasm")
    assembly = out.with_suffix(".spvasm")
    subprocess.run(["spirv-dis", "--raw-id", module, "-o", source], check=True)
    words = source.read_text()
    cap = "OpCapability UniformAndStorageBuffer16BitAccess"
    if words.count(cap) != 1 or re.search(r"OpVariable %\d+ Uniform\s*$", words, re.M):
        raise ValueError(f"Le module {module} ne correspond pas au contrat SSBO attendu")
    assembly.write_text(words.replace(cap, "OpCapability StorageBuffer16BitAccess"))
    subprocess.run(["spirv-as", "--target-env", "spv1.5", "--preserve-numeric-ids", assembly, "-o", out],
                   check=True)
    subprocess.run(["spirv-val", "--target-env", "vulkan1.2", out], check=True)
    print(f"{out.name} {hashlib.sha256(out.read_bytes()).hexdigest()}")
    return assembly

def compile_source(slangc, root, name, source):
    src = root / (name + ".slang")
    raw = root / (name + "-raw.spv")
    src.write_text(source)
    subprocess.run([slangc, src, "-target", "spirv", "-profile", "spirv_1_5", "-fp-mode", "precise",
                    "-O3", "-warnings-as-errors", "all", "-warnings-disable", "41012",
                    "-entry", "main", "-o", raw], check=True)
    return backend_storage(raw, root / (name + ".spv"))


def acc16(source):
    definitions = "typealias C = CoopMat<float, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>;"
    for before, after in (
        (definitions, definitions.replace("C =", "C32 =") + "\n" + definitions.replace("float", "half")),
        ("C(0.0)", "C(half(0))"),
        ("coopMatMulAdd<float, false>", "coopMatMulAdd<half, false>"),
        ("accum[r * OutputTiles + j].Store<CoopMatMatrixLayout.RowMajor>(tile, sg * TileElements, 16);",
         "const C reduced = accum[r * OutputTiles + j];\n"
         "            const C32 wide = spirv_asm { result : $$C32 = OpFConvert $reduced; };\n"
         "            wide.Store<CoopMatMatrixLayout.RowMajor>(tile, sg * TileElements, 16);"),
        ("tile[sg * TileElements + i] + bias[co]", "clamp(tile[sg * TileElements + i], -60000.0, 60000.0) + bias[co]"),
    ):
        if source.count(before) != 1:
            raise ValueError(f"Ancre HALO acc16 inattendue : {before}")
        source = source.replace(before, after)
    return source


def check_acc16(ir):
    half, = re.findall(r"^\s*(%\d+) = OpTypeFloat 16\s*$", ir, re.M)
    full, = re.findall(r"^\s*(%\d+) = OpTypeFloat 32\s*$", ir, re.M)
    matrices = dict(re.findall(r"(%\d+) = OpTypeCooperativeMatrixKHR (%\d+) %\d+ %\d+ %\d+ %\d+", ir))
    mma = re.findall(r"OpCooperativeMatrixMulAddKHR (%\d+)", ir)
    cast = [m for m in re.findall(r"OpFConvert (%\d+)", ir) if matrices.get(m) == full]
    if len(mma) != 16 or any(matrices[m] != half for m in mma) or len(cast) != 16:
        raise ValueError("Accumulation FP16 / élargissement coopératif différents")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slangc", type=Path)
    parser.add_argument("qualified_dense", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    base = Path(__file__).parent.parent / "span-slang-halo-direct"
    args.out.mkdir(parents=True, exist_ok=True)
    source = (base / "halo_relu.slang").read_text()
    for before, after in (
        ("    uint height;", "    uint height;\n    uint input_pitch;\n    uint output_pitch;"),
        ("uint(x)) * Channels + chunk", "uint(x)) * size.input_pitch + chunk"),
        ("(y * size.width + x) * Channels + co", "(y * size.width + x) * size.output_pitch + co"),
    ):
        if source.count(before) != 1:
            raise ValueError(f"Ancre HALO inattendue : {before}")
        source = source.replace(before, after)
    if hashlib.sha256(args.qualified_dense.read_bytes()).hexdigest() != (
        "11f4f09d374afa7738fee9a9fff5907e21e99e88b4c6ddb1d1ade5521fc89b41"
    ):
        raise ValueError("Module dense qualifié différent")
    backend_storage(args.qualified_dense, args.out / "halo-dense.spv")
    asm = compile_source(args.slangc, args.out, "halo-stride", source)
    acc = compile_source(args.slangc, args.out, "halo-acc16", acc16(source))
    check_acc16(acc.read_text())
    with (args.out / "halo-stride.ir.json").open("w") as log:
        subprocess.run(["python3", "-B", base / "check_ir.py", asm], stdout=log, check=True)
    ir = asm.read_text()
    if not re.search(r"OpMemberDecorate (%\d+) 0 Offset 0\s+OpMemberDecorate \1 1 Offset 4\s+"
                     r"OpMemberDecorate \1 2 Offset 8\s+OpMemberDecorate \1 3 Offset 12", ir):
        raise ValueError("ABI de pas de pixel inattendue")


if __name__ == "__main__":
    main()
