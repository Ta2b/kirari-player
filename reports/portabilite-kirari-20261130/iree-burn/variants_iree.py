"""Compile des variantes de lowering Vulkan sans changer ONNX, poids ou ABI FP16, aucun GPU."""
import argparse
import json
import os

from graphs import HERE, sha
from run_iree import NATIVE, unpack, invoke, result

VARIANTS = {
    "generalize-matmul": ["--iree-opt-generalize-matmul=true"],
    "im2col": ["--iree-global-opt-use-im2col-for-convs=true"],
    "o2": ["--iree-opt-level=O2"],
    "no-default-tuning": ["--iree-codegen-enable-default-tuning-specs=false"],
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("graphs", nargs="+", choices=["temporalfix", "span"])
    p.add_argument("--target", choices=["ada", "rdna3"], default="ada")
    p.add_argument("--variant", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    args = p.parse_args()
    out = HERE / "artifacts"
    parent = out / "variants"
    parent.mkdir(exist_ok=True)
    original = json.loads((out / "iree-compilation.json").read_text())
    prefix = HERE / ".tools" / "unpacked"
    native_fd = unpack("compiler", prefix)
    failed = False
    try:
        compiler = prefix / NATIVE / "iree-compile"
        for name in args.graphs:
            fact = original[name]
            mlir = out / fact["import"]["artifact"]
            if sha(mlir) != fact["import"]["sha256"] or len(fact["inputs"]) != 1 or (
                    fact["inputs"][0]["type"] != "FLOAT16" or fact["outputs"][0]["type"] != "FLOAT16"):
                raise ValueError("MLIR attesté ou dtype modifié")
            for variant in args.variant:
                stem = f"{name}-{args.target}-{variant}"
                log = parent / (stem + ".log")
                path = parent / (stem + ".vmfb")
                report = parent / (stem + ".json")
                if log.exists() or path.exists() or report.exists():
                    raise FileExistsError(f"Essai déjà présent, résultat à conserver : {stem}")
                flags = ["--iree-hal-target-device=vulkan", f"--iree-vulkan-target={args.target}",
                         "--iree-vulkan-dispatch-abi=descriptors", "--iree-opt-numeric-precision-reduction=false",
                         *VARIANTS[variant]]
                rc = invoke([compiler, *flags, mlir, "-o", path], log, prefix, timeout=90)
                evidence = {"graph": name, "source_sha256": fact["sha256_source"], "mlir_sha256": sha(mlir),
                            "input": fact["inputs"], "output": fact["outputs"], "target": args.target,
                            "flags": flags, "compile": result(rc, log, path), "execution": "not-run"}
                with report.open("x") as stream:
                    stream.write(json.dumps(evidence, indent=2) + "\n")
                failed |= rc != 0
    finally:
        os.close(native_fd)
        (prefix / NATIVE / "libIREECompiler.so").unlink(missing_ok=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
