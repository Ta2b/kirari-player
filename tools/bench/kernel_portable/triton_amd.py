"""Compile la vraie convolution pour un GPU AMD sans devoir le connecter."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import tempfile

from qualifier import digest, essai_exclusif


def compiler(arch, out, width, height):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton_c64 import convolution

    wave = 32 if arch == "gfx1152" else 64
    constants = {"WIDTH": width, "HEIGHT": height, "BM": 64, "STAGES": 3}
    signature = {"X": "*fp16", "W": "*fp16", "B": "*fp32", "Y": "*fp16"}
    signature.update(dict.fromkeys(constants, "constexpr"))
    attrs = {(i,): [["tt.divisibility", 16]] for i in range(4)}
    src = ASTSource(convolution, signature, constexprs=constants, attrs=attrs)
    kernel = triton.compile(src, target=GPUTarget("hip", arch, wave),
                            options={"num_warps": 4, "num_stages": 3})
    metadata = kernel.metadata
    if metadata.global_scratch_size or metadata.profile_scratch_size or metadata.num_ctas != 1:
        raise RuntimeError("Ce lanceur requiert un CTA et aucun tampon scratch global ou de profil")
    for ext in ("ttgir", "amdgcn", "hsaco"):
        data = kernel.asm[ext]
        (out / f"{arch}.{ext}").write_bytes(data.encode() if isinstance(data, str) else data)
    ops = Counter(re.findall(r"^\s*(v_(?:mfma|wmma|dot|fma|mac|pk_fma)\w*)\s", kernel.asm["amdgcn"], re.M))
    report = {"triton": triton.__version__, "cible": arch, "wave": wave,
              "symbole": kernel.name, "threads": metadata.warp_size * metadata.num_warps,
              "blocs": (width * height + 63) // 64, "partage_dynamique": metadata.shared,
              "dimensions": [width, height], "hsaco": f"{arch}.hsaco",
              "kernarg": ["activation", "poids", "biais", "sortie", "null", "null"],
              "noyau_sha": digest(Path(__file__).with_name("triton_c64.py")),
              "hsaco_sha": digest(out / f"{arch}.hsaco"), "instructions": ops}
    (out / f"{arch}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(arch, dict(ops))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arch", choices=("gfx1152", "gfx942"))
    parser.add_argument("resultats", type=Path)
    parser.add_argument("--dimensions", choices=("31x17", "960x540"), default="960x540")
    args = parser.parse_args()
    args.resultats.mkdir(parents=True, exist_ok=True)
    with essai_exclusif(), tempfile.TemporaryDirectory(dir=args.resultats) as temp:
        os.environ["TRITON_CACHE_DIR"] = temp
        width, height = map(int, args.dimensions.split("x"))
        compiler(args.arch, args.resultats, width, height)
