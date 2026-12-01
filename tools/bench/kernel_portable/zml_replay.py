"""Rejoue deux couches ZML déjà compilées sur la capture commune aux noyaux portables."""
import argparse
import ast
import json
from pathlib import Path
import re
import subprocess
import tempfile
from types import SimpleNamespace
import numpy as np
from qualifier import differences, digest, essai_exclusif
from couche_span import cuda_environment, records


def verify_constants(source, weights):
    text = source.read_text()
    kernel = re.search(r'dense<"0x([a-fA-F0-9]+)"> : tensor<64x3x3x64xf16>', text)
    bias = re.search(r'dense<(\[[^]]+\])> : tensor<64xf32>', text)
    if not kernel or not bias:
        raise ValueError(f"Poids KRSC ou biais introuvables dans {source}")
    packed = bytes.fromhex(kernel[1]) + np.asarray(ast.literal_eval(bias[1]), dtype="<f4").tobytes()
    if packed != weights:
        raise ValueError(f"Les poids diffèrent dans {source}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("banc", "plugin", "fixture", "oracle", "direct", "mixte", "sortie"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--temp", type=Path)
    args = parser.parse_args()
    args.sortie.mkdir(exist_ok=True, parents=True)
    image = args.fixture / "activations.f16"
    weights = (args.fixture / "poids.bin").read_bytes()
    shape = [1, 540, 960, 64]
    names = ["direct", "mixte"]
    report = {"activation": digest(image), "oracle": digest(args.oracle), "rounds": [], "memory_bytes": {}}
    with essai_exclusif(), tempfile.TemporaryDirectory(dir=args.temp) as td:
        tmp = Path(td)
        for label, src in zip(names, (args.direct,args.mixte), strict=True):
            verify_constants(src, weights)
            cache, = src.parent.glob(src.name + ".*.0.pjrt")
            (tmp/(label+".mlir")).symlink_to(src.resolve())
            (tmp/cache.name.replace(src.name,label+".mlir",1)).symlink_to(cache.resolve())
            report[label] = {"module": digest(src), "executable": digest(cache)}
        (tmp/"image.f16").symlink_to(image.resolve())
        (tmp/"case.json").write_text(json.dumps({"variants": names, "inputs": [{"file":"image.f16","shape":shape}],
                                                 "output":shape, "reuse_executables":True}))
        env = cuda_environment(args.plugin)
        env["LD_LIBRARY_PATH"] = (args.plugin.parents[2]/"zml-ld-library-path").read_text().strip()
        argv = [args.banc, "measure-fragment", args.plugin, tmp, "64", "16"]
        log = args.sortie/"mesure.tsv"
        with log.open("w") as stream:
            subprocess.run(argv, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
        records(SimpleNamespace(passes=64), log.read_text(), report, names)
        for label in names:
            report[label]["qualite"] = differences(tmp/(label+".fp16"),args.oracle,960,540)
        (args.sortie/"rapport.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
        print(report["rounds"])


if __name__ == "__main__":
    main()
