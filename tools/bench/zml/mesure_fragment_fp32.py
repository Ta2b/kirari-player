"""Chronométrage de fragments PJRT conservant les 32 bits de chaque élément dans deux mots FP16."""
import json
import subprocess

import numpy as np

from couche_span import cuda_environment, digest, records
import origine


def differences(a, b):
    delta = np.abs(a.astype(np.float64) - b)
    rms = float(np.sqrt(np.mean(np.square(delta))))
    scale = float(np.sqrt(np.mean(np.square(a, dtype=np.float64))))
    return {"rms": rms, "relative_l2": rms / scale, "p99_abs": float(np.quantile(delta, 0.99)),
            "max_abs": float(delta.max())}


def measure(args, spec, meta, reference=None):
    directory = args.sortie
    (directory / "case.json").write_text(json.dumps(spec, indent=2, ensure_ascii=False))
    env = cuda_environment(args.plugin)
    log = directory / "pjrt.tsv"
    with log.open("w") as stream:
        subprocess.run([args.banc, "measure-fragment", args.plugin, directory, str(args.passes), str(args.chauffe)],
                       env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    report = {"case": spec, **meta, "runner_sha256": digest(args.banc), "plugin_sha256": digest(args.plugin),
              "XLA_FLAGS": env.get("XLA_FLAGS"), "warmup": args.chauffe, "rounds": [], "memory_bytes": {}, "hlo": {}}
    records(args, log.read_text(), report, spec["variants"])
    if reference is not None:
        report["vs_onnx"] = {}
    outputs = []
    shape = spec["output"]
    if shape[-1] != 2:
        raise ValueError("deux mots de 16 bits par composante FP32 requis")
    for name in spec["variants"]:
        [cache] = directory.glob(f"{name}.mlir.*.0.pjrt")
        audit = origine.audit(directory / f"{name}.mlir", cache, directory)
        if audit["stablehlo_custom_calls"]:
            raise ValueError(f"{name} contient un appel externe avant compilation")
        report["hlo"][name] = audit
        value = np.fromfile(directory / f"{name}.fp16", "<f4").reshape(shape[:-1])
        if not np.isfinite(value).all() or not np.any(value):
            raise ValueError(f"sortie {name} non finie ou entièrement nulle")
        if reference is not None:
            if value.shape != reference.shape or not np.isfinite(reference).all():
                raise ValueError("oracle invalide")
            diff = value.astype(np.float64) - reference
            report["vs_onnx"][name] = {"rms": float(np.sqrt(np.mean(diff**2))), "max": float(np.max(np.abs(diff)))}
        outputs.append(value)
    report["fp32_elements"] = outputs[0].size
    report["fp32_bits_different"] = int(np.count_nonzero(outputs[0].view("<u4") != outputs[1].view("<u4")))
    report["fp32_difference"] = differences(*outputs)
    halves = [value.astype("<f2") for value in outputs]
    if all(np.isfinite(value).all() for value in halves):
        report["after_fp16_bits_different"] = int(np.count_nonzero(halves[0].view("<u2") != halves[1].view("<u2")))
        if np.any(halves[0]):
            report["after_fp16_difference"] = differences(*halves)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    (directory / "rapport.json").write_text(text + "\n")
    print(text)
    if report["fp32_bits_different"]:
        raise ValueError("résultats FP32 différents au bit près")
