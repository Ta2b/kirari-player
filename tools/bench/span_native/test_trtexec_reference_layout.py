"""Régression matérielle du comparateur trtexec : référence logique, sortie HWC8 paddée."""

import argparse
from pathlib import Path
import subprocess

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from qualify_trt import command, digest, write_json
from qualify_trt_linear import bindings, layout, pack


def model(path, shape):
    # Conv 1×1 exacte, aux valeurs et canaux distincts : y[c] = x[c] * (c + 2).
    weights = np.diag(np.array([2, 3, 4], dtype=np.float16)).reshape(3, 3, 1, 1)
    graph = helper.make_graph([helper.make_node("Conv", ["x", "w"], ["y"], kernel_shape=[1, 1])],
                              "reference-layout", [helper.make_tensor_value_info("x", TensorProto.FLOAT16, shape)],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT16, shape)],
                              [numpy_helper.from_array(weights, "w")])
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 16)], ir_version=9), path)


def verify(trtexec, root, fmt):
    root.mkdir()
    shape = (1, 3, 4, 5)
    source = root / "model.onnx"
    model(source, shape)
    plan, report = root / "model.plan", root / "layers.json"
    inp = np.arange(60, dtype=np.float16).reshape(shape)
    pack(inp, fmt).tofile(root / "input.f16")
    expected = (inp * np.array([2, 3, 4], dtype=np.float16)[None, :, None, None]).astype("<f2")
    expected.tofile(root / "exact.f16")
    changed = expected.copy()
    changed[0, 2, -1, -1] += 1  # le préfixe contigu HWC8 tronqué n'atteint pas ce pixel
    changed.tofile(root / "last-pixel.f16")
    flags = ["--inputIOFormats=hwc8", "--outputIOFormats=hwc8"] if fmt == "hwc8" else []
    command([trtexec, f"--onnx={source}", f"--saveEngine={plan}", "--skipInference",
             "--builderOptimizationLevel=3", "--profilingVerbosity=detailed", f"--exportLayerInfo={report}",
             *flags], root, "build")
    assert [layout(t) for t in bindings(report)] == [fmt, fmt], "format effectif différent du test"
    outcomes = []
    for name, should_pass in (("exact", True), ("last-pixel", False)):
        argv = [trtexec, f"--loadEngine={plan}", f"--loadInputs=x:{root / 'input.f16'}",
                f"--loadRefOutputs=y:{root / (name + '.f16')}", "--accuracyAlgorithm=lInf",
                "--accuracyThreshold=0.001", "--warmUp=0", "--duration=0", "--iterations=1"]
        write_json(root / f"{name}.command.json", [str(x) for x in argv])
        with (root / f"{name}.log").open("w") as log:
            run = subprocess.run(argv, cwd=root, stdout=log, stderr=subprocess.STDOUT, timeout=60)
        log_text = (root / f"{name}.log").read_text()
        assert "Accuracy loss for tensor y" in log_text, "le comparateur n'a pas été exécuté"
        passed = run.returncode == 0
        outcomes.append({"case": name, "expected_pass": should_pass, "actual_pass": passed,
                         "returncode": run.returncode, "matched": passed == should_pass})
        print(fmt, name, passed, "attendu", should_pass, flush=True)
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trtexec", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--format", choices=("chw", "hwc8", "both"), default="both")
    args = parser.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    formats = ("chw", "hwc8") if args.format == "both" else (args.format,)
    results = {fmt: verify(args.trtexec.resolve(), root / fmt, fmt) for fmt in formats}
    write_json(root / "results.json", {"trtexec_sha256": digest(args.trtexec.resolve()), "results": results})
    return 0 if all(case["matched"] for rows in results.values() for case in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
