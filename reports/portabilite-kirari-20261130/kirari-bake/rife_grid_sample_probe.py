#!/usr/bin/env python3
"""Compare le shader RIFE à GridSample ONNX Runtime sur CPU."""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort


ABS_TOL = 2e-6
CASES = (
    ("impair-multi-groupes", 7, 5, 35, 11, 3),
    ("source-largeur-1", 1, 7, 9, 3, 2),
    ("source-hauteur-1", 7, 1, 5, 9, 3),
    ("source-1x1", 1, 1, 3, 5, 3),
    ("sortie-1x1", 7, 5, 1, 1, 1),
)


def reference_session():
    def tensor(name, shape):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)

    node = helper.make_node("GridSample", ["source", "grille"], ["sortie"], align_corners=1,
                            mode="bilinear", padding_mode="border")
    graph = helper.make_graph([node], "rife_grid_sample_oracle",
                              [tensor("source", [1, "C", "SH", "SW"]), tensor("grille", [1, "OH", "OW", 2])],
                              [tensor("sortie", [1, "C", "OH", "OW"])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(model)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(model.SerializeToString(), sess_options=options, providers=["CPUExecutionProvider"])


def fixture(sw, sh, ow, oh, channels, seed):
    rng = np.random.default_rng(seed)
    source = rng.uniform(-1, 1, (channels, sh, sw)).astype("<f4")
    coords = rng.uniform(-1.75, 1.75, (oh, ow, 2)).astype("<f4")
    sentinels = np.array([[-2.25, -2.50], [2.25, 2.50], [-1, 1], [1, -1],
                          [-1, -1], [1, 1], [0, 0], [0.125, -0.3125]], dtype="<f4")
    count = min(ow * oh, len(sentinels))
    coords.reshape(-1, 2)[:count] = sentinels[:count]
    return source, coords


def reference(session, source, coords):
    values, = session.run(None, {"source": source[None], "grille": coords[None]})
    result = values[0]
    first = result.reshape(source.shape[0], -1)
    if not np.isfinite(result).all() or not np.array_equal(first[:, 0], source[:, 0, 0]):
        raise ValueError("oracle incohérent au bord supérieur gauche")
    if first.shape[1] > 1 and not np.array_equal(first[:, 1], source[:, -1, -1]):
        raise ValueError("oracle incohérent au bord inférieur droit")
    if source.shape[1:] == (1, 1) and not np.array_equal(result, np.broadcast_to(source, result.shape)):
        raise ValueError("oracle incohérent sur la source 1×1")
    return result


def compare(raw, expected):
    if raw.size != expected.size or not np.isfinite(raw).all():
        raise ValueError("sortie GPU incomplète ou non finie")
    error = np.abs(raw.reshape(expected.shape).astype(np.float64) - expected)
    maximum = float(error.max())
    if maximum > ABS_TOL:
        at = np.unravel_index(error.argmax(), error.shape)
        raise ValueError(f"écart {maximum:.9g} > {ABS_TOL:g} au canal, y, x {at}")
    return maximum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cpu-only", action="store_true", help="exécuter seulement les références ORT")
    mode.add_argument("--gpu", type=int, help="indice NCNN explicitement autorisé")
    parser.add_argument("--runner", type=Path)
    parser.add_argument("--shader", type=Path)
    args = parser.parse_args()
    if args.gpu is not None and (args.runner is None or args.shader is None):
        parser.error("--gpu exige --runner et --shader")
    session = reference_session()
    for seed, (name, sw, sh, ow, oh, channels) in enumerate(CASES):
        source, coords = fixture(sw, sh, ow, oh, channels, seed)
        expected = reference(session, source, coords)
        proof = {"cas": name, "forme_source_chw": list(source.shape), "forme_sortie_chw": list(expected.shape),
                 "oracle": f"ORT CPU {ort.__version__}", "valeurs": int(expected.size)}
        if args.gpu is not None:
            with tempfile.TemporaryDirectory(prefix="kirari-rife-grid-sample.") as tmp:
                entry, output = Path(tmp) / "input.f32", Path(tmp) / "output.f32"
                with entry.open("wb") as handle:
                    source.tofile(handle)
                    coords.transpose(2, 0, 1).tofile(handle)
                command = [str(args.runner.resolve()), str(args.shader.resolve()),
                           *map(str, (args.gpu, sw, sh, ow, oh, channels)), str(entry), str(output)]
                result = subprocess.run(command, timeout=15, capture_output=True, text=True)
                if result.returncode:
                    raise RuntimeError(f"{name} : sonde Vulkan {result.returncode}\n{result.stderr}")
                proof.update(gpu=result.stdout.strip(), max_abs=compare(np.fromfile(output, dtype="<f4"), expected),
                             atol=ABS_TOL)
        print(json.dumps(proof), flush=True)


if __name__ == "__main__":
    main()
