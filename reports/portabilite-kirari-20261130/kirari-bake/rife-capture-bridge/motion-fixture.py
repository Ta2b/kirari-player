#!/usr/bin/env python3
"""Reproduit la fixture de réutilisation RIFE et mesure ses sorties mouvement."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[4]
DIAGNOSTIC = ROOT / "reports/portabilite-kirari-20261130/rife-fused-diagnostic"
TRIPLET = ROOT / "reports/nvidia-stack-upgrade-20261130/gmfss-split-product/midpoint-triplet18"
TRIPLET_SHA = "a6dc042e0e49a6bfe0fa1e4e979bab06b71b5c0a4d7e1df6c8e755547587460a"
MODEL = ROOT / "build/lecteur-zml/src/app/models/rife/rife_v4.25.onnx"
MODEL_SHA = "de0fb71ae50fe082eb3903fd5cf752063dea5e9fd61e8bbf3c4577e11b877c9c"
BOTH_SHA = "31d9093da3c9696c53942f65540cea85e937ea83070bba6bb087874a48607cc7"
FIXTURE = ROOT / "build/kirari-bake/rife-motion-fixture"
H, W = 1088, 1920
CROP = slice(4, 1084)
CASES = {"both": ("A", "C", .5), "times": ("A", "C", .75), "next": ("C", "B", .5)}
FIELDS = {"flow": (4, H, W), "mask": (1, H, W)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False) + "\n")


def read_binary(path, dtype, shape):
    require(path.stat().st_size == int(np.prod(shape)) * np.dtype(dtype).itemsize,
            f"Taille ou format différent : {path}")
    return np.fromfile(path, dtype=dtype).reshape(shape)


def write_array(path, data):
    pending = path.with_suffix(path.suffix + ".pending")
    data.tofile(pending)
    pending.replace(path)


def make_inputs(out):
    sys.path.insert(0, str(DIAGNOSTIC))
    from mixed_wide_cpu import padded_inputs

    receipt = TRIPLET / "inputs.json"
    require(digest(receipt) == TRIPLET_SHA, "Reçu de triplet Nia différent")
    meta = json.loads(receipt.read_text())
    require(meta["shape"] == [1, 3, 1080, W] and meta["dtype"] == "<f2", "Format du triplet différent")
    source = Path(meta["source"])
    require(digest(source) == meta["source_sha256"], "Source vidéo différente")
    frames, stamps = {}, {}
    for row, name, pts in zip(meta["frames"], "ABC", (751, 792, 834), strict=True):
        require(row["file"] == f"{name}.f16" and row["pts"] == pts, f"Image du triplet différente : {name}")
        frame_path = TRIPLET / row["file"]
        require(digest(frame_path) == row["sha256"], f"Empreinte de l’image différente : {name}")
        frames[name] = read_binary(frame_path, "<f2", (3, 1080, W))
        stamps[name] = {"pts_ms": pts, "sha256": row["sha256"], "file": str(frame_path.relative_to(ROOT))}

    out.mkdir(parents=True, exist_ok=True)
    evidence = {}
    for case, (a, b, t) in CASES.items():
        pair = padded_inputs(frames[a], frames[b], H, W)
        pair[6, 0, 0] = t
        path = out / f"{case}.f16"
        write_array(path, pair)
        evidence[case] = {"pair": [a, b], "pts_ms": [stamps[a]["pts_ms"], stamps[b]["pts_ms"]],
                          "time": t, "input_sha256": digest(path)}
    both, times, following = (
        read_binary(out / f"{case}.f16", "<f2", (11, H, W)).view(np.uint16) for case in CASES
    )
    require(evidence["both"]["input_sha256"] == BOTH_SHA, "Entrée A,C différente de la fixture historique")
    require(np.array_equal(np.flatnonzero(both != times), [6 * H * W]) and
            times[6, 0, 0] == np.float16(.75).view(np.uint16), "Le nouvel instant modifie d’autres éléments")
    require(np.array_equal(both[3:6], following[:3]) and np.array_equal(both[6:], following[6:]),
            "La paire suivante ne reprend pas C avec les mêmes constantes")
    provenance = {
        "schema": 1, "gpu": False, "input_shape": [11, H, W], "input_dtype": "<f2",
        "active_window_xywh": [0, CROP.start, W, 1080], "cases": evidence,
        "triplet_receipt_sha256": TRIPLET_SHA, "source_video": str(source.relative_to(ROOT)),
        "source_video_sha256": meta["source_sha256"], "frames": stamps,
        "reuse": {"times_scalar_planar_index": 6 * H * W, "next_a_equals_previous_b": True,
                  "next_order": "C→B, ordre synthétique pour le test de continuité"},
    }
    save(out / "inputs.json", provenance)
    return provenance


def make_oracles(out, provenance, threads):
    import onnx
    import onnxruntime as ort

    sys.path.insert(0, str(ROOT / "tools/bench/qualite"))
    from fp32 import promote

    require(digest(MODEL) == MODEL_SHA, "Modèle ONNX entier différent")
    model = promote(onnx.load(MODEL))
    flow_nodes = [n for n in model.graph.node if n.op_type == "Add" and "/block4/Split_output_0" in n.input]
    mask_nodes = [n for n in model.graph.node if n.op_type == "Sigmoid"]
    require(len(flow_nodes) == len(mask_nodes) == 1, "Sorties mouvement ambiguës")
    names = {"flow": flow_nodes[0].output[0], "mask": mask_nodes[0].output[0]}
    require(names == {"flow": "/Add_7_output_0", "mask": "/Sigmoid_output_0"},
            "Frontières mouvement différentes de physical_oracle")
    for field in FIELDS:
        model.graph.output.append(onnx.helper.make_tensor_value_info(names[field], onnx.TensorProto.FLOAT,
                                                                    [1, *FIELDS[field]]))
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    session = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
    require(session.get_providers() == ["CPUExecutionProvider"], "Exécuteur ORT différent")
    require(len(session.get_inputs()) == 1 and session.get_inputs()[0].type == "tensor(float)",
            "Contrat d’entrée ORT différent")
    evidence = {}
    for case, fixture in provenance["cases"].items():
        print(f"{case} : référence ONNX entière FP32 sur CPU", file=sys.stderr, flush=True)
        path = out / f"{case}.f16"
        require(digest(path) == fixture["input_sha256"], f"Entrée modifiée : {case}")
        pair = read_binary(path, "<f2", (11, H, W)).astype(np.float32)
        # Le moteur CUDA lit un scalaire. Le graphe entier reçoit le même instant
        # logique distribué sur tout le plan 6.
        pair[6] = pair[6, 0, 0]
        run = session.run(list(names.values()), {session.get_inputs()[0].name: pair[None]})
        expected = {}
        for field, value in zip(FIELDS, run, strict=True):
            require(value.dtype == np.float32 and value.shape == (1, *FIELDS[field]) and np.isfinite(value).all(),
                    f"Sortie d’oracle invalide : {case} {field}")
            if field == "mask":
                require(np.all((value >= 0) & (value <= 1)), f"Masque d’oracle hors intervalle : {case}")
            output = out / f"{case}.oracle.{field}.f32"
            write_array(output, value.astype("<f4", copy=False))
            expected[field] = {"shape": list(FIELDS[field]), "sha256": digest(output)}
        evidence[case] = {"fixture_sha256": fixture["input_sha256"], "outputs": expected}
    save(out / "oracles.json", {
        "schema": 1, "provider": "CPUExecutionProvider", "model": str(MODEL.relative_to(ROOT)),
        "model_sha256": MODEL_SHA, "model_precision": "original weights promoted from FP16 to FP32",
        "onnx": onnx.__version__, "onnxruntime": ort.__version__, "threads": threads,
        "whole_tensors": names, "input_time": "broadcast from [6,0,0]", "output_dtype": "<f4", "cases": evidence,
    })


def statistics(delta):
    residual = np.asarray(delta, dtype=np.float64)
    absolute = np.abs(residual)
    return {"max_abs": float(absolute.max()), "mean_abs": float(absolute.mean()),
            "rmse": float(np.sqrt(np.mean(residual * residual))),
            "p99_abs": float(np.quantile(absolute, .99))}


def compare(fixture, results):
    inputs = json.loads((fixture / "inputs.json").read_text())
    meta = json.loads((fixture / "oracles.json").read_text())
    require(meta["provider"] == "CPUExecutionProvider" and meta["model_sha256"] == MODEL_SHA, "Oracle inattendu")
    refs = {}
    for case in CASES:
        stamp = meta["cases"][case]
        require(digest(fixture / f"{case}.f16") == stamp["fixture_sha256"] == inputs["cases"][case]["input_sha256"],
                f"Entrée ou provenance modifiée : {case}")
        refs[case] = {}
        for field, shape in FIELDS.items():
            path = fixture / f"{case}.oracle.{field}.f32"
            require(digest(path) == stamp["outputs"][field]["sha256"], f"Oracle modifié : {case} {field}")
            refs[case][field] = read_binary(path, "<f4", shape)

    reports, actual = {}, {}
    for call in (*CASES, "times_cold", "next_cold"):
        oracle = refs[call.removesuffix("_cold")]
        row, actual[call] = {}, {}
        for field, shape in FIELDS.items():
            path = results / f"{call}.{field}.f16"
            got = read_binary(path, "<f2", shape)
            good = np.isfinite(got).all()
            delta = got.astype(np.float32) - oracle[field]
            row[field] = {"sha256": digest(path), "finite": bool(good),
                          "all_padded_pixels": statistics(delta) if good else None,
                          "active_pixels": statistics(delta[:, CROP, :]) if good else None}
            actual[call][field] = got.view(np.uint16)
            if field == "flow" and good:
                row[field]["active_endpoint_error_px"] = {
                    label: statistics(np.hypot(*delta[index:index+2, CROP, :]))
                    for label, index in (("a", 0), ("b", 2))
                }
            if field == "mask":
                row[field]["in_unit_interval"] = bool(((got >= 0) & (got <= 1)).all())
        reports[call] = row
    cache = {call: {field: int(np.count_nonzero(actual[call][field] != actual[f"{call}_cold"][field]))
                    for field in FIELDS} for call in ("times", "next")}
    exact = all(count == 0 for row in cache.values() for count in row.values())
    valid = all(row["flow"]["finite"] and row["mask"]["finite"] and row["mask"]["in_unit_interval"]
                for row in reports.values())
    return {"schema": 1, "valid_fields": valid, "cache_exact": exact, "cache_bit_mismatches": cache,
            "oracle_residual": reports}, valid and exact


def compare_capture(fixture, results, capture, backend):
    """Localise les écarts sur la paire Nia commune aux deux exécuteurs."""
    require(digest(capture / "input.f16") == digest(fixture / "both.f16") == BOTH_SHA,
            "La capture et le rejeu n'utilisent pas la même paire")
    meta = json.loads((fixture / "oracles.json").read_text())
    require(meta["provider"] == "CPUExecutionProvider" and meta["model_sha256"] == MODEL_SHA, "Oracle inattendu")
    require(meta["cases"]["both"]["fixture_sha256"] == BOTH_SHA, "Entrée de l'oracle différente")
    result = {"input_sha256": BOTH_SHA, "reference_directory": str(capture),
              "reference_backend": backend, "active_pixels": {}}
    for field, shape in FIELDS.items():
        oracle = fixture / f"both.oracle.{field}.f32"
        require(digest(oracle) == meta["cases"]["both"]["outputs"][field]["sha256"], "Oracle modifié")
        series = {
            "vulkan": read_binary(results / f"both.{field}.f16", "<f2", shape).astype(np.float32),
            "capture": read_binary(capture / f"{field}.f16", "<f2", shape).astype(np.float32),
            "onnx": read_binary(oracle, "<f4", shape),
        }
        require(all(np.isfinite(values).all() for values in series.values()), f"Sorties {field} non finies")
        for candidate, reference in (("vulkan", "onnx"), ("capture", "onnx"), ("vulkan", "capture")):
            delta = (series[candidate] - series[reference])[:, CROP, :]
            row = statistics(delta)
            if field == "flow":
                row["endpoint_error_px"] = {
                    label: statistics(np.hypot(*delta[index:index+2])) for label, index in (("a", 0), ("b", 2))
                }
            result["active_pixels"][f"{field}.{candidate}_vs_{reference}"] = row

    tail_x = results / "both.x4.f32"
    tail_y = results / "both.y4.f32"
    require(tail_x.is_file() == tail_y.is_file(), "Trace de finition incomplète")
    if tail_x.is_file():
        x = read_binary(tail_x, "<f4", (28, H, W))[24:28]
        y = read_binary(tail_y, "<f4", (52, H // 2, W // 2))[:20]
        require(np.isfinite(x).all() and np.isfinite(y).all(), "Trace de finition non finie")
        cx = read_binary(capture / "tail-x.f16", "<f2", x.shape).astype(np.float32)
        cy = read_binary(capture / "tail-y.f16", "<f2", y.shape).astype(np.float32)
        result["before_finish"] = {
            "accumulated_flow_x4": statistics((x - cx)[:, CROP, :]),
            "block4_delta_flow": statistics((y - cy)[:16, 2:-2, :]),
            "block4_mask_logit": statistics((y - cy)[16:20, 2:-2, :]),
        }
        z = y.astype(np.float16).astype(np.float32).reshape(5, 2, 2, H // 2, W // 2)
        z = z.transpose(0, 3, 1, 4, 2).reshape(5, H, W)
        expected = {
            "flow": (x.astype(np.float16).astype(np.float32) + z[:4]).astype(np.float16),
            "mask": (1.0 / (1.0 + np.exp(-z[4:5].astype(np.float64)))).astype(np.float16),
        }
        result["finish_only"] = {}
        for field, shape in FIELDS.items():
            output = read_binary(results / f"both.{field}.f16", "<f2", shape)
            delta = output.astype(np.float32) - expected[field].astype(np.float32)
            result["finish_only"][field] = {
                **statistics(delta[:, CROP, :]),
                "different_fp16_words": int(np.count_nonzero(output.view("<u2") != expected[field].view("<u2"))),
            }
    return result


def compare_warp(fixture, results, motion, capture):
    sys.path.insert(0, str(DIAGNOSTIC))
    import mixed_motion_cpu as cpu
    import stage_oracle as stage

    input_path = fixture / "both.f16"
    require(digest(input_path) == digest(capture / "input.f16") == BOTH_SHA, "Paire Nia différente")
    stage.H, stage.W = H, W
    stage.GY, stage.GX = np.mgrid[:H, :W].astype(np.float32)
    source = read_binary(input_path, "<f2", (11, H, W)).astype(np.float32)
    references = {
        "same_vulkan_motion": (motion, "both."),
        "cuda_tensorrt_motion": (capture, ""),
    }
    active_height = CROP.stop - CROP.start
    result = {"input_sha256": BOTH_SHA, "reference": "independent CPU pixel-grid warp", "scales": {}}
    for scale in (1, 2):
        image_path = results / f"both.warp-x{scale}.f16"
        image = read_binary(image_path, "<f2", (3, scale * active_height, scale * W)).astype(np.float32)
        row = {"gpu_output_sha256": digest(image_path)}
        for label, (directory, prefix) in references.items():
            flow, mask = [
                read_binary(directory / f"{prefix}{field}.f16", "<f2", dims).astype(np.float32)
                for field, dims in FIELDS.items()
            ]
            expected = cpu.physical_warp(source, flow, mask, CROP.start, active_height, W, scale, True)
            row[label] = stage.metric(image, expected)
        result["scales"][str(scale)] = row
    passed = all(cpu.psnr55(row[label]) for row in result["scales"].values() for label in references)
    result["pass_55db"] = passed
    return result, passed


def compare_presentation(results, reference):
    height, width = 2 * (CROP.stop - CROP.start), 2 * W
    expected = read_binary(reference, "<f2", (3, height, width)).astype(np.float32)
    require(np.isfinite(expected).all(), "Référence de présentation non finie")
    rgba_shape = (height, width, 4)
    first_path, second_path = (results / f"{case}.ring.rgba16" for case in ("both", "times"))
    first = read_binary(first_path, "<u2", rgba_shape)
    second = read_binary(second_path, "<u2", rgba_shape)
    expected = np.floor(np.clip(expected, 0.0, 1.0) * 65535 + 0.5).astype(np.int32)
    delta = first[:, :, :3].transpose(2, 0, 1).astype(np.int32) - expected
    stats = statistics(delta)
    psnr = float(20 * np.log10(65535 / stats["rmse"])) if stats["rmse"] else None
    alpha_exact = bool(np.all(first[:, :, 3] == 65535) and np.all(second[:, :, 3] == 65535))
    changed = bool(np.any(first != second))
    ok = alpha_exact and changed and (psnr is None or psnr >= 55)
    return {
        "width": width,
        "height": height,
        "reference_sha256": digest(reference),
        "shader_samples_rgba16": {"both": digest(first_path), "times": digest(second_path)},
        "rgb_delta_codes": stats,
        "rgb_code_mismatches": int(np.count_nonzero(delta)),
        "rgb_psnr_db": psnr,
        "alpha_exact_both": alpha_exact,
        "different_times": changed,
        "pass_55db": ok,
    }, ok


def compare_presentations(results, reference):
    shape = (2 * (CROP.stop - CROP.start), 2 * W, 4)
    cases = {}
    for case in ("both", "times"):
        actual_path = results / f"{case}.ring.rgba16"
        expected_path = reference / f"{case}.ring.rgba16"
        actual = read_binary(actual_path, "<u2", shape)
        expected = read_binary(expected_path, "<u2", shape)
        delta = actual[:, :, :3].astype(np.int32) - expected[:, :, :3].astype(np.int32)
        stats = statistics(delta)
        psnr = float(20 * np.log10(65535 / stats["rmse"])) if stats["rmse"] else None
        alpha_exact = bool(np.all(actual[:, :, 3] == 65535) and np.all(expected[:, :, 3] == 65535))
        cases[case] = {
            "actual_sha256": digest(actual_path),
            "reference_sha256": digest(expected_path),
            "rgb_delta_codes": stats,
            "rgb_code_mismatches": int(np.count_nonzero(delta)),
            "rgb_psnr_db": psnr,
            "alpha_exact": alpha_exact,
            "pass_55db": alpha_exact and (psnr is None or psnr >= 55),
        }
    return {"shape": shape, "cases": cases}, all(row["pass_55db"] for row in cases.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cli = parser.add_subparsers(dest="command", required=True)
    prepare = cli.add_parser("prepare")
    prepare.add_argument("--out", type=Path, default=FIXTURE)
    prepare.add_argument("--threads", type=int, default=2)
    summarize = cli.add_parser("compare")
    summarize.add_argument("results", type=Path)
    summarize.add_argument("--fixture", type=Path, default=FIXTURE)
    summarize.add_argument("--out", type=Path)
    witness = cli.add_parser("compare-capture")
    witness.add_argument("results", type=Path)
    witness.add_argument("capture", type=Path)
    witness.add_argument("--reference-backend", choices=("vulkan-b2", "cuda-tensorrt"), required=True)
    witness.add_argument("--fixture", type=Path, default=FIXTURE)
    witness.add_argument("--out", type=Path)
    warp = cli.add_parser("compare-warp")
    warp.add_argument("results", type=Path)
    warp.add_argument("motion", type=Path)
    warp.add_argument("capture", type=Path)
    warp.add_argument("--fixture", type=Path, default=FIXTURE)
    warp.add_argument("--out", type=Path)
    presentation = cli.add_parser("compare-presentation")
    presentation.add_argument("results", type=Path)
    presentation.add_argument("reference", type=Path)
    presentation.add_argument("--out", type=Path)
    media = cli.add_parser("compare-presentations")
    media.add_argument("results", type=Path)
    media.add_argument("reference", type=Path)
    media.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        make_oracles(args.out, make_inputs(args.out), args.threads)
    else:
        if args.command == "compare-capture":
            report, ok = compare_capture(args.fixture, args.results, args.capture, args.reference_backend), True
        elif args.command == "compare-warp":
            report, ok = compare_warp(args.fixture, args.results, args.motion, args.capture)
        elif args.command == "compare-presentation":
            report, ok = compare_presentation(args.results, args.reference)
        elif args.command == "compare-presentations":
            report, ok = compare_presentations(args.results, args.reference)
        else:
            report, ok = compare(args.fixture, args.results)
        if args.out:
            save(args.out, report)
        else:
            print(json.dumps(report, indent=2, allow_nan=False))
        if not ok:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
