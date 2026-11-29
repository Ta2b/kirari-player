"""Vérifie la sortie mouvement DistilDRBA et ses frontières FP16 sur CPU."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper

from bench import reference_resize
from glue_bench import FULL_H, FULL_W


FLOW = "/Mul_59_output_0"
MASK = "/Sigmoid_output_0"
HEAD = "/block2/lastconv/lastconv.0/ConvTranspose_output_0"
FLOW_RESIZED = "/Resize_24_output_0/cast16"
LOGIT = "/Resize_25_output_0/cast16"


def intermediate_ports(h, w):
    inputs = ("/Concat_output_0", "/block1/Concat_output_0", "/block2/Concat_output_0")
    heads = ("/block0/lastconv/lastconv.0/ConvTranspose_output_0",
             "/block1/lastconv/lastconv.0/ConvTranspose_output_0")
    ports = [(name, [1, channels, h // scale, w // scale])
             for name, channels, scale in zip(inputs, (58, 109, 109), (16, 8, 4), strict=True)]
    return [*ports, *((name, [1, 52, h // scale, w // scale])
                      for name, scale in zip(heads, (32, 16), strict=True))]


def session(path, diagnostics=False):
    model = onnx.load(path)
    inputs = tuple(model.graph.input)
    if tuple(port.name for port in inputs) != ("pair01", "pair12"):
        raise ValueError("Ports d'entrée DistilDRBA inattendus")
    shape = tuple(dim.dim_value for dim in inputs[0].type.tensor_type.shape.dim)
    if len(shape) != 4 or shape[:2] != (1, 7):
        raise ValueError(f"Forme d'entrée DistilDRBA inattendue : {shape}")
    _, _, h, w = shape
    if (h, w) not in ((768, 1280), (FULL_H, FULL_W)):
        raise ValueError(f"Taille hors catalogue : {w}×{h}")
    for port in inputs:
        tensor = port.type.tensor_type
        if tensor.elem_type != TensorProto.FLOAT16 or tuple(d.dim_value for d in tensor.shape.dim) != shape:
            raise ValueError(f"Type ou forme d'entrée inattendu pour {port.name}")
    outputs = tuple(model.graph.output)
    if (tuple(port.name for port in outputs) != (FLOW, MASK)
            or any(port.type.tensor_type.elem_type != TensorProto.FLOAT16 for port in outputs)):
        raise ValueError("Ports mouvement DistilDRBA attendus dans l'ordre flot, masque FP16")
    ports = [(HEAD, [1, 52, h // 8, w // 8]), (FLOW_RESIZED, [1, 4, h, w]), (LOGIT, [1, 1, h, w])]
    if diagnostics:
        ports.extend(intermediate_ports(h, w))
    for name, output_shape in ports:
        model.graph.output.append(helper.make_tensor_value_info(name, TensorProto.FLOAT16, output_shape))
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = 2
    engine = ort.InferenceSession(model.SerializeToString(), settings, providers=["CPUExecutionProvider"])
    return engine, h, w


def captures(folder, h, w):
    ys = (2 * np.arange(h) + 1) * FULL_H // (2 * h)
    xs = (2 * np.arange(w) + 1) * FULL_W // (2 * w)
    for tag in ("960.40", "983.00"):
        stored = np.fromfile(folder / f"paire-{tag}.f16", "<f2").reshape(2, 1, 7, FULL_H, FULL_W)
        pairs = np.ascontiguousarray(stored[..., ys[:, None], xs[None, :]])
        for time in (0.25, 0.6875):
            pairs[:, :, 6] = np.float16(time)
            yield f"{tag} t={time}", pairs


def difference(name, actual, expected):
    if not np.isfinite(actual).all():
        raise ValueError(f"{name} : valeurs non finies")
    delta = actual.astype(np.float32) - expected.astype(np.float32)
    mse = np.mean(np.square(delta), dtype=np.float64)
    maximum = np.max(np.abs(delta))
    psnr = -10 * np.log10(mse) if mse else float("inf")
    rms = np.sqrt(mse)
    print(f"  {name} · RMS {rms:.7f} · max {maximum:.7f} · {psnr:.2f} dB", flush=True)
    return rms, maximum


def valid_output(route, flow, mask, expected_flow, expected_mask):
    from body_bench import snr

    flow_rms, flow_max = difference(f"flot {route}", flow, expected_flow)
    relative = snr(flow, expected_flow)
    print(f"  flot {route} · SNR {relative:.2f} dB", flush=True)
    mask_rms, mask_max = difference(f"masque {route}", mask, expected_mask)
    flow_ok = relative >= 45 or (flow_rms <= 1 / 1024 and flow_max <= 1 / 64)
    return flow_ok and mask_rms <= np.sqrt(1e-5) and mask_max <= 1 / 64


def compare_gpu(args, h, w, cases):
    import torch

    from bench import essai_exclusif
    from body_bench import blocks_for, read_model, upload_block
    from chain_bench import compare_timings, rgb_head_profile
    from front import bind, finish_specs, prepare_steps, read_encoder
    from glue import drba_glue
    from glue_bench import BLOCK, OPTIONS, grid_for
    from ingress_b2 import bind_ingress
    from residual_pairs import bind_residual_pairs_plan

    blocks = blocks_for(h, w)
    weights = [list(read_model(path, layers)) for path, layers in zip(args.blocs, blocks, strict=True)]
    encoder = read_encoder(args.encodeur, h, w)
    with essai_exclusif():
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            shape = [(layers[0].cin, layers[0].h, layers[0].w) for layers in blocks]
            x = [torch.empty(dims, device="cuda", dtype=torch.float16) for dims in shape]
            pairs = torch.empty((2, 7, h, w), device="cuda", dtype=torch.float16)
            flow = torch.empty((4, h, w), device="cuda", dtype=torch.float16)
            mask = torch.empty((h, w), device="cuda", dtype=torch.float16)
            body = [upload_block(layers, weight, inputs)
                    for layers, weight, inputs in zip(blocks, weights, x, strict=True)]
            outputs, operations = body[-1]
            ingress = blocks[-1][0]
            body[-1] = rgb_head_profile(blocks[-1][-1], outputs,
                                        bind_ingress(operations, ingress.h, ingress.w), weights[-1][-1])
            preparation = prepare_steps(pairs, x, encoder)
            glues = []
            for i, (outputs, _) in enumerate(body[:-1]):
                _, gh, gw = x[i + 1].shape
                glues.append(partial(drba_glue[grid_for(gh, gw)], outputs[-1], x[i + 1], gh, gw,
                                     BLOCK, **OPTIONS))
            _, motion = finish_specs(h, w)
            finish = bind(motion, body[-1][0][-1], flow, mask)

            def stages_for(plan):
                stages = list(preparation)
                for i, operations in enumerate(plan):
                    if i:
                        stages.append(glues[i - 1])
                    stages.extend(operations)
                stages.append(finish)
                if len(stages) != 45:
                    raise ValueError(f"Plan mouvement inattendu : {len(stages)} lancements")
                return stages

            def execute(stages):
                for stage in stages:
                    stage()

            baseline = [operations for _, operations in body]
            direct = partial(execute, stages_for(baseline))
            profiles = {"Triton mouvement": direct}
            candidate = None
            if args.residus_paires_b01:
                paired = bind_residual_pairs_plan(blocks, baseline)
                candidate = partial(execute, stages_for(paired))
                profiles["Triton mouvement B0/B1 par paires"] = candidate

            failures = []
            for label, pair_values, flow_ref, mask_ref, intermediates in cases:
                print(f"RTX {w}×{h} · {label}", flush=True)
                pairs.copy_(torch.from_numpy(pair_values))
                direct()
                flow_direct = flow.cpu().numpy()
                mask_direct = mask.cpu().numpy()
                case_ok = valid_output("direct / ORT", flow_direct, mask_direct, flow_ref, mask_ref)
                if args.diagnostic:
                    *ref, head = intermediates
                    for i, (actual, expected) in enumerate(zip(x, ref[:3], strict=True)):
                        value = actual.cpu().numpy()
                        difference(f"X{i} images", value[:9], expected[0, :9])
                        difference(f"X{i} encodages", value[9:57], expected[0, 9:57])
                        difference(f"X{i} dynamique", value[57:], expected[0, 57:])
                    for i, (outputs, expected) in enumerate(zip(body, (*ref[3:], head), strict=True)):
                        value = outputs[0][-1].cpu().numpy()
                        difference(f"Y{i}", value, expected[0, :value.shape[0]])
                    body[-1][0][-1].copy_(torch.from_numpy(head[0, :20]))
                    finish()
                    difference("fin seule, tête ORT → flot", flow.cpu().numpy(), flow_ref)
                    difference("fin seule, tête ORT → masque", mask.cpu().numpy(), mask_ref)
                if candidate is not None:
                    candidate()
                    flow_candidate = flow.cpu().numpy()
                    mask_candidate = mask.cpu().numpy()
                    ort_ok = valid_output("paires / ORT", flow_candidate, mask_candidate, flow_ref, mask_ref)
                    direct_ok = valid_output("paires / direct", flow_candidate, mask_candidate, flow_direct, mask_direct)
                    case_ok = case_ok and ort_ok and direct_ok
                if not case_ok:
                    failures.append(label)
                    continue
                if args.temps:
                    compare_timings(stream, profiles, "paires → flot et masque")
            if failures:
                raise ValueError(f"Sorties GPU hors tolérance ORT : {', '.join(failures)}")


def main(args):
    engine, h, w = session(args.model, args.diagnostic)
    print(f"Ports vérifiés · {w}×{h} · flot 4 plans et masque 1 plan FP16")
    cases = []
    for label, pairs in captures(args.captures, h, w):
        flow, mask, head, resized, logit, *intermediates = engine.run(
            None, {"pair01": pairs[0], "pair12": pairs[1]})
        for array, shape in ((flow, (1, 4, h, w)), (mask, (1, 1, h, w)),
                             (head, (1, 52, h // 8, w // 8)), (resized, (1, 4, h, w)), (logit, (1, 1, h, w))):
            if array.dtype != np.float16 or array.shape != shape or not np.isfinite(array).all():
                raise ValueError(f"Résultat ORT invalide pour {label}")
        values = reference_resize(head[0, :20], h, w, 4)
        if not np.array_equal(values[4].astype(np.float16).view("<u2"), logit[0, 0].view("<u2")):
            raise ValueError(f"Frontière FP16 avant Sigmoid différente pour {label}")
        resize_error = np.abs(values[:4] - resized[0].astype(np.float32)).max()
        if resize_error > 2**-23:
            raise ValueError(f"Frontière FP16 avant mise à l'échelle du flot différente pour {label}")
        actual_flow = (values[:4] * 4).astype(np.float16)
        error = actual_flow.astype(np.float32) - flow[0].astype(np.float32)
        rms = np.sqrt(np.mean(np.square(error), dtype=np.float64))
        maximum = np.abs(error).max()
        print(f"{label} · flot RMS {rms:.7f} px · max {maximum:.7f} px · Resize flot Δ {resize_error:.2g} px",
              flush=True)
        if rms > 1 / 1024 or maximum > 1 / 64:
            raise ValueError("Flot CPU hors tolérance")
        actual_mask = (1.0 / (1.0 + np.exp(-values[4]))).astype(np.float16)
        delta = actual_mask.astype(np.float32) - mask[0, 0].astype(np.float32)
        largest = np.abs(delta).max()
        mask_rms = np.sqrt(np.mean(np.square(delta), dtype=np.float64))
        print(f"  logit FP16 exact · masque RMS {mask_rms:.7f} · max {largest:.7f}", flush=True)
        # ORT CPU peut employer une autre approximation de Sigmoid. Ce seuil
        # absolu vaut un pas FP16 dans la moitié supérieure d'un masque [0,1].
        if largest > 2**-11:
            raise ValueError("Masque CPU hors tolérance")
        if args.encodeur:
            cases.append((label, pairs[:, 0].copy(), flow[0], mask[0, 0],
                          [*intermediates, head] if args.diagnostic else ()))
    if args.encodeur:
        compare_gpu(args, h, w, cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="ONNX mouvement avec H et W fixés par Kirari")
    parser.add_argument("captures", type=Path)
    parser.add_argument("--encodeur", type=Path, help="Active aussi le contrôle GPU avec le sous-modèle encodeur")
    parser.add_argument("--blocs", type=Path, nargs=3, help="Les trois blocs ONNX fixes du plan GPU")
    parser.add_argument("--temps", action="store_true", help="Mesurer le graphe GPU résident après le contrôle")
    parser.add_argument("--diagnostic", action="store_true", help="Comparer les frontières internes et la fin seule")
    parser.add_argument("--residus-paires-b01", action="store_true", help="Comparer les résidus B0/B1 par paires")
    args = parser.parse_args()
    if bool(args.encodeur) != bool(args.blocs) or (
        (args.temps or args.diagnostic or args.residus_paires_b01) and not args.encodeur
    ):
        parser.error("Le contrôle GPU exige --encodeur et --blocs")
    main(args)
