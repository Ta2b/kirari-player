"""Vérifie les trois blocs DistilDRBA, leurs colles et leur sortie RGB sur les captures officielles."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import torch

from bench import capture, essai_exclusif, measure
from body_bench import BLOCKS, block_oracle, check_block, read_model, snr, upload_block
from front import bind, finish_specs, prepare_steps, read_encoder
from glue import drba_glue
from glue_bench import BLOCK, FULL_H, FULL_W, OPTIONS, cut_captures, grid_for
from ingress_b2 import bind_ingress
from residual_b2 import bind_residual_reuse
from residual_pairs import bind_residual_pairs_plan
from up_pairs import RGB_HEAD_CHANNELS, bind_up_pairs, rgb_head_layer, rgb_head_weights, up_pairs_spec
from vertical_b2 import bind_residuals


def inputs_and_outputs():
    tags = []
    for index, layers in enumerate(BLOCKS):
        ingress = layers[0]
        x_name = "/Concat_output_0" if index == 0 else f"/block{index}/Concat_output_0"
        y_name = f"/block{index}/lastconv/lastconv.0/ConvTranspose_output_0"
        tags.extend(((x_name, (ingress.cin, ingress.h, ingress.w)), (y_name, layers[-1].output_shape)))
    return [*tags, ("out", (3, FULL_H, FULL_W))]


def prepare_cases(args):
    oracles = [block_oracle(model, layers) for model, layers in zip(args.blocs, BLOCKS, strict=True)]
    cases = []
    for label, pairs, values in cut_captures(args.model, args.pairs, inputs_and_outputs()):
        references = []
        seeds = []
        for index, oracle in enumerate(oracles):
            x, y = values[2 * index:2 * index + 2]
            expected = oracle(x[None, ...])
            expected[-1] = y
            references.append(expected)
            seed = x.copy()
            if index != 0:
                seed[57:95] = np.nan
                seed[96:109] = np.nan
            seeds.append(seed)
        cases.append((label, pairs[:, 0].copy(), seeds, values, references))
    return cases


def compare_timings(stream, operations, scope):
    graphs = {name: capture(stream, call) for name, call in operations.items()}
    order = tuple(graphs)
    samples = {name: [] for name in graphs}
    for name in (order + order[::-1]) * 2:
        samples[name].extend(measure(stream, graphs[name]))
    for name, times in samples.items():
        median, p95 = np.percentile(times, (50, 95))
        print(f"  {name} · {scope} · {median:.2f} µs · p95 {p95:.2f} µs", flush=True)


def execute_residuals(operations, initial):
    first, *remaining = operations[2:10]
    first.func(initial, *first.args[1:], **first.keywords)
    for operation in remaining:
        operation()


def rgb_head_profile(layer, outputs, operations, weights):
    head = rgb_head_layer(layer)
    weight, bias, _ = weights
    packed = rgb_head_weights(head, weight, bias)
    operands = [torch.as_tensor(value, device="cuda") for value in packed]
    compact_head = torch.empty(head.output_shape, device="cuda", dtype=torch.float16)
    projection = bind(up_pairs_spec(head), operations[-1].args[0], *operands, compact_head)
    return [*outputs[:-1], compact_head], [*operations[:-1], projection]


def qualify(args):
    cases = prepare_cases(args)
    weights = [list(read_model(model, layers)) for model, layers in zip(args.blocs, BLOCKS, strict=True)]
    encoder = read_encoder(args.encodeur) if args.encodeur else None
    with essai_exclusif():
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            x = [torch.empty(shape, device="cuda", dtype=torch.float16)
                 for _, shape in inputs_and_outputs()[:-1:2]]
            pairs = torch.empty((2, 7, FULL_H, FULL_W), device="cuda", dtype=torch.float16)
            rgb = torch.empty((3, FULL_H, FULL_W), device="cuda", dtype=torch.float16)
            body = [upload_block(layers, weight, inputs)
                    for layers, weight, inputs in zip(BLOCKS, weights, x, strict=True)]
            compact_rgb = args.recalage_paires or args.residus_paires_b01
            compact_b2 = args.residus_b2 or args.tete_rgb_b2 or compact_rgb
            if args.transposition_b2 or compact_b2:
                outputs, operations = body[-1]
                layer = BLOCKS[-1][0]
                operations = bind_ingress(operations, layer.h, layer.w)
                if compact_rgb:
                    outputs, operations = rgb_head_profile(BLOCKS[-1][-1], outputs, operations, weights[-1][-1])
                elif compact_b2:
                    operations[-1] = bind_up_pairs(BLOCKS[-1][-1], operations[-1])
                body[-1] = outputs, operations
            baseline_name = "Triton B2 compact" if compact_b2 else "Triton direct"
            baseline = [operations for _, operations in body]
            profiles = {baseline_name: baseline}
            candidate = None
            candidate_outputs = body[-1][0]
            if args.vertical_b2:
                outputs, operations = body[-1]
                tail = BLOCKS[-1][2]
                candidate = bind_residuals(outputs, operations, weights[-1], tail.h, tail.w)
                candidate_name = "Winograd B2"
            elif args.entree_b2:
                tail = BLOCKS[-1][0]
                candidate = bind_ingress(body[-1][1], tail.h, tail.w)
                candidate_name = "Entrée B2 K112/C48"
            elif args.transposition_b2:
                operations = body[-1][1]
                candidate = [*operations[:-1], bind_up_pairs(BLOCKS[-1][-1], operations[-1])]
                candidate_name = "Transposée B2 par paires"
            elif args.residus_b2:
                tail = BLOCKS[-1][2]
                candidate = bind_residual_reuse(baseline[-1], tail.h, tail.w)
                candidate_name = "B2 à activations partagées"
            elif args.tete_rgb_b2:
                candidate_outputs, candidate = rgb_head_profile(
                    BLOCKS[-1][-1], candidate_outputs, baseline[-1], weights[-1][-1])
                candidate_name = "Tête RGB B2 à 20 plans"
            elif args.recalage_paires:
                candidate = baseline[-1]
                candidate_name = "Recalage RGB par paires de lignes"
            candidate_plan = None
            if candidate is not None:
                candidate_plan = [*baseline[:2], candidate]
            if args.residus_paires_b01:
                candidate_name = "Résidus B0/B1 par paires"
                candidate_plan = bind_residual_pairs_plan(BLOCKS, baseline)
            if candidate_plan is not None:
                profiles[f"Triton {candidate_name}"] = candidate_plan
            glue = []
            for index in (1, 2):
                _, h, w = x[index].shape
                glue.append(partial(drba_glue[grid_for(h, w)], body[index - 1][0][-1], x[index], h, w, BLOCK,
                                    **OPTIONS))
            finish = bind(next(finish_specs()), body[-1][0][-1], pairs[0], pairs[1], rgb)
            candidate_finish = bind(next(finish_specs(paired_rows=args.recalage_paires)),
                                    candidate_outputs[-1], pairs[0], pairs[1], rgb)
            preparation = prepare_steps(pairs, x, encoder) if encoder else []

            def execute(plan, finish_step):
                for operation in preparation:
                    operation()
                for index, operations in enumerate(plan):
                    if index:
                        glue[index - 1]()
                    for op in operations:
                        op()
                finish_step()

            for label, pair_ref, seeds, values, stage_ref in cases:
                baseline_states = [] if args.residus_b2 else None
                print(label, flush=True)
                pairs.copy_(torch.as_tensor(pair_ref))
                if encoder:
                    for x_dev in x:
                        x_dev.fill_(float("nan"))
                    for operation in preparation:
                        operation()
                    for index, x_dev in enumerate(x):
                        seed = values[2 * index]
                        value = x_dev.cpu().numpy()
                        images = snr(value[:9], seed[:9])
                        encodings = snr(value[9:57], seed[9:57])
                        max_delta = np.max(np.abs(value[9:57].astype(np.float32) -
                                                  seed[9:57].astype(np.float32)))
                        time = 57 if index == 0 else 95
                        print(f"  préparation X{index} · images {images:.2f} dB · encodages {encodings:.2f} dB "
                              f"· écart max {max_delta:.6f}",
                              flush=True)
                        # Le même contrôle absolu que le banc encodeur face au CPU. Le SNR baisse
                        # quand l'encodage est peu énergétique, même si ses erreurs absolues sont faibles.
                        if images < 75 or max_delta > 0.003 or not np.array_equal(value[time], seed[time]):
                            raise ValueError(f"Préparation X{index} hors tolérance")
                        if not np.isfinite(value[:57]).all():
                            raise ValueError("Plan fixe absent ou non fini")
                else:
                    for x_dev, seed in zip(x, seeds, strict=True):
                        x_dev.copy_(torch.as_tensor(seed))
                for index, (outputs, operations) in enumerate(body):
                    if index:
                        glue[index - 1]()
                        actual = x[index].cpu().numpy()
                        quality = snr(actual[57:], values[2 * index][57:])
                        print(f"  X{index} issu de la colle · {quality:.2f} dB", flush=True)
                        if not np.isfinite(actual).all() or quality < 45:
                            raise ValueError("Colle du corps hors tolérance")
                    ref = stage_ref[index]
                    if index == 2 and compact_rgb:
                        ref = [*ref[:-1], ref[-1][:RGB_HEAD_CHANNELS]]
                    check_block(BLOCKS[index], operations, outputs, ref, flow_scale=16 >> index,
                                residual_states=baseline_states if index == 2 else None)
                finish()
                actual_codes = rgb.cpu().numpy()
                actual = actual_codes.astype(np.float32)
                expected = values[-1].astype(np.float32)
                error = np.mean(np.square(actual - expected), dtype=np.float64)
                psnr = -10 * np.log10(error) if error else float("inf")
                print(f"  RGB / ORT · {psnr:.2f} dB pour un pic de 1", flush=True)
                if not np.isfinite(actual).all() or psnr < 50:
                    raise ValueError("Sortie RGB du corps hors tolérance")
                if candidate_plan is not None:
                    print(f"  Candidat {candidate_name}", flush=True)
                    ingress_reference = body[-1][0][0].cpu().numpy() if args.entree_b2 else None
                    candidate_states = [] if args.residus_b2 else None
                    candidate_ref = stage_ref[-1]
                    if args.tete_rgb_b2:
                        head_ref = body[-1][0][-1][:RGB_HEAD_CHANNELS].cpu().numpy()
                        candidate_ref = [*candidate_ref[:-1], candidate_ref[-1][:RGB_HEAD_CHANNELS]]
                    if args.residus_paires_b01:
                        execute(candidate_plan, candidate_finish)
                    elif not args.recalage_paires:
                        check_block(BLOCKS[-1], candidate, candidate_outputs, candidate_ref, flow_scale=4,
                                    residual_states=candidate_states)
                    if baseline_states is not None:
                        for index, (ref, result) in enumerate(zip(baseline_states, candidate_states, strict=True)):
                            changed = np.count_nonzero(ref.view("<u2") != result.view("<u2"))
                            print(f"  Résidu {index} / témoin compact · {changed}/{ref.size} codes différents",
                                  flush=True)
                            if changed:
                                raise ValueError(f"Le résidu B2 {index} change des codes FP16")
                    if ingress_reference is not None:
                        changed = np.count_nonzero(
                            ingress_reference.view("<u2") != body[-1][0][0].cpu().numpy().view("<u2"))
                        print(f"  Entrée B2 / direct · {changed}/{ingress_reference.size} codes différents",
                              flush=True)
                        if changed:
                            raise ValueError("L'entrée B2 spécialisée change des codes FP16")
                    if args.tete_rgb_b2:
                        head_codes = candidate_outputs[-1].cpu().numpy().view("<u2")
                        changed = np.count_nonzero(head_codes != head_ref.view("<u2"))
                        print(f"  Tête RGB B2 / témoin compact · {changed}/{head_ref.size} codes différents",
                              flush=True)
                        if changed:
                            raise ValueError("La tête RGB B2 change des codes FP16")
                    if not args.residus_paires_b01:
                        candidate_finish()
                    fused_codes = rgb.cpu().numpy()
                    changed_codes = np.count_nonzero(fused_codes.view("<u2") != actual_codes.view("<u2"))
                    if compact_b2 and changed_codes and not args.residus_paires_b01:
                        raise ValueError("La variante B2 change des codes RGB")
                    fused = fused_codes.astype(np.float32)
                    error = np.mean(np.square(fused - expected), dtype=np.float64)
                    candidate_psnr = -10 * np.log10(error) if error else float("inf")
                    direct_error = np.mean(np.square(fused - actual), dtype=np.float64)
                    direct_psnr = -10 * np.log10(direct_error) if direct_error else float("inf")
                    print(f"  RGB {candidate_name} / ORT · {candidate_psnr:.2f} dB · "
                          f"face au direct {direct_psnr:.2f} dB · "
                          f"{fused_codes.size - changed_codes}/{fused_codes.size} codes identiques", flush=True)
                    if (not np.isfinite(fused).all() or candidate_psnr < 50
                            or (args.residus_paires_b01 and direct_psnr < 50)):
                        raise ValueError("Sortie RGB candidate hors tolérance")
                if args.temps:
                    scope = "paires → RGB" if encoder else "corps, colles et RGB"
                    compare_timings(stream, {
                        name: partial(execute, plan, finish if plan is baseline else candidate_finish)
                        for name, plan in profiles.items()
                    }, scope)
                    if args.entree_b2:
                        # X2 reste fixe après le rejeu complet. Les deux noyaux écrivent le même tampon.
                        compare_timings(stream, {name: plan[-1][0] for name, plan in profiles.items()},
                                        "entrée B2 isolée")
                    elif args.transposition_b2 or args.tete_rgb_b2:
                        compare_timings(stream, {name: plan[-1][-1] for name, plan in profiles.items()},
                                        "transposée B2 isolée")
                    elif args.residus_b2:
                        for operation in baseline[-1][:2]:
                            operation()
                        initial = body[-1][0][1].clone()
                        compare_timings(stream, {name: partial(execute_residuals, plan[-1], initial)
                                                 for name, plan in profiles.items()}, "huit résidus B2 isolés")
                    elif args.recalage_paires:
                        compare_timings(stream, {baseline_name: finish, f"Triton {candidate_name}": candidate_finish},
                                        "recalage RGB isolé")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("blocs", type=Path, nargs=3)
    parser.add_argument("--encodeur", type=Path, help="Démarrer des paires brutes avec l'encodeur ONNX dérivé")
    experiment = parser.add_mutually_exclusive_group()
    experiment.add_argument("--vertical-b2", action="store_true", help="Comparer le Winograd vertical des résidus B2")
    experiment.add_argument("--entree-b2", action="store_true", help="Comparer l'entrée spécialisée K112/C48")
    experiment.add_argument("--transposition-b2", action="store_true",
                            help="Comparer la transposée B2 par paires avec la même entrée compacte")
    experiment.add_argument("--residus-b2", action="store_true",
                            help="Comparer le partage des activations des résidus avec le même B2 compact")
    experiment.add_argument("--tete-rgb-b2", action="store_true",
                            help="Comparer la projection limitée aux 20 plans utilisés pour le RGB")
    experiment.add_argument("--recalage-paires", action="store_true",
                            help="Comparer le seul recalage avec l'entrée B2 compacte et la tête RGB à 20 plans")
    experiment.add_argument("--residus-paires-b01", action="store_true",
                            help="Comparer les résidus B0/B1 avec la même tête RGB à 20 plans")
    parser.add_argument("--temps", action="store_true")
    args = parser.parse_args()
    if (args.vertical_b2 or args.entree_b2 or args.transposition_b2 or args.residus_b2 or args.tete_rgb_b2
            or args.recalage_paires or args.residus_paires_b01) and not args.encodeur:
        parser.error("La comparaison complète exige --encodeur")
    qualify(args)
