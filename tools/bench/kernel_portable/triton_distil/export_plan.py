"""Exporte les plans AOT DistilDRBA RGB et mouvement pour Kirari."""

import argparse
from math import prod
from pathlib import Path
import re
import tempfile

from body_bench import blocks_for, compile_kernel, read_model
from front import H, W, encoded_specs, encoder_specs, finish_specs, image_specs, read_encoder, time_spec
from glue import drba_glue
from glue_bench import BLOCK, grid_for
from ingress_b2 import ingress_spec
from residual_b2 import residual_spec
from residual_pairs import residual_pairs_spec
from up_pairs import rgb_head_layer, rgb_head_weights, up_pairs_spec


def export(destination, architecture, model_hash, encoder, blocks, specialized_ingress=False,
           paired_upsample=False, *, shared_residuals=False, rgb_head=False, paired_rows=False,
           paired_residuals=False, reuse_encodings=False, motion=False, height=H, width=W):
    if destination.exists():
        raise FileExistsError(destination)
    if not re.fullmatch(r"[0-9a-f]{64}", model_hash):
        raise ValueError("Le SHA-256 doit correspondre au modèle FP16 à dimensions fixes de Kirari")
    if (width, height) not in ((1920, 1088), (1280, 768)):
        raise ValueError("Taille DistilDRBA hors catalogue")
    if motion and paired_rows:
        raise ValueError("Le recalage RGB par paires appartient au plan RGB")
    compact_head = rgb_head or motion
    layers_by_block = blocks_for(height, width)
    enc_weights = read_encoder(encoder, height, width)
    weights = [list(read_model(path, layers)) for path, layers in zip(blocks, layers_by_block, strict=True)]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as workspace:
        staging = Path(workspace) / "distil"
        staging.mkdir()
        format_name = "drba-triton-motion-v1" if motion else "drba-triton-v1"
        records = [f"{format_name}\t{width}\t{height}\t{model_hash}"]
        buffers, kernels, launches = [], {}, []

        def buffer(name, shape=None, contents=None):
            size = contents.nbytes if contents is not None else 2 * prod(shape)
            filename = f"{name}.bin" if contents is not None else "-"
            if contents is not None:
                (staging / filename).write_bytes(contents.tobytes())
            buffers.append(("buffer", name, size, filename))

        def launch(spec, *arguments):
            label, function, grid, parameters = spec
            if len(arguments) != len(function.arg_names) - len(parameters):
                raise ValueError(f"Nombre de pointeurs inattendu pour {label}")
            if label not in kernels:
                module, extension = compile_kernel(function, parameters, architecture)
                filename = f"{label}.{extension}"
                (staging / filename).write_bytes(module.asm[extension])
                threads = module.metadata.num_warps * module.metadata.warp_size
                kernels[label] = ("kernel", label, filename, module.name, grid[0], threads, module.metadata.shared,
                                  grid[1], grid[2])
            launches.append(("launch", label, *arguments, "0", "0"))

        names = tuple(f"X{i}" for i in range(3))
        for name, layers in zip(names, layers_by_block, strict=True):
            ingress = layers[0]
            buffer(name, (ingress.cin, ingress.h, ingress.w))
        eh, ew = height // 4, width // 4
        enc_image_bytes = 2 * 9 * eh * ew
        enc_output_bytes = 2 * 48 * eh * ew
        buffers.extend((
            ("view", "enc_input", "X2", 0, enc_image_bytes),
            ("view", "enc_output", "X2", enc_image_bytes, enc_output_bytes),
        ))
        for name in ("enc_a", "enc_b"):
            buffer(name, (3, eh // 2, ew // 2, 16))
        for spec, x in zip(image_specs(height, width, separate_time=reuse_encodings), names, strict=True):
            launch(spec, "pair01", "pair12", x)
        first, middle, last = encoder_specs(height, width)
        source = "enc_input"
        for i, (spec, output, (w, b)) in enumerate(zip(
            (first, middle, middle, last), ("enc_a", "enc_b", "enc_a", "enc_output"), enc_weights, strict=True,
        )):
            weight, bias = f"enc_w{i}", f"enc_b{i}"
            buffer(weight, contents=w)
            buffer(bias, contents=b)
            launch(spec, source, weight, bias, output)
            source = output
        for spec, x in zip(encoded_specs(height, width), names[:2], strict=True):
            launch(spec, "enc_output", x)
        if reuse_encodings:
            launch(time_spec(height, width), "pair01", *names)

        for index, (layers, inputs, layers_weights) in enumerate(zip(layers_by_block, names, weights, strict=True)):
            prefix = f"b{index}"
            down, a, b, y = f"{prefix}_first", f"{prefix}_a", f"{prefix}_b", f"Y{index}"
            if compact_head and index == 2:
                head = rgb_head_layer(layers[-1])
                w, bias, beta = layers_weights[-1]
                w, bias = rgb_head_weights(head, w, bias)
                layers = [*layers[:-1], head]
                layers_weights = [*layers_weights[:-1], (w, bias, beta)]
            for name, shape in ((down, layers[0].output_shape), (a, layers[1].output_shape),
                                (b, layers[1].output_shape), (y, layers[-1].output_shape)):
                buffer(name, shape)
            if index:
                h, w = layers[0].h, layers[0].w
                glue = (f"drba_glue{index}", drba_glue, grid_for(h, w), dict(H=h, W=w, BLOCK=BLOCK))
                launch(glue, f"Y{index - 1}", inputs)
            source = inputs
            outputs = (down, a, *([b, a] * 4), y)
            for layer_index, (layer, output, (w, bias, beta)) in enumerate(
                    zip(layers, outputs, layers_weights, strict=True)):
                weight_name = f"{prefix}_w{layer_index}"
                bias_name = f"{prefix}_bias{layer_index}"
                buffer(weight_name, contents=w)
                buffer(bias_name, contents=bias)
                beta_name = "0"
                if layer.residual:
                    beta_name = f"{prefix}_beta{layer_index}"
                    buffer(beta_name, contents=beta)
                spec = (layer.label, layer.kernel, layer.grid, layer.constants)
                if specialized_ingress and index == 2 and layer_index == 0:
                    spec = ingress_spec(layer.h, layer.w)
                if (paired_upsample or compact_head) and index == 2 and layer.up:
                    spec = up_pairs_spec(layer)
                if shared_residuals and index == 2 and layer.residual:
                    spec = residual_spec(layer.h, layer.w)
                if paired_residuals and index < 2 and layer.residual:
                    spec = residual_pairs_spec(layer)
                if layer.up:
                    launch(spec, source, weight_name, bias_name, output)
                else:
                    launch(spec, source, weight_name, bias_name, beta_name, output)
                source = output
        rgb_finish, motion_finish = finish_specs(height, width, paired_rows=paired_rows)
        if motion:
            launch(motion_finish, "Y2", "/Mul_59_output_0", "/Sigmoid_output_0")
        else:
            launch(rgb_finish, "Y2", "pair01", "pair12", "out")
        records.extend("\t".join(map(str, row)) for row in (*buffers, *kernels.values(), *launches))
        (staging / "plan.tsv").write_text("\n".join(records) + "\n", encoding="utf-8", newline="\n")
        staging.rename(destination)
        print(f"{architecture} · {len(kernels)} noyaux · {len(launches)} lancements · {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("architecture", choices=("sm89", "gfx1152"))
    parser.add_argument("destination", type=Path)
    parser.add_argument("sha256", help="SHA-256 des octets ONNX fixés à la taille du paquet par Kirari")
    parser.add_argument("encodeur", type=Path)
    parser.add_argument("blocs", type=Path, nargs=3)
    parser.add_argument("--entree-b2", action="store_true", help="Employer l'entrée B2 spécialisée K112/C48")
    parser.add_argument("--transposition-b2", action="store_true",
                        help="Réunir les deux phases horizontales de la transposée B2")
    parser.add_argument("--residus-b2", action="store_true",
                        help="Réutiliser les activations pour les 96 sorties des résidus B2")
    parser.add_argument("--residus-paires-b01", action="store_true",
                        help="Partager le halo horizontal pour les seize résidus B0/B1")
    parser.add_argument("--tete-rgb-b2", action="store_true",
                        help="Limiter la transposée B2 par paires aux 20 plans lus par la sortie RGB")
    parser.add_argument("--recalage-paires", action="store_true", help="Recaler deux lignes RGB par tuile")
    parser.add_argument("--reemploi-encodage", action="store_true",
                        help="Séparer la mise à jour du temps pour garder les images du trio et leurs encodages")
    parser.add_argument("--mouvement", action="store_true",
                        help="Sortir le flot et le masque du modèle mouvement à taille fixe")
    parser.add_argument("--taille", choices=("1920x1088", "1280x768"), default="1920x1088")
    args = parser.parse_args()
    width, height = map(int, args.taille.split("x"))
    export(args.destination, args.architecture, args.sha256, args.encodeur, args.blocs, args.entree_b2,
           args.transposition_b2, shared_residuals=args.residus_b2, rgb_head=args.tete_rgb_b2,
           paired_rows=args.recalage_paires, paired_residuals=args.residus_paires_b01,
           reuse_encodings=args.reemploi_encodage, motion=args.mouvement, height=height, width=width)
