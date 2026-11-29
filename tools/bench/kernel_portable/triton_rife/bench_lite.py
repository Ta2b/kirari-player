"""Compile hors ligne le graphe mouvement RIFE 4.22 lite pour le lecteur."""
import argparse
from pathlib import Path
import tempfile

import numpy as np
import triton

from bench_chain import (D1_BAND_BYTES, D1_BAND_COUNT, D1_BAND_ROWS, D1_ORIGIN_BYTES, H, INPUT, LITE_FLOW,
                         LITE_HEADER, MASK, W, compile_kernel, d1_band_launches, d1_band_origins, load_plan,
                         model_identity, sha)
from bench_encoder import encoder_weights
from bench_ifblock import kernel_configs, weights as block_weights
from bench_tail import weights as tail_weights
from d1_packed import convolute_d1_stripe, prepare_d1_stripe
from d1_split import prepare_d1_flow
from d2 import d2_entry, d2_entry_partitioned
from encoder import encode_layer
from residual import residual_c32
from tail import conv_second, transpose_motion


SOURCE_DIGEST = "8b30b93ef8ab0b3cd1bb8905ad8b911eb887ff4b2900558eb1914d99568e2ca5"
GEOMETRY = ((8, 192), (4, 128), (2, 64))


def assemble(destination, arch, original, motion, *, d2_partition=False):
    if destination.exists():
        raise FileExistsError(destination)
    if sha(original) != SOURCE_DIGEST:
        raise ValueError("Un modèle RIFE 4.22 lite de Kirari reconnu est requis")
    model_identity(original, motion, LITE_FLOW)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix="rife-lite-") as root:
        out = Path(root) / "paquet"
        out.mkdir()
        records = [(LITE_HEADER, W, H, sha(motion))]
        launches = []

        def coefficients(prefix, values):
            for key, value in values.items():
                name = f"{prefix}_{key}"
                file = name + ".bin"
                array = np.ascontiguousarray(value)
                array.tofile(out / file)
                records.append(("buffer", name, array.nbytes, file))
                if key.startswith(("residual_", "body_")):
                    stride = array[0].nbytes
                    records.extend(("view", f"{name}_{i}", name, i * stride, stride) for i in range(8))

        def kernel(name, function, constants, grid):
            meta = compile_kernel(out, arch, name, function, constants, grid)
            x, y, z = grid
            records.append(("kernel", name, meta["fichier"], meta["entree"], x, meta["threads"], meta["partage"], y, z))

        def launch(name, *args):
            launches.append(("launch", name, *args, "0", "0"))

        def residual_passes(label, base):
            for i in range(8):
                src, dst = ("a", "b") if i % 2 == 0 else ("b", "a")
                launch(label, src, *(f"{base}_{field}_{i}" for field in ("w", "b", "s")), dst)

        sizes = {"feature_a": 4 * H * W, "feature_b": 4 * H * W, "enc0": 4 * H * W, "enc1": 4 * H * W,
                 "entry": 8 * H * W, "first": 4 * H * W, "a": 2 * H * W, "b": 2 * H * W, "previous": 4 * H * W}
        sizes.update({f"y{i}": (H // (2 * scale)) * (W // (2 * scale)) * 56
                      for i, (scale, _) in enumerate(GEOMETRY)})
        records.extend(("buffer", name, 2 * size, "-") for name, size in sizes.items())
        records.append(("buffer", "b4_entree", D1_BAND_BYTES, "-"))
        d1_band_origins().tofile(out / "d1_rows.bin")
        records.append(("buffer", "d1_rows", D1_BAND_COUNT * D1_ORIGIN_BYTES, "d1_rows.bin"))
        records.extend(("view", f"d1_row_{i}", "d1_rows", i * D1_ORIGIN_BYTES, D1_ORIGIN_BYTES)
                       for i in range(D1_BAND_COUNT))

        coefficients("enc", encoder_weights(original))
        for name, stage, offset in (("enc_rgb", 0, 0), ("enc_rgb_b", 0, 3), ("enc_mid", 1, 0), ("enc_head", 2, 0)):
            const = dict(H=H // 2, W=W // 2, STAGE=stage, BM=64, RGB_OFFSET=offset)
            kernel(name, encode_layer, const, (triton.cdiv(H * W // 4, 64), 1, 1))
        for first, dst in (("enc_rgb", "feature_a"), ("enc_rgb_b", "feature_b")):
            launch(first, INPUT, "enc_w0", "enc_b0", "enc0")
            launch("enc_mid", "enc0", "enc_w1", "enc_b1", "enc1")
            launch("enc_mid", "enc1", "enc_w2", "enc_b2", "enc0")
            launch("enc_head", "enc0", "enc_w3", "enc_b3", dst)

        features = (INPUT, "feature_a", "feature_b")
        for i, (scale, channels) in enumerate(GEOMETRY):
            block = f"b{i}"
            coefficients(block, block_weights(original, i, channels))
            configs = kernel_configs(i, scale, channels, H, W, onnx_grid=True,
                                     second_scale=4, residual_n=64 if channels == 64 else None)
            if scale == 2:
                tile = 32 if arch == "sm89" or d2_partition else 16
                glue = d2_entry_partitioned if d2_partition else d2_entry
                configs["entry"] = (glue, dict(H=H, W=W, TILE=tile, LITE=True),
                                    (triton.cdiv(H * W, 4 * tile), 3 if d2_partition else 1, 1))
            for tag, config in configs.items():
                kernel(f"{block}_{tag}", *config)
            heads = () if i == 0 else tuple(f"y{j}" if j < i else "0" for j in range(3))
            launch(block + "_entry", *features, *heads, "entry")
            for tag, src, dst in (("first", "entry", "first"), ("second", "first", "a")):
                label = f"{block}_{tag}"
                launch(label, src, label + "_w", label + "_b", label + "_s", dst)
            label = block + "_residual"
            residual_passes(label, label)
            label = block + "_head"
            launch(label, "a", label + "_w", label + "_b", label + "_b", f"y{i}")

        # Les étiquettes du bloc terminal restent communes aux deux plans lecteur.
        coefficients("b4", tail_weights(original, block=len(GEOMETRY)))
        kernel("b4_flow", prepare_d1_flow, dict(H=H, W=W, TILE=128, LITE=True), (triton.cdiv(H * W, 128), 1, 1))
        launch("b4_flow", "y0", "y1", "y2", "0", "previous")
        bands = dict(H=H, W=W, TILE=32, ROWS=D1_BAND_ROWS)
        kernel("b4_warp_band", prepare_d1_stripe, bands, (triton.cdiv((D1_BAND_ROWS + 1) * W, 32), 1, 1))
        kernel("b4_first_band", convolute_d1_stripe, bands, (triton.cdiv(D1_BAND_ROWS * W // 4, 32), 1, 1))
        for label, args in d1_band_launches("y2"):
            launch(label, *args)
        h, w = H // 4, W // 4
        for tag, function in (("second", conv_second), ("residual", residual_c32), ("head", transpose_motion)):
            kernel(f"b4_{tag}", function, dict(H=h, W=w, TILE=64), (triton.cdiv(h * w, 64), 4 if tag == "head" else 1, 1))
        launch("b4_second", "first", "b4_conv_w", "b4_conv_b", "a")
        residual_passes("b4_residual", "b4_body")
        launch("b4_head", "a", "b4_tail_w", "b4_tail_b", "previous", LITE_FLOW, MASK)
        (out / "plan.tsv").write_text("".join("\t".join(map(str, row)) + "\n" for row in records + launches))
        checksums = out / "SHA256SUMS"
        checksums.write_text("".join(f"{sha(file)}  {file.name}\n" for file in sorted(out.iterdir())))
        load_plan(out)
        print(f"{arch} · {len(launches)} lancements · manifeste {sha(checksums)} · {destination}", flush=True)
        out.rename(destination)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("destination", type=Path)
    cli.add_argument("--arch", choices=("sm89", "gfx1152"), required=True)
    cli.add_argument("--onnx", type=Path, required=True)
    cli.add_argument("--mouvement", type=Path, required=True)
    cli.add_argument("--d2-partition", action="store_true",
                     help="Séparer les deux warps et les attributs D2 en trois groupes GPU")
    args = cli.parse_args()
    assemble(args.destination, args.arch, args.onnx, args.mouvement, d2_partition=args.d2_partition)
