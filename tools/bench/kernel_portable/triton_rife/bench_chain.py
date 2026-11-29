"""Assemble RIFE 4.25 et vérifie les graphes mouvement RIFE précompilés."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np

from bench import essai_exclusif, samples
from bench_d1 import quality
from bench_tail import Package


HEADER = "rife-triton-motion-v1"
LITE_HEADER = "rife-lite-triton-motion-v1"
PACKED_HEADER = "rife-bench-d1-packed-v1"
H, W = 1088, 1920
INPUT = "input"
FLOW = "/Add_7_output_0"
LITE_FLOW = "/Add_5_output_0"
MASK = "/Sigmoid_output_0"
SCALES = (8, 8, 4, 2)
CHANNELS = (192, 128, 96, 64)
D1_BAND_ROWS = 136
D1_BAND_COUNT = H // D1_BAND_ROWS
D1_BAND_BYTES = (D1_BAND_ROWS + 1) * W * 28 * 2
D1_ORIGIN_BYTES = 16


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def model_identity(original, motion, flow=FLOW):
    import onnx

    source = onnx.load(original, load_external_data=False)
    derivative = onnx.load(motion, load_external_data=False)
    original_graph, motion_graph = source.graph, derivative.graph
    proto = onnx.TensorProto
    if (list(source.opset_import) != list(derivative.opset_import)
            or list(source.functions) != list(derivative.functions)
            or list(original_graph.input) != list(motion_graph.input)
            or list(original_graph.node) != list(motion_graph.node)
            or list(original_graph.initializer) != list(motion_graph.initializer)
            or original_graph.sparse_initializer or motion_graph.sparse_initializer
            or any(t.data_location == proto.EXTERNAL for t in motion_graph.initializer)):
        raise ValueError("La variante mouvement doit conserver les poids et les nœuds du modèle")
    (entry,) = motion_graph.input
    tensor_type = entry.type.tensor_type
    if (entry.name != INPUT or tensor_type.elem_type != proto.FLOAT16 or len(tensor_type.shape.dim) != 4
            or [d.dim_value for d in tensor_type.shape.dim[:2]] != [1, 11]
            or tuple((p.name, p.type.tensor_type.elem_type) for p in motion_graph.output)
            != ((flow, proto.FLOAT16), (MASK, proto.FLOAT16))):
        raise ValueError("Interface ONNX mouvement incompatible")
    return {sha(original), sha(motion)}


def compile_kernel(path, arch, name, function, constants, grid):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from finish import FINISH_OPTIONS

    amd = arch == "gfx1152"
    target = GPUTarget("hip", "gfx1152", 32) if amd else GPUTarget("cuda", 89, 32)
    signature = {arg: "constexpr" if arg in constants else "*fp32" if arg in ("Bias", "Slope") else "*fp16"
                 for arg in function.arg_names}
    ptrs = len(signature) - len(constants)
    source = ASTSource(function, signature, constexprs=constants,
                       attrs={(i,): [["tt.divisibility", 16]] for i in range(ptrs)})
    module = triton.compile(source, target=target, options=dict(num_warps=4, **FINISH_OPTIONS))
    meta = module.metadata
    if meta.global_scratch_size or meta.profile_scratch_size:
        raise ValueError(f"{name} utilise un scratch implicite")
    extension = "hsaco" if amd else "cubin"
    binary = f"{name}.{extension}"
    (path / binary).write_bytes(module.asm[extension])
    return {"fichier": binary, "entree": module.name, "grille": grid,
            "threads": meta.num_warps * meta.warp_size, "partage": meta.shared, "pointeurs_utiles": ptrs}


def assemble(pieces, destination, arch, original, motion, onnx_grid, d2_quad=False, d2_tile=16,
             d2_partition=False):
    from d2 import d2_entry, d2_entry_partitioned
    from d1_split import d1_from_flow
    from encoder import encode_layer
    from ifblock import coarse_entry
    from bench_ifblock import weights as block_weights
    from bench_encoder import encoder_weights
    from bench_tail import weights as tail_weights

    if d2_quad and not onnx_grid:
        raise ValueError("La colle D2 par carrés attend la grille ONNX")
    if not d2_quad and (d2_tile != 16 or d2_partition):
        raise ValueError("Les options de pavage D2 attendent --d2-quad")
    if d2_tile > 32 and not d2_partition:
        raise ValueError("Les tuiles D2 de plus de 32 carrés attendent --d2-partition")
    d2_kernel = d2_entry_partitioned if d2_partition else d2_entry
    model_hashes = model_identity(original, motion)
    suffix = "sm89-1088" if arch == "sm89" else arch
    enc = pieces / f"encodeur-{suffix}"
    blocks = [pieces / f"premier-bloc-{suffix}",
              *(pieces / f"bloc-{i}-colle-{arch}" for i in range(1, 4))]
    tail = pieces / f"dernier-bloc-split-{suffix}"
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=destination.parent, prefix="rife-assemblage-") as root:
        out = Path(root) / "paquet"
        out.mkdir()
        rows = [(HEADER, W, H, sha(motion))]
        launches = []
        argc = {}

        def buffer(name, size, blob="-"):
            rows.append(("buffer", name, size, blob))

        def kernel(name, spec, file):
            x, y, z = spec["grille"]
            rows.append(("kernel", name, file, spec["entree"], x, spec["threads"], spec["partage"], y, z))
            argc[name] = spec["pointeurs_utiles"]

        def launch(name, *args):
            if len(args) != argc[name]:
                raise ValueError(f"{name} : nombre de pointeurs inattendu")
            launches.append(("launch", name, *args, "0", "0"))

        def part(path, prefix, expected, labels, specialize=None):
            manifest = json.loads((path / "plan.json").read_text())
            if (manifest["abi"] != 1 or manifest["arch"] != arch or manifest["forme"] != [H, W]
                    or manifest["modele_sha256"] not in model_hashes
                    or manifest["poids"].keys() != expected.keys()
                    or manifest["noyaux"].keys() != labels.keys()):
                raise ValueError(f"Paquet partiel incompatible : {path}")
            for name, spec in manifest["poids"].items():
                array = np.ascontiguousarray(expected[name])
                data = (path / spec["fichier"]).read_bytes()
                if (tuple(spec["forme"]) != array.shape or np.dtype(spec["type"]) != array.dtype
                        or data != array.tobytes()):
                    raise ValueError(f"{path} : poids {name} différent du modèle officiel")
                file = f"{prefix}_{name}.bin"
                (out / file).write_bytes(data)
                base = f"{prefix}_{name}"
                buffer(base, len(data), file)
                if name.startswith(("residual_", "body_")):
                    if len(array) != 8:
                        raise ValueError(f"{path} : huit couches résiduelles attendues")
                    stride = array[0].nbytes
                    for i in range(8):
                        rows.append(("view", f"{base}_{i}", base, i * stride, stride))
            extension = "hsaco" if arch == "gfx1152" else "cubin"
            for key, spec in manifest["noyaux"].items():
                label = f"{prefix}_{labels[key]}"
                file = f"{label}.{extension}"
                expected_suffix = f".{extension}"
                if Path(spec["fichier"]).suffix != expected_suffix:
                    raise ValueError(f"{path} : format du noyau {key} incompatible")
                if specialize is not None and key in specialize:
                    function, constants = specialize[key]
                    grid = spec["grille"]
                    if function is d2_kernel:
                        pixels_per_group = 4 * constants["TILE"]
                        grid = ((H * W + pixels_per_group - 1) // pixels_per_group, 3 if d2_partition else 1, 1)
                    spec = compile_kernel(out, arch, label, function, constants, grid)
                else:
                    shutil.copyfile(path / spec["fichier"], out / file)
                kernel(label, spec, file)
            return manifest

        sizes = {"feature_a": 4 * H * W, "feature_b": 4 * H * W,
                 "enc0": 4 * H * W, "enc1": 4 * H * W,
                 "entry": 8 * H * W, "first": 4 * H * W,
                 "a": 2 * H * W, "b": 2 * H * W, "previous": 4 * H * W}
        sizes.update({f"y{i}": (H // (2 * scale)) * (W // (2 * scale)) * 56
                      for i, scale in enumerate(SCALES)})
        for name, elements in sizes.items():
            buffer(name, 2 * elements)

        encoder = part(enc, "enc", encoder_weights(original), {"rgb": "rgb", "middle": "mid", "head": "head"})
        rgb_consts = dict(H=H // 2, W=W // 2, STAGE=0, BM=encoder["tuile"], RGB_OFFSET=3)
        second_rgb = compile_kernel(out, arch, "enc_rgb_b", encode_layer, rgb_consts,
                                    encoder["noyaux"]["rgb"]["grille"])
        kernel("enc_rgb_b", second_rgb, second_rgb["fichier"])
        for first, dst in (("enc_rgb", "feature_a"), ("enc_rgb_b", "feature_b")):
            launch(first, INPUT, "enc_w0", "enc_b0", "enc0")
            launch("enc_mid", "enc0", "enc_w1", "enc_b1", "enc1")
            launch("enc_mid", "enc1", "enc_w2", "enc_b2", "enc0")
            launch("enc_head", "enc0", "enc_w3", "enc_b3", dst)

        features = (INPUT, "feature_a", "feature_b")
        for index, path in enumerate(blocks):
            label = f"b{index}"
            tags = {key: key for key in ("entry", "first", "second", "residual", "head")}
            specialize = None
            if onnx_grid and index:
                if index == 3 and d2_quad:
                    specialize = {"entry": (d2_kernel, dict(H=H, W=W, TILE=d2_tile, LITE=False))}
                else:
                    specialize = {"entry": (coarse_entry, dict(H=H, W=W, BLOCK=index, REDUCE=SCALES[index],
                                                              TILE=16, ONNX_GRID=True, SECOND_SCALE=8))}
            manifest = part(path, label, block_weights(original, index), tags, specialize)
            if (manifest["bloc"], manifest["reduction"], manifest["canaux"]) != (
                    index, SCALES[index], CHANNELS[index]):
                raise ValueError(f"{path} : géométrie du bloc incompatible")
            heads = () if index == 0 else tuple(f"y{i}" if i < index else "0" for i in range(3))
            launch(label + "_entry", *features, *heads, "entry")
            for name, source, dest in (("first", "entry", "first"), ("second", "first", "a")):
                stem = f"{label}_{name}"
                launch(stem, source, f"{stem}_w", f"{stem}_b", f"{stem}_s", dest)
            stem = label + "_residual"
            for i in range(8):
                source, dest = ("a", "b") if i % 2 == 0 else ("b", "a")
                launch(stem, source, f"{stem}_w_{i}", f"{stem}_b_{i}", f"{stem}_s_{i}", dest)
            launch(label + "_head", "a", f"{label}_head_w", f"{label}_head_b",
                   f"{label}_head_b", f"y{index}")

        names = {"prepare_flow": "flow", "d1_from_flow": "first", "second": "second",
                 "residual": "residual", "tail": "head"}
        specialize = None
        if onnx_grid:
            tile = json.loads((tail / "plan.json").read_text())["tuile_conv"]
            specialize = {"d1_from_flow": (d1_from_flow, dict(H=H, W=W, BM=tile, ONNX_GRID=True))}
        part(tail, "b4", tail_weights(original), names, specialize)
        launch("b4_flow", "y0", "y1", "y2", "y3", "previous")
        launch("b4_first", *features, "y3", "b4_d1_w", "b4_d1_b", "previous", "first")
        launch("b4_second", "first", "b4_conv_w", "b4_conv_b", "a")
        for i in range(8):
            source, dest = ("a", "b") if i % 2 == 0 else ("b", "a")
            launch("b4_residual", source, f"b4_body_w_{i}", f"b4_body_b_{i}", f"b4_body_s_{i}", dest)
        launch("b4_head", "a", "b4_tail_w", "b4_tail_b", "previous", FLOW, MASK)
        (out / "plan.tsv").write_text("".join("\t".join(map(str, row)) + "\n" for row in rows + launches))
        (out / "SHA256SUMS").write_text("".join(f"{sha(file)}  {file.name}\n" for file in sorted(out.iterdir())))
        load_plan(out)
        out.rename(destination)
    print(f"{arch} : {len(argc)} noyaux, {len(launches)} lancements, {destination}", flush=True)


def d1_band_launches(head="y3"):
    for index in range(D1_BAND_COUNT):
        origin = f"d1_row_{index}"
        yield "b4_warp_band", [INPUT, "feature_a", "feature_b", head, "previous", origin, "b4_entree"]
        yield "b4_first_band", ["b4_entree", "b4_d1_w", "b4_d1_b", origin, "first"]


def d1_band_origins():
    origins = np.zeros((D1_BAND_COUNT, D1_ORIGIN_BYTES // 2), dtype="<f2")
    origins[:, 0] = np.arange(D1_BAND_COUNT) * D1_BAND_ROWS
    return origins


def load_plan(path):
    # Le banc suit les mêmes octets et la même séquence que le chargeur du lecteur.
    manifest = {}
    for line in (path / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        if (not re.fullmatch("[a-zA-Z0-9_.-]+", name) or name in (".", "..", "SHA256SUMS")
                or name in manifest or sha(path / name) != digest):
            raise ValueError(f"Empreinte invalide : {name}")
        manifest[name] = digest

    header, *records = (path / "plan.tsv").read_text().splitlines()
    kind, width, height, model = header.split("\t")
    if (kind not in (HEADER, LITE_HEADER, PACKED_HEADER) or (int(width), int(height)) != (W, H)
            or not re.fullmatch("[0-9a-f]{64}", model)):
        raise ValueError("En-tête du graphe RIFE mouvement incompatible")
    packed_header = kind == PACKED_HEADER
    lite = kind == LITE_HEADER
    flow = LITE_FLOW if lite else FLOW
    kernels, weights, buffers, views, launches = {}, {}, {}, {}, []
    symbols = {"0", INPUT, flow, MASK}
    files = {"plan.tsv"}
    archs = set()
    for record in records:
        fields = record.split("\t")
        kind, name, *args = fields
        if kind == "buffer":
            size, file = args
            size = int(size)
            if name in symbols or size <= 0 or size % 2:
                raise ValueError(f"Tampon incompatible : {name}")
            symbols.add(name)
            buffers[name] = size
            if file != "-":
                if file not in manifest or (path / file).stat().st_size != size:
                    raise ValueError(f"Poids incompatible : {name}")
                files.add(file)
                weights[name] = {"fichier": file, "type": "|u1", "forme": (size,)}
        elif kind == "view":
            base, offset, size = args
            offset, size = int(offset), int(size)
            if (name in symbols or base not in buffers or offset < 0 or size <= 0 or offset % 16
                    or offset + size > buffers[base]):
                raise ValueError(f"Sous-vue incompatible : {name}")
            views[name] = (base, offset, size)
            symbols.add(name)
        elif kind == "kernel":
            file, entry, x, threads, shared, y, z = args
            grid = tuple(map(int, (x, y, z)))
            if file not in manifest or name in kernels or min(grid) <= 0 or int(threads) <= 0 or int(shared) < 0:
                raise ValueError(f"Noyau incompatible : {name}")
            files.add(file)
            archs.add({".cubin": "sm89", ".hsaco": "gfx1152"}[Path(file).suffix])
            kernels[name] = {"fichier": file, "entree": entry, "grille": grid,
                             "threads": int(threads), "partage": int(shared)}
        elif kind == "launch":
            useful = args[:-2]
            if name not in kernels or args[-2:] != ["0", "0"] or not set(useful) <= symbols:
                raise ValueError(f"Lancement incompatible : {name}")
            spec = kernels[name]
            if spec.setdefault("pointeurs_utiles", len(useful)) != len(useful):
                raise ValueError(f"Nombre de pointeurs incompatible : {name}")
            launches.append((name, useful))
        else:
            raise ValueError(f"Instruction du plan inconnue : {kind}")
    known = set(weights) | {INPUT, "0"} | {name for name, view in views.items() if view[0] in weights}
    writable = (buffers.keys() - weights.keys()) | {flow, MASK}
    for kernel, args in launches:
        outputs = 2 if kernel == "b4_head" else 1
        if (not set(args[:-outputs]) <= known or not set(args[-outputs:]) <= writable
                or set(args[-outputs:]) & set(args[:-outputs])):
            raise ValueError(f"{kernel} lit un tampon non initialisé ou écrit dans une entrée")
        known.update(args[-outputs:])
    packed = "b4_warp" in kernels
    band_labels = {"b4_warp_band", "b4_first_band"}
    banded = bool(band_labels & kernels.keys())
    if banded:
        expected_counts = (25, 71) if lite else (30, 67 + 2 * D1_BAND_COUNT)
        d1_labels = band_labels | {"b4_flow", "b4_second"}
        positions = [i for i, (name, _) in enumerate(launches) if name in d1_labels]
        bands = list(d1_band_launches("y2" if lite else "y3"))
        if (packed_header or packed or "b4_first" in kernels or not band_labels <= kernels.keys()
                or len(positions) != len(bands) + 2
                or launches[positions[0]][0] != "b4_flow" or launches[positions[-1]][0] != "b4_second"
                or launches[positions[0] + 1:positions[-1]] != bands
                or buffers.get("b4_entree") != D1_BAND_BYTES
                or weights.get("d1_rows", {}).get("fichier") != "d1_rows.bin"
                or (path / "d1_rows.bin").read_bytes() != d1_band_origins().tobytes()
                or any(views.get(f"d1_row_{index}") != ("d1_rows", D1_ORIGIN_BYTES * index, D1_ORIGIN_BYTES)
                       for index in range(D1_BAND_COUNT))):
            raise ValueError("Séquence ou origines des bandes D1 invalides")
    else:
        expected_counts = (30, 69) if packed else (29, 68)
    if (len(archs) != 1 or set(manifest) != files or (len(kernels), len(launches)) != expected_counts
            or (packed_header and not packed) or (lite and not banded)
            or not {flow, MASK} <= known):
        raise ValueError("Catalogue RIFE incomplet")
    return ({"arch": archs.pop(), "forme": [H, W], "modele_sha256": model, "format_banc": packed_header,
             "poids": weights, "noyaux": kernels, "flot": flow}, buffers, views, launches)


def reference_fixture(motion, video, instant, start, destination):
    import onnxruntime as ort
    import subprocess

    source_h = 1080
    # Le lecteur centre le contenu 1080p avec quatre lignes noires de chaque côté.
    rgb = subprocess.check_output(["ffmpeg", "-v", "error", "-ss", str(start), "-i", str(video),
                                  "-frames:v", "2", "-pix_fmt", "gbrpf32le", "-f", "rawvideo", "-"])
    frames = np.zeros((1, 11, H, W), dtype=np.float16)
    decoded = np.frombuffer(rgb, dtype="<f4").reshape(2, 3, source_h, W)
    for i in range(2):
        frames[0, 3 * i:3 * (i + 1), 4:-4, :] = decoded[i, [2, 0, 1], :, :]
    frames[0, 6] = instant
    frames[0, 7] = (2 * np.arange(W, dtype=np.float32) / (W - 1) - 1)[None, :]
    frames[0, 8] = (2 * np.arange(H, dtype=np.float32) / (H - 1) - 1)[:, None]
    frames[0, 9] = 2 / (W - 1)
    frames[0, 10] = 2 / (H - 1)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    reference = ort.InferenceSession(str(motion), providers=["CPUExecutionProvider"], sess_options=options)
    output = tuple(port.name for port in reference.get_outputs())
    if output not in ((FLOW, MASK), (LITE_FLOW, MASK)):
        raise ValueError("Sorties du modèle mouvement incompatibles")
    flow, mask = reference.run(list(output), {INPUT: frames})
    np.savez(destination, frames=frames, flow=flow, mask=mask, model_sha256=sha(motion))
    print(f"Référence CPU : {destination}", flush=True)


def warped_rgb(torch, frames, flow, mask):
    import torch.nn.functional as f

    images = frames[0, :6].reshape(2, 3, H, W).float()
    mesh = frames[:, 7:9].float()
    step = frames[:, 9:11].float()
    grid = (mesh + flow.reshape(2, 2, H, W).float() * step).permute(0, 2, 3, 1)
    pulled = f.grid_sample(images, grid, padding_mode="border", align_corners=True).half()
    return (pulled[0] * mask[0] + pulled[1] * (1 - mask[0]))[:, 4:-4, :]


def trace_replays(torch, command, count):
    from torch.cuda.profiler import profile

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        command(4)  # Le tampon A a été peuplé par la vérification.
    for _ in range(24):
        graph.replay()
    torch.cuda.synchronize()
    with profile():
        for _ in range(count):
            graph.replay()
        torch.cuda.synchronize()


@contextmanager
def open_execution(path, fixture):
    import torch

    spec, buffers, views, launches = load_plan(path)
    with np.load(fixture) as data:
        frames, flow, mask = (data[name] for name in ("frames", "flow", "mask"))
        if data["model_sha256"].item() != spec["modele_sha256"]:
            raise ValueError("La paire de référence utilise un autre modèle")
    expected = ((1, 11, H, W), (1, 4, H, W), (1, 1, H, W))
    if any(a.shape != s or a.dtype != np.float16 or not np.isfinite(a).all()
           for a, s in zip((frames, flow, mask), expected, strict=True)):
        raise ValueError("Tenseurs de référence invalides")

    class Null:
        @staticmethod
        def data_ptr():
            return 0

    package = Package(path, torch, spec)
    try:
        arena = {"0": Null(), INPUT: torch.from_numpy(frames).cuda(), **package.weights}
        for name, size in buffers.items():
            if name not in arena:
                # Empoisonne la mémoire de travail pour signaler une écriture incomplète.
                arena[name] = torch.full((size // 2,), float("nan"), device="cuda", dtype=torch.float16)
        for name, (base, offset, size) in views.items():
            arena[name] = arena[base].view(torch.uint8).narrow(0, offset, size)
        for name, reference in ((spec["flot"], flow), (MASK, mask)):
            arena[name] = torch.full(reference.shape, float("nan"), device="cuda", dtype=torch.float16)

        def command(start=0, stop=None):
            stream = torch.cuda.current_stream().cuda_stream
            for name, args in launches[start:stop]:
                package.launch(name, stream, *(arena[arg] for arg in args))

        yield torch, arena, command, (frames, flow, mask)
    finally:
        torch.cuda.synchronize()
        package.close()


def compare(path, fixture, passes, trace=0):
    with open_execution(path, fixture) as (torch, arena, command, (frames, flow, mask)):
        command()
        flow_name = FLOW if FLOW in arena else LITE_FLOW
        checks = {name: quality(torch, arena[name], torch.from_numpy(reference).cuda())
                  for name, reference in ((flow_name, flow), (MASK, mask))}
        frames_cpu = torch.from_numpy(frames)
        rgb = warped_rgb(torch, frames_cpu, arena[flow_name].cpu(), arena[MASK].cpu())
        rgb_ref = warped_rgb(torch, frames_cpu, torch.from_numpy(flow), torch.from_numpy(mask))
        checks["rgb_recale"] = quality(torch, rgb, rgb_ref)
        rms = checks["rgb_recale"]["rms"]
        psnr = -20 * math.log10(rms) if rms else float("inf")
        print(json.dumps({"fixture": str(fixture), "precision_face_onnx_cpu": checks,
                          "psnr_rgb_db": psnr}), flush=True)
        if max(checks[name]["rms"] for name in (flow_name, MASK)) > 0.015 or psnr < 50.0:
            raise RuntimeError("Flot ou masque hors tolérance face à l'ONNX CPU")
        if passes:
            # Deux encodages à froid, réemploi de A (un encodage) ou de A et B.
            scopes = {"paire_froide": 0, "nouveau_b": 4, "encodages_repris": 8}
            times = {name: samples(torch, lambda: command(start), passes) for name, start in scopes.items()}
            print(json.dumps({"rejeu_ms": times}), flush=True)
        if trace:
            trace_replays(torch, command, trace)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="job", required=True)
    build = commands.add_parser("assembler")
    build.add_argument("pieces", type=Path)
    build.add_argument("destination", type=Path)
    build.add_argument("--arch", choices=("sm89", "gfx1152"), required=True)
    build.add_argument("--onnx", type=Path, required=True)
    build.add_argument("--mouvement", type=Path, required=True)
    build.add_argument("--grille-onnx", action="store_true", help="Utiliser les quatre plans de grille FP16 du modèle")
    build.add_argument("--d2-quad", action="store_true", help="Partager les prises de la colle D2 par carrés de 2×2")
    build.add_argument("--d2-tile", choices=(16, 32, 64, 128), type=int, default=16,
                       help="Nombre de carrés par groupe pour --d2-quad")
    build.add_argument("--d2-partition", action="store_true",
                       help="Séparer les deux warps et les attributs D2 en trois groupes GPU")
    verify = commands.add_parser("verifier")
    verify.add_argument("paquet", type=Path)
    ref = commands.add_parser("reference")
    ref.add_argument("mouvement", type=Path)
    ref.add_argument("video", type=Path)
    ref.add_argument("destination", type=Path)
    ref.add_argument("--start", type=float, default=0)
    ref.add_argument("--instant", type=float, default=.375)
    gpu = commands.add_parser("mesurer")
    gpu.add_argument("paquet", type=Path)
    gpu.add_argument("fixtures", type=Path, nargs="+")
    gpu.add_argument("--passes", type=int, default=40)
    trace = commands.add_parser("tracer")
    trace.add_argument("paquet", type=Path)
    trace.add_argument("fixture", type=Path)
    trace.add_argument("--rejeux", type=int, default=12)
    args = parser.parse_args()
    if args.job == "assembler":
        assemble(args.pieces, args.destination, args.arch, args.onnx, args.mouvement,
                 args.grille_onnx, args.d2_quad, args.d2_tile, args.d2_partition)
    elif args.job == "verifier":
        meta, buffers, views, launches = load_plan(args.paquet)
        print(f"{meta['arch']} · {len(meta['noyaux'])} noyaux · {len(launches)} lancements "
              f"· {len(buffers)} tampons · {len(views)} sous-vues")
    elif args.job == "reference":
        if not 0 <= args.instant <= 1 or args.start < 0:
            parser.error("Instant et début invalides")
        reference_fixture(args.mouvement, args.video, args.instant, args.start, args.destination)
    elif args.job == "tracer":
        if args.rejeux < 1:
            parser.error("Nombre de rejeux invalide")
        with essai_exclusif():
            compare(args.paquet, args.fixture, 0, args.rejeux)
    else:
        if args.passes < 0:
            parser.error("Nombre de passes invalide")
        with essai_exclusif():
            for fixture in args.fixtures:
                compare(args.paquet, fixture, args.passes)
