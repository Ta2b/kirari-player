"""Construit et exporte les plans SPAN FP16 Balanced et Performance sur une capture du lecteur."""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import struct
import sys
import zlib

import numpy as np
import torch
import triton

from kernels import (
    gate, project, stencil, stencil_gate, stencil_gate_c48, stencil_gate_c48_split, stencil_gate_fast,
    stencil_gate_project, stencil_gate_project_c48, stencil_gate_project_c48_split,
    stencil_gate_project_rows, stencil_gate_rows, stencil_relu_c48_split,
    stencil_rows, unshuffle,
)
from vertical_gate import vertical_gate, vertical_relu
from winograd2d import transform_weights as transform_weights_2d, winograd2d

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "zml"))
from serie import essai_exclusif
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from triton_wino.kernel import transform_weights, vertical


@dataclass
class SpanWeights:
    blocks: int
    channels: int
    layers: list


def read_weights(path):
    data = path.read_bytes()
    if len(data) < 40 or data[:8] != b"AJPSPAN8":
        raise ValueError("Format SPAN inconnu")
    version, blocks, padded, channels, length, crc, kind = struct.unpack_from("<4IQII", data, 8)
    if (version, padded, kind) != (2, 64, 2) or (blocks, channels) not in ((8, 64), (5, 48)):
        raise ValueError("Le banc attend un paquet FP16 Balanced b8f64 ou Performance b5f48")
    if len(data) != length + 40 or zlib.crc32(data[40:]) != crc:
        raise ValueError("Paquet tronqué ou endommagé")
    offset = 40 + (1 + 3 * blocks) * 4
    def layer(side, inputs, outputs):
        nonlocal offset
        n = outputs * side**2 * inputs * 2
        w, b = data[offset:offset+n], data[offset+n:offset+n+outputs*4]
        offset += n + len(b)
        return w,b
    result = [layer(3, 16, padded)]
    for _ in range(blocks):
        result.extend(layer(side, padded, padded) for side in (3, 3, 3, 1))
    result.extend((layer(1, 4 * padded, padded), layer(3, padded, 48)))
    if offset != len(data):
        raise ValueError("Taille des filtres incohérente")
    return SpanWeights(blocks, channels, result)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compact_weights(weight, bias, layer, projection_layer, pixel_layer, body):
    data = np.frombuffer(weight, "<u2")
    if layer == 0:
        data = data.reshape(64, 9, 16)[:48]
    elif layer == projection_layer:
        data = data.reshape(64, 4, 64)[:48, :, :48]
    elif layer == pixel_layer:
        data = data.reshape(48, 9, 64)[:, :, :48]
    elif layer in body:
        data = data.reshape(64, 9, 64)[:48, :, :48]
    else:
        data = data.reshape(64, 64)[:48, :48]
    return data.tobytes(), bias[:48 * 4]


@dataclass
class Plan:
    result: dict
    replay: list
    labels: list


def build(args):
    with (args.onnx.open("rb")) as source:
        parent = hashlib.file_digest(source,"sha256").hexdigest()
    if not args.weights.name.endswith("-fp16c-"+parent[:16]+".span8"):
        raise ValueError("L'empreinte du paquet ne correspond pas au modèle ONNX")
    weights = read_weights(args.weights)
    blocks = weights.blocks
    projection_layer = 1 + 4 * blocks
    pixel_layer = projection_layer + 1
    width, height = 960,540
    pixels = width * height
    bm = 64
    band_rows = getattr(args, "band_rows", None)
    band_aligned = getattr(args, "band_aligned", False)
    compact = getattr(args, "compact_c48", False)
    relu_split = getattr(args, "relu_c48_split", False)
    gate_split = getattr(args, "gate_c48_split", None)
    if compact and (weights.channels != 48 or not args.project_gate or band_rows):
        raise ValueError("--compact-c48 requiert Performance, projection fusionnée et plan plein")
    if (relu_split or gate_split) and not compact:
        raise ValueError("Les variantes scindées nécessitent --compact-c48")
    activation_channels = 48 if compact else 64
    share_halo = getattr(args, "vertical_share_halo", None)
    vertical_body_pairs = 2 if share_halo in (True, "all") else 1
    vertical_gate_pairs = 2 if share_halo else 1
    if band_aligned:
        # Les extrémités en paires de lignes découpent ces tuiles sans CTA partiel.
        tiles = [bm, args.body_tuned[0], (args.gate_tuned or args.body_tuned)[0], args.project_gate[0]]
        if height % 2 or any((2 * width) % tile for tile in tiles):
            raise ValueError("Le pavage doit diviser deux lignes pour le front aligné")
    body = {1 + 4*j + i for j in range(blocks) for i in range(3)}
    package = args.sortie / "paquet"
    args.sortie.mkdir(parents=True, exist_ok=True)
    if not band_rows:
        package.mkdir(exist_ok=True)
    records = [f"span-triton-v1\t1920\t1080\t{parent}"]
    kernels, launches = {}, []
    arrays = {}
    def buffer(name, count=0, contents=None, dtype=np.float16):
        if contents is None:
            tensor = torch.empty(count,device="cuda",dtype=torch.float16)
            file = "-"
        else:
            file = name+".bin"
            if not band_rows:
                (package/file).write_bytes(contents)
            tensor = torch.from_numpy(np.frombuffer(contents,dtype).copy()).to("cuda")
        arrays[name] = tensor
        records.append(f"buffer\t{name}\t{tensor.nbytes}\t{file}")
    input_array = np.fromfile(args.image,"<f2")
    if input_array.size != 3 * 1920 * 1080: raise ValueError("Entrée NCHW 1080p attendue")
    arrays["X"] = torch.from_numpy(input_array).to("cuda")
    arrays["Y"] = torch.empty(3*2160*3840,dtype=torch.float16,device="cuda")
    buffer("input16", pixels*16)
    for name in ("stem","first","state","a","b","res"):
        buffer(name, pixels*activation_channels)
    for i, (w,b) in enumerate(weights.layers):
        if compact:
            w, b = compact_weights(w, b, i, projection_layer, pixel_layer, body)
        if args.winograd2d and i in body:
            w = transform_weights_2d(np.frombuffer(w, "<f2")).tobytes()
        elif (args.body_winograd or args.vertical) and i in body:
            w = transform_weights(np.frombuffer(w, "<f2")).tobytes()
        elif args.body_tuned and i in body:
            w = np.frombuffer(w, "<u2").reshape(activation_channels, 9, activation_channels).transpose(1, 2, 0).tobytes()
        buffer(f"w{i}", contents=w)
        buffer(f"b{i}", contents=b,dtype=np.float32)
    replay = []
    labels = []
    def add(name, func, grid, symbols, params, stages=3, warps=4):
        data = tuple(arrays[s] for s in symbols)
        def run():
            return func[(grid,)](*data,*params,num_warps=warps,num_stages=stages)
        compiled = run()
        replay.append(run)
        labels.append(name)
        if band_rows:
            return
        if name not in kernels:
            if compiled.metadata.global_scratch_size or compiled.metadata.profile_scratch_size:
                raise ValueError("Ce noyau nécessite un scratch externe")
            (package/(name+".cubin")).write_bytes(compiled.asm["cubin"])
            kernels[name] = "\t".join(map(str,("kernel",name,name+".cubin",compiled.name,grid,
                                               compiled.metadata.num_warps*32,compiled.metadata.shared)))
        launches.append("\t".join(["launch",name,*symbols,"0","0"]))
    add("unshuffle",unshuffle,triton.cdiv(pixels*16,512),["X","input16"],[width,height])
    grid = triton.cdiv(pixels,bm)
    def vertical_grid(tile, pairs):
        return triton.cdiv(width, tile // pairs) * triton.cdiv(height, 2 * pairs)

    def conv(name,i,x,y,ic,oc,relu=False,pixel=False,rows=None):
        if args.winograd2d and i in body:
            tile, outputs, warps = args.winograd2d
            groups = triton.cdiv(triton.cdiv(width, 2) * triton.cdiv(height, 2), tile) * (64 // outputs)
            add(name, winograd2d, groups, [x,f"w{i}",f"b{i}",y],
                [width,height,tile,outputs,relu], stages=1, warps=warps)
            return
        if args.vertical and i in body:
            tile, warps, stages, channels = args.vertical
            add(name, vertical_relu, vertical_grid(tile, vertical_body_pairs), [x,f"w{i}",f"b{i}",y],
                [width,height,tile,channels,stages,vertical_body_pairs], stages=stages, warps=warps)
            return
        if args.body_winograd and i in body:
            groups = triton.cdiv(width, 64) * triton.cdiv(height, 2)
            add(name, vertical, groups, [x,f"w{i}",f"b{i}",y],
                [width,height,64,64,2,1,False,True,32,False,relu,True], stages=2)
            return
        packed = bool(args.body_tuned and i in body)
        body_bm, warps, stages = args.body_tuned if packed else (bm, 4, 3)
        if relu_split and relu:
            add(name, stencil_relu_c48_split, triton.cdiv(pixels, body_bm), [x,f"w{i}",f"b{i}",y],
                [width,height,body_bm,stages], stages=stages, warps=warps)
            return
        if rows is not None:
            start, end = rows
            add(name, stencil_rows, triton.cdiv(end - start, body_bm), [x,f"w{i}",f"b{i}",y],
                [start,end,width,height,ic,relu,body_bm,packed,stages,band_aligned],
                stages=stages, warps=warps)
            return
        add(name, stencil, triton.cdiv(pixels, body_bm), [x,f"w{i}",f"b{i}",y],
            [width,height,ic,oc,relu,pixel,body_bm,packed,stages], stages=stages, warps=warps)

    # Chaque couche avance derrière son entrée. Les deux dernières lignes de son
    # ancien front restent lisibles car l'allocation est réutilisée trois couches plus bas.
    done = [0] * (1 + 3 * blocks)
    def advance(layer, ready, radius):
        end = height if ready == height else ready - radius
        if band_aligned:
            end = end // 2 * 2
        rows = done[layer] * width, end * width
        done[layer] = end
        return rows, end

    for top in range(0, height, band_rows or height):
        stem_rows, ready = advance(0, min(top + (band_rows or height), height), 0)
        conv("stem",0,"input16","stem",16,activation_channels,rows=stem_rows if band_rows else None)
        x = "stem"
        for j in range(blocks):
            i = 1+4*j
            first_rows, ready = advance(1 + 3*j, ready, 1)
            second_rows, ready = advance(2 + 3*j, ready, 1)
            gate_rows, ready = advance(3 + 3*j, ready, 1)
            conv("relu",i,x,"a",activation_channels,activation_channels,True,rows=first_rows if band_rows else None)
            conv("relu",i+1,"a","b",activation_channels,activation_channels,True,rows=second_rows if band_rows else None)
            y = "first" if j==0 else "state"
            if args.project_gate and j == blocks - 1:
                tile, warps, stages = args.project_gate
                rows = gate_rows if band_rows else ()
                total = rows[1] - rows[0] if rows else pixels
                function = stencil_gate_project_rows if band_rows else stencil_gate_project
                if compact:
                    function = stencil_gate_project_c48_split if gate_split else stencil_gate_project_c48
                params = [*rows,width,height,tile,stages,args.fast_gate]
                if band_rows:
                    params.append(band_aligned)
                add("stencil_gate_project", function, triton.cdiv(total,tile),
                    ["b",f"w{i+2}",f"b{i+2}",x,f"w{i+3}",f"b{i+3}",
                     "stem","first","a",f"w{projection_layer}",f"b{projection_layer}","res"],
                    params, stages=stages, warps=warps)
            elif args.vertical:
                tile, warps, stages, channels = args.vertical_gate or args.vertical
                add("stencil_gate", vertical_gate, vertical_grid(tile, vertical_gate_pairs),
                    ["b",f"w{i+2}",f"b{i+2}",x,f"w{i+3}",f"b{i+3}",y],
                    [width,height,tile,channels,stages,args.fast_gate,vertical_gate_pairs],
                    stages=stages, warps=warps)
            elif args.fuse_gates:
                tile, warps, stages = args.gate_tuned or args.body_tuned
                function = stencil_gate_fast if args.fast_gate else stencil_gate
                count = pixels
                params = [width,height,tile,stages]
                if compact:
                    function = stencil_gate_c48_split if gate_split == "all" else stencil_gate_c48
                    params.append(args.fast_gate)
                elif band_rows:
                    function = stencil_gate_rows
                    count = gate_rows[1] - gate_rows[0]
                    params = [*gate_rows,*params,args.fast_gate,band_aligned]
                add("stencil_gate", function, triton.cdiv(count,tile),
                    ["b",f"w{i+2}",f"b{i+2}",x,f"w{i+3}",f"b{i+3}",y],
                    params, stages=stages, warps=warps)
            else:
                conv("plain",i+2,"b","res",64,64)
                add("gate",gate,grid,[x,"res",f"w{i+3}",f"b{i+3}",y],[pixels,bm])
            x = y
        if not args.project_gate:
            add("project",project,grid,["stem",x,"first","a",f"w{projection_layer}",f"b{projection_layer}","b"],
                [pixels,bm])
    conv("pixel",pixel_layer,"res" if args.project_gate else "b","Y",activation_channels,48,pixel=True)
    torch.cuda.synchronize()
    if not band_rows:
        (package/"plan.tsv").write_text("\n".join(records+list(kernels.values())+launches)+"\n")
    output = arrays["Y"].cpu().numpy()
    if not np.isfinite(output).all(): raise ValueError("Sortie 4K non finie")
    results = {
        "modele_sha256": parent,
        "paquet_poids_sha256": sha(args.weights),
        "image_sha256": sha(args.image),
        "blocs": blocks,
        "canaux_utiles": weights.channels,
        "canaux_stockes": activation_channels,
        "relu_c48_scindees": relu_split,
        "portes_c48_scindees": gate_split,
        "sortie_fp16_sha256": hashlib.sha256(output).hexdigest(),
        "corps_tuile_warps_etapes": args.body_tuned,
        "corps_winograd": args.body_winograd,
        "winograd_2d_tuile_sorties_warps": args.winograd2d,
        "portes_fusionnees": args.fuse_gates or bool(args.vertical),
        "vertical_tuile_warps_etapes_canaux": args.vertical,
        "vertical_porte_tuile_warps_etapes_canaux": args.vertical_gate,
        "vertical_paires_par_tuile": vertical_body_pairs if args.vertical else None,
        "vertical_porte_paires_par_tuile": vertical_gate_pairs if args.vertical else None,
        "tanh_gpu_nvidia": args.fast_gate,
        "porte_tuile_warps_etapes": args.gate_tuned,
        "projection_porte_tuile_warps_etapes": args.project_gate,
        "lancements": len(replay),
        "lignes_par_bande": band_rows,
        "bandes_alignees": band_aligned,
        "gpu": torch.cuda.get_device_name(),
        "triton": triton.__version__,
    }
    if args.reference:
        ref = np.memmap(args.reference,np.float16,"r",shape=output.shape)
        err = output.astype(np.float32).clip(0,1)-ref.astype(np.float32).clip(0,1)
        results["rms_clampe_01"] = float(np.sqrt(np.mean(err*err,dtype=np.float64)))
        results["psnr_db"] = float(-20*np.log10(results["rms_clampe_01"]))
        results["max_abs_clampe_01"] = float(np.abs(err).max())
    if args.exact:
        expected = np.memmap(args.exact, "<u2", "r", shape=output.shape)
        mismatch = int(np.count_nonzero(output.view("<u2") != expected))
        results["codes_differents"] = mismatch
        if mismatch:
            raise ValueError(f"{mismatch} codes diffèrent du réseau témoin")
    if args.ecrire:
        output.tofile(args.ecrire)
    return Plan(results, replay, labels)


def capture(plan, stream):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):
        for run in plan.replay: run()
    return graph


def sample(graph, stream):
    with torch.cuda.stream(stream):
        for _ in range(12): graph.replay()
        events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(48)]
        for start, end in events:
            start.record(stream)
            graph.replay()
            end.record(stream)
        stream.synchronize()
    times = [start.elapsed_time(end) for start, end in events]
    return {"mediane_ms":float(np.median(times)),"p95_ms":float(np.percentile(times,95)),
            "echantillons_ms":times}


def profile(plan, stream):
    timings = {label: [] for label in dict.fromkeys(plan.labels)}
    for _ in range(12):
        with torch.cuda.stream(stream):
            events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                      for _ in plan.replay]
            for run, (start, end) in zip(plan.replay, events, strict=True):
                start.record()
                run()
                end.record()
        stream.synchronize()
        durations = {label: 0.0 for label in timings}
        for label, (start, end) in zip(plan.labels, events, strict=True):
            durations[label] += start.elapsed_time(end)
        for label, duration in durations.items():
            timings[label].append(duration)
    return {label: float(np.median(times)) for label, times in timings.items()}


def measure(args):
    stream = torch.cuda.Stream()
    candidate = build(args)
    candidate_graph = capture(candidate, stream)
    results = candidate.result
    if args.confirm:
        reference_project = args.project_gate if args.confirm in ("projection", "compact") else None
        reference_split_relu = (args.confirm == "compact" and bool(getattr(args, "gate_c48_split", None))
                                and getattr(args, "relu_c48_split", False))
        options = vars(args) | dict(sortie=args.sortie / "temoin", ecrire=None, reference=None,
                                    exact=None, project_gate=reference_project, vertical=None, vertical_gate=None,
                                    winograd2d=None, body_winograd=False, fast_gate=False,
                                    gate_tuned=None, body_tuned=[128, 4, 2], fuse_gates=True,
                                    band_rows=None, band_aligned=False,
                                    compact_c48=args.confirm == "compact",
                                    relu_c48_split=reference_split_relu, gate_c48_split=None)
        if args.confirm == "vertical":
            options.update(vertical=args.vertical, vertical_gate=args.vertical_gate,
                           vertical_share_halo=False, body_tuned=None, fuse_gates=False,
                           fast_gate=args.fast_gate)
        baseline = build(argparse.Namespace(**options))
        baseline_graph = capture(baseline, stream)
        runs = {"temoin": [], "candidat": []}
        for key, graph in (("temoin", baseline_graph), ("candidat", candidate_graph),
                           ("candidat", candidate_graph), ("temoin", baseline_graph)):
            runs[key].append(sample(graph, stream))
        results["temoin_abba"] = runs["temoin"]
        results["passes"] = runs["candidat"]
        results["codes_identiques_temoin_abba"] = (
            baseline.result["sortie_fp16_sha256"] == results["sortie_fp16_sha256"]
        )
        if args.profile:
            results["profil_temoin_ms"] = profile(baseline, stream)
    else:
        results["passes"] = [sample(candidate_graph, stream) for _ in range(2)]
    if args.profile:
        results["profil_mediane_ms"] = profile(candidate, stream)
    (args.sortie/"rapport.json").write_text(json.dumps(results,indent=2,ensure_ascii=False)+"\n")
    print({k: [(p["mediane_ms"], p["p95_ms"]) for p in v] if k in ("passes","temoin_abba") else v
           for k,v in results.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("onnx","weights","image","sortie"): p.add_argument("--"+name,type=Path,required=True)
    for name in ("reference","ecrire"): p.add_argument("--"+name,type=Path)
    body = p.add_mutually_exclusive_group()
    body.add_argument("--body-tuned", type=int, nargs=3, metavar=("PIXELS", "WARPS", "ETAPES"))
    body.add_argument("--body-winograd", action="store_true")
    body.add_argument("--vertical", type=int, nargs=4, metavar=("PIXELS", "WARPS", "ETAPES", "CANAUX"))
    body.add_argument("--winograd2d", type=int, nargs=3, metavar=("TUILES", "SORTIES", "WARPS"))
    p.add_argument("--vertical-gate", type=int, nargs=4, metavar=("PIXELS", "WARPS", "ETAPES", "CANAUX"))
    p.add_argument("--vertical-share-halo", nargs="?", const="all", choices=("all", "gates"),
                   help="Réutilise deux lignes communes dans tout le corps ou seulement dans les portes")
    p.add_argument("--exact", type=Path)
    p.add_argument("--profile", action="store_true", help="Mesure séparée des groupes de noyaux")
    p.add_argument("--confirm", nargs="?", const="direct", choices=("direct", "projection", "vertical", "compact"),
                   help="Mesure ABBA face au plan direct, à la projection fusionnée, à Winograd ou au C48 compact")
    p.add_argument("--fuse-gates", action="store_true", help="Microbanc 28 lancements avec convolution et porte fusionnées")
    p.add_argument("--fast-gate", action="store_true", help="Instruction tanh native NVIDIA (arrondi différent)")
    p.add_argument("--gate-tuned", type=int, nargs=3, metavar=("PIXELS", "WARPS", "ETAPES"))
    p.add_argument("--project-gate", type=int, nargs=3, metavar=("PIXELS", "WARPS", "ETAPES"))
    p.add_argument("--band-rows", type=int, choices=(64, 128), help="Banc dense direct avec front spatial")
    p.add_argument("--band-aligned", action="store_true", help="Front par paires de lignes sans tuile partielle")
    p.add_argument("--compact-c48", action="store_true", help="Stockage sur 48 canaux du SPAN Performance")
    p.add_argument("--relu-c48-split", action="store_true", help="Scinde le calcul des ReLU compactes en 32 et 16 canaux")
    p.add_argument("--gate-c48-split", choices=("project", "all"),
                   help="Scinde la dernière porte avec projection ou toutes les portes en 32 et 16 canaux")
    args = p.parse_args()
    if args.fuse_gates and not args.body_tuned:
        p.error("--fuse-gates nécessite --body-tuned")
    if args.gate_tuned and not args.fuse_gates:
        p.error("--gate-tuned nécessite --fuse-gates")
    if args.project_gate and not args.fuse_gates:
        p.error("--project-gate nécessite --fuse-gates et un corps de convolutions directes")
    if args.vertical_gate and not args.vertical:
        p.error("--vertical-gate nécessite --vertical")
    if args.vertical_share_halo and not args.vertical:
        p.error("--vertical-share-halo nécessite --vertical")
    if args.fast_gate and not (args.fuse_gates or args.vertical):
        p.error("--fast-gate nécessite des portes fusionnées")
    if args.confirm == "projection" and not args.project_gate:
        p.error("--confirm projection nécessite --project-gate")
    if args.confirm == "vertical" and not args.vertical:
        p.error("--confirm vertical nécessite --vertical")
    if args.band_rows and not args.project_gate:
        p.error("--band-rows nécessite --project-gate")
    if args.band_aligned and not args.band_rows:
        p.error("--band-aligned nécessite --band-rows")
    if args.compact_c48 and (not args.project_gate or args.band_rows):
        p.error("--compact-c48 nécessite --project-gate et un plan sans bandes")
    if (args.relu_c48_split or args.gate_c48_split or args.confirm == "compact") and not args.compact_c48:
        p.error("Les variantes scindées et --confirm compact nécessitent --compact-c48")
    with essai_exclusif(): measure(args)
