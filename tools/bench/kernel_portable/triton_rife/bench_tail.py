"""Paquet AOT et banc du dernier IFBlock complet, des quatre têtes au mouvement."""
import argparse
import ctypes as c
import hashlib
import json
from pathlib import Path

import numpy as np
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from bench import essai_exclusif, samples
from bench_d1 import quality, read_fixture
from bench_residual import layers, native_api
from d1 import d1
from finish import FINISH_OPTIONS
from residual import residual_c32
from tail import conv_second, transpose_motion


def weights(model, block=4):
    import onnx
    from onnx import helper, numpy_helper

    graph = onnx.load(model).graph
    initializers = {v.name: v for v in graph.initializer}
    nodes = {n.name: n for n in graph.node}
    prefix = f"block{block}"
    dims = ((f"{prefix}.conv0.0.0", (16, 28, 3, 3)),
            (f"{prefix}.conv0.1.0", (32, 16, 3, 3)),
            (f"{prefix}.lastconv.0", (32, 52, 4, 4)))
    convolution_nodes = (f"/{prefix}/conv0/conv0.0/conv0.0.0/Conv", f"/{prefix}/conv0/conv0.1/conv0.1.0/Conv",
                         f"/{prefix}/lastconv/lastconv.0/ConvTranspose")
    matrices = []
    biases = []
    for (key, shape), label in zip(dims, convolution_nodes, strict=True):
        node = nodes[label]
        op = "ConvTranspose" if shape[-1] == 4 else "Conv"
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        expected = {"dilations": [1, 1], "group": 1, "kernel_shape": list(shape[-2:]),
                    "pads": [1, 1, 1, 1], "strides": [2, 2]}
        if (node.op_type != op or attrs != expected
                or list(node.input[1:]) != [key + ".weight", key + ".bias"]):
            raise ValueError(f"{key} : convolution incompatible")
        w = numpy_helper.to_array(initializers[key + ".weight"])
        b = numpy_helper.to_array(initializers[key + ".bias"])
        outputs = shape[1] if op == "ConvTranspose" else shape[0]
        if w.shape != shape or b.shape != (outputs,) or w.dtype != np.float16 or b.dtype != np.float16:
            raise ValueError(f"{key} : formes FP16 inattendues")
        matrices.append(w)
        biases.append(b.astype("<f4"))
    for name in (f"/{prefix}/conv0/conv0.0/conv0.0.1/LeakyRelu", f"/{prefix}/conv0/conv0.1/conv0.1.1/LeakyRelu"):
        node = nodes[name]
        vals = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        if node.op_type != "LeakyRelu" or vals != {"alpha": 0.20000000298023224}:
            raise ValueError(f"{name} : pente inattendue")

    first = np.pad(matrices[0], ((0,0), (0,4), (0,0), (0,0))).transpose(2,3,1,0).reshape(9,32,16)
    second = matrices[1].transpose(2, 3, 1, 0).reshape(9, 16, 32)
    tail = np.zeros((4, 4, 32, 32), dtype="<f2")
    tail_bias = np.zeros(32, dtype="<f4")
    # Seuls les 20 premiers canaux de la transposée contribuent au mouvement.
    tail_bias[:20] = biases[2][:20]
    for phase in range(4):
        for tap in range(4):
            y = 3 - phase // 2 - 2 * (tap // 2)
            x = 3 - phase % 2 - 2 * (tap % 2)
            tail[phase, tap, :, :20] = matrices[2][:, :20, y, x]
    body = layers(model, block)
    return {"d1_w": first, "d1_b": biases[0], "conv_w": second, "conv_b": biases[1],
            "body_w": np.stack([w.transpose(2,3,1,0).reshape(9,32,32) for w, _, _ in body]),
            "body_b": np.stack([b for _, b, _ in body]), "body_s": np.stack([s for _, _, s in body]),
            "tail_w": tail, "tail_b": tail_bias}


def compile_package(dest, architecture, height, width, model):
    h, w = height // 4, width // 4
    programs = {
        "d1": (d1, dict(H=height, W=width, BM=16), (triton.cdiv(w * 2, 16), h * 2, 1)),
        "second": (conv_second, dict(H=h, W=w, TILE=64), (triton.cdiv(h * w, 64), 1, 1)),
        "residual": (residual_c32, dict(H=h, W=w, TILE=64), (triton.cdiv(h * w, 64), 1, 1)),
        "tail": (transpose_motion, dict(H=h, W=w, TILE=64), (triton.cdiv(h * w, 64), 4, 1)),
    }
    amd = architecture == "gfx1152"
    target = GPUTarget("hip", "gfx1152", 32) if amd else GPUTarget("cuda", 89, 32)
    ext = "hsaco" if amd else "cubin"
    dest.mkdir(parents=True, exist_ok=True)
    raw = {}
    for name, values in weights(model).items():
        filename = f"{name}.{values.dtype.name}"
        values.tofile(dest / filename)
        raw[name] = {"fichier": filename, "type": values.dtype.str, "forme": values.shape}
    manifest = {}
    for name, (function, constants, grid) in programs.items():
        sig = {arg: "constexpr" if arg in constants else "*fp32" if arg in ("Bias","Slope") else "*fp16"
               for arg in function.arg_names}
        ptrs = len(sig) - len(constants)
        attrs = {(i,): [["tt.divisibility", 16]] for i in range(ptrs)}
        module = triton.compile(ASTSource(function, sig, constexprs=constants, attrs=attrs),
                                target=target, options=dict(num_warps=4, **FINISH_OPTIONS))
        meta = module.metadata
        if meta.global_scratch_size or meta.profile_scratch_size:
            raise RuntimeError(f"{name} exige un scratch implicite")
        filename = f"{name}.{ext}"
        (dest / filename).write_bytes(module.asm[ext])
        manifest[name] = {"fichier": filename, "entree": module.name, "grille": grid,
                          "threads": meta.warp_size * meta.num_warps, "partage": meta.shared,
                          "pointeurs_utiles": ptrs}
    with model.open("rb") as file:
        sha = hashlib.file_digest(file, "sha256").hexdigest()
    result = {"abi": 1, "arch": architecture, "modele_sha256": sha, "forme": [height,width],
              "poids": raw, "noyaux": manifest}
    (dest / "plan.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


def check(result):
    if result:
        raise RuntimeError(f"Launch CUDA : statut {result}")


class Package:
    def __init__(self, base, torch, manifest=None):
        if manifest is None:
            manifest = json.loads((base / "plan.json").read_text())
        if manifest["arch"] != "sm89":
            raise ValueError("Le banc de comparaison charge des CUBIN SM89")
        self.shape = manifest["forme"]
        self.host_weights = {name: np.fromfile(base / f["fichier"], f["type"]).reshape(f["forme"])
                             for name, f in manifest["poids"].items()}
        self.weights = {name: torch.from_numpy(arr).cuda() for name, arr in self.host_weights.items()}
        self.cuda = c.CDLL("libcuda.so.1")
        self.cuda.cuModuleLoad.argtypes = [c.POINTER(c.c_void_p), c.c_char_p]
        self.cuda.cuModuleGetFunction.argtypes = [c.POINTER(c.c_void_p), c.c_void_p, c.c_char_p]
        self.cuda.cuModuleUnload.argtypes = [c.c_void_p]
        self.cuda.cuLaunchKernel.argtypes = [c.c_void_p] + [c.c_uint] * 7 + [c.c_void_p] * 3
        self.modules = []
        self.functions = {}
        try:
            for name, spec in manifest["noyaux"].items():
                module, function = c.c_void_p(), c.c_void_p()
                check(self.cuda.cuModuleLoad(c.byref(module), bytes(base / spec["fichier"])))
                self.modules.append(module)
                check(self.cuda.cuModuleGetFunction(c.byref(function), module, spec["entree"].encode()))
                self.functions[name] = (function,spec)
        except Exception:
            self.close()
            raise

    def close(self):
        for module in reversed(self.modules):
            check(self.cuda.cuModuleUnload(module))
        self.modules.clear()

    def launch(self, name, stream, *values):
        function, spec = self.functions[name]
        if len(values) != spec["pointeurs_utiles"]:
            raise ValueError(f"{name} : arguments inattendus")
        count = len(values) + 2
        data = (c.c_void_p * count)(*(v.data_ptr() for v in values), 0, 0)
        args = (c.c_void_p * count)(*(c.addressof(data) + i * c.sizeof(c.c_void_p) for i in range(count)))
        check(self.cuda.cuLaunchKernel(function, *spec["grille"], spec["threads"], 1, 1, spec["partage"],
                                       stream, args, None))


def pack_weights(torch, matrix, packing, *args):
    data = np.ascontiguousarray(matrix)
    out = np.empty_like(data)
    packing(data.ctypes.data, out.ctypes.data, *args)
    return torch.from_numpy(out).cuda()


def bind(library, name, pointers, function=None):
    fn = getattr(library, name)
    if function == "pack":
        fn.argtypes = [c.c_void_p] * pointers
        fn.restype = None
    elif function == "tile-pack":
        fn.argtypes = [c.c_void_p] * pointers + [c.c_int] * 3
        fn.restype = None
    else:
        fn.argtypes = [c.c_void_p] * pointers + [c.c_int] * 2 + [c.c_void_p]
        fn.restype = c.c_int
    return fn


def compare(torch, inputs, package, d1_path, body_path, tail_path, passes):
    h, w = (v // 4 for v in package.shape)
    if list(inputs[0].shape[1:]) != package.shape:
        raise ValueError("Fixture et paquet de tailles différentes")
    first_lib, tail_lib = (c.CDLL(str(path.resolve())) for path in (d1_path, tail_path))
    first_run = bind(first_lib, "rife_d1_native", 12)
    first_pack = bind(first_lib, "rife_d1_pack_native", 2, "pack")
    conv_run = bind(tail_lib, "rife_second_native", 5)
    tail_run = bind(tail_lib, "rife_tail_native", 6)
    tail_pack = bind(tail_lib, "rife_tail_pack", 2, "tile-pack")
    body_pack, body_run, native_halo = native_api(body_path)
    base = package.host_weights
    local = package.weights
    ref_first = pack_weights(torch, base["d1_w"].transpose(2,0,1), first_pack)
    ref_conv = pack_weights(torch, base["conv_w"].transpose(2,0,1), tail_pack, 1, 9, 16)
    ref_body = [pack_weights(torch, x.transpose(2,0,1), body_pack) for x in base["body_w"]]
    ref_tail = pack_weights(torch, base["tail_w"].transpose(0,3,1,2), tail_pack, 4, 4, 32)
    ref_tail_bias = local["tail_b"].repeat(4)
    slope = torch.full((32,), 0.20000000298023224, device="cuda", dtype=torch.float32)

    def arena():
        return [torch.full(shape, float("nan"), dtype=torch.float16, device="cuda") for shape in (
            (2*h,2*w,16), (4*h,4*w,4), (h,w,32), (h,w,32), (4,4*h,4*w), (4*h,4*w))]
    native, aot = arena(), arena()
    stream = lambda: torch.cuda.current_stream().cuda_stream

    def call_ref(function, height, width, *tensors):
        check(function(*(t.data_ptr() for t in tensors), height, width, stream()))

    def reference(target):
        x, previous, p, q, flow, mask = target
        call_ref(first_run, 4*h, 4*w, *inputs, ref_first, local["d1_b"], slope, previous, x)
        call_ref(conv_run, h, w, x, ref_conv, local["conv_b"], slope, p)
        for i, weights in enumerate(ref_body):
            call_ref(body_run, h, w, p, weights, local["body_b"][i], local["body_s"][i], q)
            p, q = q, p
        call_ref(tail_run, h, w, p, ref_tail, ref_tail_bias, previous, flow, mask)

    def launch_aot(target):
        x, previous, p, q, flow, mask = target
        package.launch("d1", stream(), *inputs, local["d1_w"], local["d1_b"], previous, x)
        package.launch("second", stream(), x, local["conv_w"], local["conv_b"], p)
        for i in range(8):
            package.launch("residual", stream(), p, local["body_w"][i], local["body_b"][i], local["body_s"][i], q)
            p, q = q, p
        package.launch("tail", stream(), p, local["tail_w"], local["tail_b"], previous, flow, mask)

    reference(native)
    launch_aot(aot)
    torch.cuda.synchronize()
    errors = {name: quality(torch, aot[i], native[i]) for name, i in (
        ("d1",0), ("flot_compact",1), ("resconv_final",2), ("flot",4), ("masque",5))}
    # Contrôle isolé des deux nouveaux noyaux à partir du même tenseur CUDA.
    package.launch("second", stream(), native[0], local["conv_w"], local["conv_b"], aot[3])
    call_ref(conv_run, h, w, native[0], ref_conv, local["conv_b"], slope, native[3])
    errors["seconde_convolution_isolee"] = quality(torch, aot[3], native[3])
    package.launch("tail", stream(), native[2], local["tail_w"], local["tail_b"], native[1], aot[4], aot[5])
    errors["tete_flot_isolee"] = quality(torch, aot[4], native[4])
    errors["tete_masque_isolee"] = quality(torch, aot[5], native[5])
    if any(errors[name]["diff_fp16"] for name in ("seconde_convolution_isolee","tete_flot_isolee","tete_masque_isolee")):
        raise RuntimeError(f"Écarts isolés {errors}")
    if errors["flot_compact"]["diff_fp16"] or errors["flot"]["rms"] > 0.005 or errors["masque"]["rms"] > 0.0005:
        raise RuntimeError(f"Dernier IFBlock : écarts inattendus {errors}")
    print(json.dumps({"forme": package.shape, "reference_cuda_halo": native_halo, "precision": errors}), flush=True)
    if passes:
        tasks = {
            "bloc": (lambda: reference(native), lambda: launch_aot(aot)),
            "tete": (lambda: call_ref(tail_run, h, w, native[2], ref_tail, ref_tail_bias, native[1], native[4], native[5]),
                     lambda: package.launch("tail", stream(), native[2], local["tail_w"], local["tail_b"],
                                            native[1], aot[4], aot[5])),
        }
        stats = {}
        for name, (first, second) in tasks.items():
            results = {"cuda": [], "triton_aot": []}
            order = (("cuda",first), ("triton_aot",second))
            for engine, run in (*order, *order[::-1]):
                results[engine].append(samples(torch, run, passes))
            stats[name] = results
        print(json.dumps({"rejeu_abba_ms": stats}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--compile", type=Path)
    mode.add_argument("--paquet", type=Path)
    p.add_argument("--onnx", type=Path)
    p.add_argument("--arch", choices=("sm89","gfx1152"), default="sm89")
    p.add_argument("--height", type=int, default=1088)
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--fixture", type=Path)
    for name in ("native-d1", "native-body", "native-tail"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--passes", type=int, default=60)
    args = p.parse_args()
    if args.compile:
        if not args.onnx or min(args.height,args.width) <= 0 or args.height % 16 or args.width % 16:
            p.error("--compile exige --onnx et des dimensions positives divisibles par 16")
        compile_package(args.compile, args.arch, args.height, args.width, args.onnx)
    else:
        if not all((args.fixture,args.native_d1,args.native_body,args.native_tail)) or args.passes < 0:
            p.error("--paquet exige --fixture et les trois bibliothèques CUDA")
        import torch
        with essai_exclusif():
            inputs = read_fixture(torch, args.fixture)
            package = Package(args.paquet, torch)
            try:
                compare(torch, inputs, package, args.native_d1, args.native_body, args.native_tail, args.passes)
            finally:
                torch.cuda.synchronize()
                package.close()
