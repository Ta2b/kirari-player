"""Qualification hors lecteur du même HSACO HIP et des mêmes poids SPAN b8f64."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import zlib

BENCH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BENCH / "kernel_portable"), str(BENCH / "zml")]
from serie import essai_exclusif
from triton_hip import C, Hip, P, mesure, ressources


KERNELS = ("unshuffle", "stem", "relu", "plain", "gate", "project", "pixel_shuffle")


def poids(path):
    data = path.read_bytes()
    if len(data) < 40 or data[:8] != b"AJPSPAN8":
        raise ValueError("Paquet SPAN invalide")
    version, blocks, padded, channels, length, crc, flags = struct.unpack_from("<4IQII", data, 8)
    if (version, blocks, padded, channels, flags) != (2, 8, 64, 64, 2):
        raise ValueError("Paquet SPAN Balanced FP16 attendu")
    if length != len(data) - 40 or zlib.crc32(data[40:]) != crc:
        raise ValueError("Taille ou CRC-32 du paquet invalide")
    offset = 40 + (1 + 3 * blocks) * 4
    layers = []
    shapes = [(3, 16, 64)] + ([(3, 64, 64)] * 3 + [(1, 64, 64)]) * blocks + [(1, 256, 64), (3, 64, 48)]
    for side, ci, co in shapes:
        middle = offset + side**2 * ci * co * 2
        end = middle + co * 4
        layers.append((data[offset:middle], data[middle:end]))
        offset = end
    if offset != len(data):
        raise ValueError("Taille incohérente des couches SPAN")
    return layers


def prepare(args):
    if args.width < 2 or args.height < 2 or args.width % 2 or args.height % 2:
        raise ValueError("Dimensions d'entrée positives et paires requises")
    if args.width > 16384 or args.height > 16384 or args.width * args.height > 7680 * 4320:
        raise ValueError("Dimensions supérieures au plafond du lecteur")
    image = args.image.read_bytes()
    if len(image) != args.width * args.height * 6:
        raise ValueError("Taille incompatible avec une image NCHW RGB FP16")
    return image, poids(args.poids)


def run(args, image, layers, hip):
    name = C.create_string_buffer(256)
    hip.hipDeviceGetName(name, len(name), args.device)
    w, h = args.width // 2, args.height // 2
    pixels = w * h
    with ExitStack() as stack:
        module = ressources(stack, hip.hipModuleLoad, hip.hipModuleUnload, os.fsencode(args.hsaco))
        functions = {label: P() for label in KERNELS}
        for label, fn in functions.items():
            hip.hipModuleGetFunction(C.byref(fn), module, label.encode())

        def allocate(nbytes):
            return ressources(stack, hip.hipMalloc, hip.hipFree, nbytes)

        def upload(data):
            gpu = allocate(len(data))
            hip.hipMemcpy(gpu, C.c_char_p(data), len(data), 1)
            return gpu

        weights = [(upload(w), upload(b)) for w, b in layers]
        x, y = upload(image), allocate(len(image) * 4)
        stem, first, state, a, b, res = [allocate(pixels * 128) for _ in range(6)]
        plan = []

        def launch(label, grid, *args):
            values = [arg if isinstance(arg, P) else C.c_int32(arg) for arg in args]
            argv = (P * len(values))(*(C.addressof(value) for value in values))
            plan.append((functions[label], grid, values, argv))

        def conv(label, src, layer, dest):
            launch(label, ((w + 15) // 16, (h + 3) // 4), src, *weights[layer], dest, w, h)

        launch("unshuffle", ((pixels + 7) // 8, 1), x, res, w, h)
        conv("stem", res, 0, stem)
        skip = stem
        points = ((pixels + 63) // 64, 1)
        for block in range(8):
            i = 1 + block * 4
            conv("relu", skip, i, a)
            conv("relu", a, i + 1, b)
            conv("plain", b, i + 2, res)
            out = first if block == 0 else state
            launch("gate", points, skip, res, *weights[i + 3], out, pixels)
            skip = out
        launch("project", points, stem, state, first, a, *weights[33], b, pixels)
        conv("pixel_shuffle", b, 34, y)

        def inference():
            for f, (gx, gy), values, argv in plan:
                hip.hipModuleLaunchKernel(f, gx, gy, 1, 128, 1, 1, 0, None, argv, None)

        hip.hipMemset(y, 255, len(image) * 4)
        inference()
        hip.hipDeviceSynchronize()
        host = C.create_string_buffer(len(image) * 4)
        hip.hipMemcpy(host, y, len(host), 2)
        output = host.raw
        bits = memoryview(output).cast("H")
        nonfinite = sum(code & 0x7c00 == 0x7c00 for code in bits)
        result = {"gpu": name.value.decode(), "lancements": len(plan), "sortie_sha256": hashlib.sha256(output).hexdigest(),
                  "composantes": len(bits), "non_finis": nonfinite}
        if args.sortie:
            args.sortie.write_bytes(output)
        if nonfinite == 0:
            result["temps"] = mesure(hip, stack, inference)
        return result


def main():
    if sys.byteorder != "little":
        raise ValueError("Le banc attend un hôte little endian")
    p = argparse.ArgumentParser(description=__doc__)
    for label in ("hsaco", "poids", "image"):
        p.add_argument(label, type=Path)
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--sortie", type=Path)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--cuda", action="store_true", help="charger le CUBIN produit par hipcc + nvcc")
    p.add_argument("--verifier", action="store_true", help="contrôle des entrées sans charger HIP")
    args = p.parse_args()
    image, layers = prepare(args)
    if args.verifier:
        print(json.dumps({"dimensions": [args.width, args.height], "couches": len(layers),
                          "image_sha256": hashlib.sha256(image).hexdigest(),
                          "hsaco_sha256": hashlib.sha256(args.hsaco.read_bytes()).hexdigest()}, indent=2))
        return
    with essai_exclusif():
        if args.cuda:
            from cuda_probe import CudaProbe
            with CudaProbe().device(args.device) as gpu:
                result = run(args, image, layers, gpu)
        else:
            gpu = Hip()
            gpu.hipInit(0)
            gpu.hipSetDevice(args.device)
            result = run(args, image, layers, gpu)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if result["non_finis"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
