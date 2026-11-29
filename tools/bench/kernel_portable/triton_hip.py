"""Rejoue le HSACO C64 précompilé. Dépendances locales : Python 3, libamdhip64 et pilote AMD."""
import argparse
from contextlib import ExitStack
import ctypes as C
import ctypes.util
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import struct
import sys


P, U, I, Z = C.c_void_p, C.c_uint, C.c_int, C.c_size_t
PP = C.POINTER(P)
FORMATS = {
    "hipInit": [U], "hipSetDevice": [I], "hipDeviceGetName": [P, I, I],
    "hipModuleLoad": [PP, C.c_char_p], "hipModuleGetFunction": [PP, P, C.c_char_p],
    "hipModuleUnload": [P], "hipMalloc": [PP, Z], "hipFree": [P], "hipMemset": [P, I, Z],
    "hipMemcpy": [P, P, Z, I], "hipDeviceSynchronize": [],
    "hipModuleLaunchKernel": [P, U, U, U, U, U, U, U, P, PP, PP],
    "hipEventCreate": [PP], "hipEventDestroy": [P], "hipEventRecord": [P, P],
    "hipEventSynchronize": [P], "hipEventElapsedTime": [C.POINTER(C.c_float), P, P],
}


class Hip:
    def __init__(self):
        lib = ctypes.util.find_library("amdhip64") or "libamdhip64.so"
        self.api = C.CDLL(lib)
        self.api.hipGetErrorString.argtypes = [I]
        self.api.hipGetErrorString.restype = C.c_char_p
        for name, signature in FORMATS.items():
            fn = getattr(self.api, name)
            fn.argtypes = signature
            fn.restype = I
            fn.errcheck = self.check
            setattr(self, name, fn)

    def check(self, code, fn, args):
        if code:
            msg = self.api.hipGetErrorString(code)
            raise RuntimeError(f"{fn.__name__} ({code}) : {msg.decode() if msg else 'inconnu'}")


def ressources(stack, create, destroy, *args):
    handle = P()
    create(C.byref(handle), *args)
    stack.callback(destroy, handle)
    return handle


def donnees(path, size, sha):
    raw = path.read_bytes()
    if len(raw) != size or hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(f"Taille ou contenu inattendu de {path}")
    return raw


SOURCES = {
    "activation": "73e0b627fa0aae94e26940d29f4dad03663ef4a636a8afb8f366f238c1d420ce",
    "poids": "05c5053b3fe281a9de9ceb6092df6bc5b42e7c38050a4426ef64a736eae7a223",
    (31, 17): "a486e48dff2bc01508f9e6796b060f998ad0f791929c3141cd864ed6d46da0b7",
    (960, 540): "3a342492aec5e9ed3f34f0b7b3f2364bc4a5d9b4362c9b10871f32507238f85f",
}


def comparer(output, oracle, w, h):
    if sys.byteorder != "little":
        raise ValueError("Le banc attend un hôte little-endian")
    tables = [memoryview(buffer).cast("H") for buffer in (output, oracle)]
    half = [struct.unpack("<e", struct.pack("<H", i))[0] for i in range(65536)]
    stats = {k: {"pixels": 0, "ecarts_bits": 0, "non_finis": 0, "max": 0., "sse": 0.}
             for k in ("bords", "interieur")}
    for y in range(h):
        rows = [("bords", 0, w)] if y in (0, h - 1) else [
            ("bords", 0, 1), ("interieur", 1, w - 1), ("bords", w - 1, w)]
        for name, x0, x1 in rows:
            s = stats[name]
            s["pixels"] += x1 - x0
            a, b = [v[(y*w+x0)*64:(y*w+x1)*64] for v in tables]
            if a == b:  # Les deux oracles figés ci-dessus contiennent uniquement des valeurs finies.
                continue
            for i, j in zip(a, b):
                if i == j:
                    continue
                s["ecarts_bits"] += 1
                diff = half[i] - half[j]
                if not math.isfinite(diff):
                    s["non_finis"] += 1
                else:
                    s["max"] = max(s["max"], abs(diff))
                    s["sse"] += diff * diff
    for s in stats.values():
        s["rms"] = math.sqrt(s.pop("sse") / (s["pixels"]*64))
    return stats


def mesure(hip, stack, lancer):
    events = [ressources(stack, hip.hipEventCreate, hip.hipEventDestroy) for _ in range(2)]
    for _ in range(8):
        lancer()
    hip.hipDeviceSynchronize()
    times = []
    for _ in range(24):
        hip.hipEventRecord(events[0], None)
        for _ in range(8):
            lancer()
        hip.hipEventRecord(events[1], None)
        hip.hipEventSynchronize(events[1])
        ms = C.c_float()
        hip.hipEventElapsedTime(C.byref(ms), *events)
        times.append(ms.value * 1000 / 8)
    p95 = statistics.quantiles(times, n=100, method="inclusive")[94]
    return {"mediane_us": statistics.median(times), "p95_us": p95, "observations_us": times}


def auditer(args):
    manifest = json.loads(args.manifeste.read_text())
    w, h = manifest["dimensions"]
    if (w, h) not in ((31, 17), (960, 540)) or manifest["kernarg"] != [
            "activation", "poids", "biais", "sortie", "null", "null"]:
        raise ValueError("Forme ou ABI du HSACO non prise en charge")
    if manifest["blocs"] != (w*h+63)//64 or manifest["threads"] != 4*manifest["wave"]:
        raise ValueError("Géométrie de lancement incompatible")
    hsaco = args.manifeste.with_name(manifest["hsaco"])
    if hashlib.sha256(hsaco.read_bytes()).hexdigest() != manifest["hsaco_sha"]:
        raise ValueError("HSACO différent du binaire précompilé")
    captures = donnees(args.fixture / "activations.f16", 960*540*128, SOURCES["activation"])
    if w != 960:
        captures = b"".join(captures[y*960*128:(y*960+w)*128] for y in range(h))
    packed = donnees(args.fixture / "poids.bin", 73984, SOURCES["poids"])
    oracle = donnees(args.references / f"cuda-direct-{w}x{h}.f16", w*h*128, SOURCES[w,h])
    return manifest, hsaco, [captures, packed[:73728], packed[73728:]], oracle


def run(args):
    m, hsaco, data, oracle = auditer(args)
    if args.verifier:
        return {"verification": "empreintes du HSACO et des données", "cible": m["cible"], "dimensions": m["dimensions"]}
    hip = Hip()
    hip.hipInit(0)
    hip.hipSetDevice(args.device)
    name = C.create_string_buffer(256)
    hip.hipDeviceGetName(name, len(name), args.device)
    with ExitStack() as stack:
        module = ressources(stack, hip.hipModuleLoad, hip.hipModuleUnload, os.fsencode(hsaco))
        func = P()
        hip.hipModuleGetFunction(C.byref(func), module, m["symbole"].encode())
        buffers = []
        for raw in data:
            ptr = ressources(stack, hip.hipMalloc, hip.hipFree, len(raw))
            hip.hipMemcpy(ptr, C.c_char_p(raw), len(raw), 1)
            buffers.append(ptr)
        out = ressources(stack, hip.hipMalloc, hip.hipFree, len(oracle))
        hip.hipMemset(out, 255, len(oracle))
        # HIP prend les adresses des six paramètres. Les deux scratchs ont une taille nulle.
        params = buffers + [out, P(), P()]
        pointers = (P * len(params))(*(C.addressof(p) for p in params))

        def lancer():
            hip.hipModuleLaunchKernel(func, m["blocs"], 1, 1, m["threads"], 1, 1, m["partage_dynamique"],
                                      None, pointers, None)

        lancer()
        hip.hipDeviceSynchronize()
        output = C.create_string_buffer(len(oracle))
        hip.hipMemcpy(output, out, len(oracle), 2)
        scores = comparer(output.raw, oracle, *m["dimensions"])
        report = {"gpu": name.value.decode(), "dimensions": m["dimensions"], "hsaco": m["hsaco_sha"],
                  "sha_sortie": hashlib.sha256(output).hexdigest(), "qualite": scores}
        if not any(s["non_finis"] for s in scores.values()):
            report["temps"] = mesure(hip, stack, lancer)
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifeste", "fixture", "references"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--verifier", action="store_true", help="contrôler le paquet sur CPU uniquement")
    args = parser.parse_args()
    try:
        import serie
    except ModuleNotFoundError:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "zml"))
        import serie
    with serie.essai_exclusif():
        result = run(args)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if any(s["non_finis"] for s in result.get("qualite", {}).values()):
        raise SystemExit(2)
