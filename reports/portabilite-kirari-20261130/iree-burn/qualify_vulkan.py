"""Rejeu des blocs IREE Vulkan : buffers résidents, fence de fin, oracle CPU indépendant."""
import argparse
from contextlib import contextmanager
import fcntl
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import uuid

import numpy as np
import onnxruntime as ort

from graphs import HERE, ROOT, sha
from qualify_cpu import measure
from run_iree import unpack

sys.path.insert(0, str(HERE.parent))
from fixture_oracle import authenticate, digest, payload, promote

OUT = HERE / "artifacts"
CASE_IDS = {"rife": "rife425-b4", "temporalfix": "temporalfix-b2", "span": "span-c64-b4"}
UUID = re.compile(r"(?i)(?:GPU-)?(?:[0-9a-f]{32}|[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12})")
VULKAN_TARGETS = ("ada", "rdna3", "generic")


@contextmanager
def gpu_locks():
    # Même ordre/non-bloquant que le chantier NVIDIA. Aucun autre verrou/repli.
    first = Path("/run/user") / str(os.getuid()) / f"kirari-banc-zml-{os.getuid()}.lock"
    second = ROOT / "build/chantier-nvidia/rtx.lock"
    with first.open("rb") as a, second.open("rb") as b:
        for lock in (a, b):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def uuid_path(value):
    value = str(value).removeprefix("vulkan://")
    if not UUID.fullmatch(value):
        raise ValueError(f"UUID de carte Vulkan requis, reçu : {value!r}")
    # Les chemins IREE peuvent être GPU- suivi de 32 hex, nvidia-smi insère des tirets.
    return str(uuid.UUID(value.lower().removeprefix("gpu-")))


def load_runtime():
    prefix = HERE / ".tools" / "unpacked"
    unpack("runtime", prefix)
    sys.path.insert(0, str(prefix))
    import iree.runtime as rt
    return rt


def receipt(case, name, target, mode, variant):
    compilation = json.loads((OUT / "iree-compilation.json").read_text())[name]
    if compilation["sha256_source"] != case["sha256"]:
        raise ValueError("Le VMFB n'est pas attesté pour le modèle courant")
    derived = ROOT / compilation["effective"]
    if sha(derived) != compilation["sha256_effective"]:
        raise ValueError("Le dérivé ONNX attesté a changé")
    if variant == "no-mma-target" and mode != "cpu-abi":
        base = OUT / "variants"
        v = json.loads((base / f"{name}-{target}-{variant}.json").read_text())
        if (v["source_sha256"] != case["sha256"] or
                v["torch_mlir_sha256"] != compilation["import"]["sha256"] or
                v["inputs"] != compilation["inputs"] or v["outputs"] != compilation["outputs"]):
            raise ValueError("Contrat du VMFB dérivé différent")
        fact = v["compile"]
    else:
        base = OUT
        key = "llvm-cpu" if mode == "cpu-abi" else f"vulkan-{target}"
        fact = compilation[key]
    path = base / fact["artifact"]
    if (fact["returncode"] != 0 or sha(path) != fact["sha256"]
            or path.stat().st_size != fact["bytes"]):
        raise ValueError(f"VMFB non attesté : {path}")
    return path, fact


def verify_exports(rt, instance, vmfb, entry):
    module = rt.VmModule.mmap(instance, str(vmfb))
    function = module.lookup_function(entry)
    if function is None or "(0rrr_r)" not in repr(function):
        raise ValueError(f"ABI async différente : {function}")
    return module, function


def reference(case, model, input_name, values):
    record = next(json.loads(line) for line in (HERE.parent / "reference-cpu.jsonl").read_text().splitlines()
                  if json.loads(line)["id"] == case["id"])
    input_sha = digest(memoryview(values).cast("B"))
    if record["model_sha256"] != case["sha256"] or record["input_sha256"] != input_sha:
        raise ValueError("L'entrée ne correspond pas à l'oracle commun")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(promote(model).SerializeToString(), options,
                                   providers=["CPUExecutionProvider"])
    if session.get_providers() != ["CPUExecutionProvider"]:
        raise ValueError("Oracle CPU seul requis")
    [expected] = session.run(None, {input_name: values.astype(np.float32)})
    expected_sha = digest(memoryview(np.ascontiguousarray(expected)).cast("B"))
    if expected_sha != record["outputs_f32"][0]["sha256"]:
        raise ValueError("Oracle FP32 différent du manifeste commun")
    return expected, input_sha


def select_vulkan(rt, uri, expected_name):
    """Seul appel découvrant le GPU, à invoquer sous le verrou et après autorisation."""
    expected_uuid = uuid_path(uri)
    driver = rt.get_driver("vulkan")
    matches = []
    for info in driver.query_available_devices():
        try:
            path_uuid = uuid_path(info["path"])
        except ValueError:
            continue
        if path_uuid == expected_uuid:
            matches.append(info)
    if len(matches) != 1:
        raise ValueError("UUID Vulkan absent ou ambigu dans les cartes visibles")
    info = matches[0]
    name = str(info["name"])
    if expected_name.casefold() not in name.casefold():
        raise ValueError(f"Carte inattendue : {name}")
    if re.search(r"(?i)llvmpipe|lavapipe|swiftshader|software|cpu", name):
        raise ValueError(f"Un GPU physique est requis, non {name}")
    # Appel explicite du backend Vulkan, jamais Config/default qui peut choisir CPU.
    return driver.create_device(info, params={}), {"uuid": expected_uuid, "name": name, "path": str(info["path"])}


def resident(rt, view, shape, gpu):
    if not isinstance(view, rt.HalBufferView) or list(view.shape) != list(shape):
        raise ValueError(f"Forme HAL inattendue : {view}")
    if view.element_type != rt.HalElementType.FLOAT_16:
        raise ValueError("Sortie/entrée HAL non FP16")
    if view.byte_length != math.prod(shape) * 2:
        raise ValueError("Longueur HAL non conforme")
    flags = view.get_buffer().memory_type()
    if gpu and (flags & int(rt.MemoryType.DEVICE_LOCAL)) != int(rt.MemoryType.DEVICE_LOCAL):
        raise ValueError(f"Tampon non device-local : flags 0x{flags:x}")
    return {"bytes": view.byte_length, "memory_flags": flags, "shape": list(shape), "dtype": "f16"}


def execute(rt, instance, module, function, device, values, expected, gpu, args):
    ctx = rt.VmContext(instance, modules=(rt.create_hal_module(instance, device), module))
    start = time.perf_counter_ns() if args.iterations else None
    source = device.allocator.allocate_buffer_copy(memory_type=rt.MemoryType.DEVICE_LOCAL,
              allowed_usage=rt.BufferUsage.DEFAULT, device=device, buffer=values,
              element_type=rt.HalElementType.FLOAT_16)
    upload_ms = (time.perf_counter_ns() - start) / 1e6 if start is not None else None
    input_meta = resident(rt, source, values.shape, gpu)
    semaphore = device.create_semaphore(0)
    serial = 0

    def one(timed=False):
        nonlocal serial
        wait = rt.HalFence.create_at(semaphore, serial)
        done = rt.HalFence.create_at(semaphore, serial + 1)
        packed = rt.VmVariantList(3)
        for obj in (source, wait, done):
            packed.push_ref(obj.ref)
        result = rt.VmVariantList(1)
        t0 = time.perf_counter_ns() if timed else None
        ctx.invoke(function, packed, result)
        if not done.wait(timeout=30_000_000_000) or semaphore.query() < serial + 1:
            raise TimeoutError("La fence IREE n'a pas confirmé le résultat après 30 secondes")
        elapsed = (time.perf_counter_ns() - t0) / 1e3 if t0 is not None else None
        serial += 1
        if len(result) != 1:
            raise ValueError("Nombre de sorties inattendu")
        return result.get_as_object(0, rt.HalBufferView), elapsed

    output, first_us = one(timed=bool(args.iterations))
    output_meta = resident(rt, output, expected.shape, gpu)
    # Seule lecture hôte : après le signal de fin et avant la série chronométrée.
    actual = rt.DeviceArray(device, output, implicit_host_transfer=False).to_host()
    bad = actual.size - int(np.count_nonzero(np.isfinite(actual)))
    if bad:
        raise ValueError(f"{bad}/{actual.size} composantes de sortie non finies")
    stats = measure(actual, expected)
    del actual, output
    limits = {"max_abs": args.max_abs, "p99_abs": args.p99_abs, "rms": args.rms}
    gated = all(v is not None for v in limits.values())
    exceeded = [k for k, limit in limits.items() if gated and stats[k] > limit]
    result = {"input_buffer": input_meta, "output_buffer": output_meta, "difference": stats,
              "activation_gate": {"limits": limits, "status": "not-set" if not gated else
                                  ("fail" if exceeded else "pass"), "exceeded": exceeded},
              "timing_scope": "none (quality only)"}
    if exceeded or not args.iterations:
        return result
    result.update(upload_ms=upload_ms, first_vm_call_and_wait_us=first_us,
                  timing_scope="VM invoke + HAL completion fence; excludes H2D input, D2H output; not GPU-only timestamps")
    for _ in range(args.warmup):
        output, _ = one()
        resident(rt, output, expected.shape, gpu)
        del output
    samples = []
    for _ in range(args.iterations):
        output, elapsed = one(timed=True)
        resident(rt, output, expected.shape, gpu)
        samples.append(elapsed)
        del output
    # Vérification après la série, hors chronos et sans D2H pendant les mesures.
    output, _ = one()
    resident(rt, output, expected.shape, gpu)
    final = rt.DeviceArray(device, output, implicit_host_transfer=False).to_host()
    final_stats = measure(final, expected)
    if final_stats['sha256_output_f16'] != stats['sha256_output_f16']:
        raise ValueError('sortie IREE différente après la série')
    result['final_output_sha256'] = final_stats['sha256_output_f16']
    result["series_us"] = samples
    result["service_us"] = {"median": float(np.median(samples)), "p95": float(np.percentile(samples, 95)),
                            "p99": float(np.percentile(samples, 99))}
    if device.allocator.has_statistics:
        result["hal_allocator_statistics"] = device.allocator.statistics
    return result


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--execute-vulkan", action="store_true", help="ouvrir réellement Vulkan (créneau GPU requis)")
    mode.add_argument("--cpu-abi-test", action="store_true", help="tester le runner avec le VMFB CPU, sans GPU")
    p.add_argument("--case", choices=CASE_IDS, default="rife")
    p.add_argument("--target", choices=VULKAN_TARGETS, default="ada")
    p.add_argument("--variant", choices=["standard", "no-mma-target"], default="standard")
    p.add_argument("--device", help="vulkan://UUID physique, requis en exécution Vulkan")
    p.add_argument("--expect-device-name", help="chaîne non vide devant être présente dans le nom Vulkan")
    p.add_argument("--iterations", type=int, default=0, help="0 = qualité seule ; 1..100 pour série")
    p.add_argument("--warmup", type=int, default=5)
    for name in ("max-abs", "p99-abs", "rms"):
        p.add_argument("--" + name, type=float, help="garde activation fixée avant la mesure, distincte du seuil vidéo")
    p.add_argument("--report", type=Path, help="nouveau JSON sous le dossier iree-burn")
    args = p.parse_args(argv)
    limits = [args.max_abs, args.p99_abs, args.rms]
    if not 0 <= args.iterations <= 100 or not 0 <= args.warmup <= 20:
        p.error("Série hors borne")
    if any(v is not None for v in limits) and (any(v is None for v in limits) or
            any(not math.isfinite(v) or v < 0 for v in limits if v is not None)):
        p.error("Il faut trois seuils finis et non négatifs")
    if args.iterations and (not (args.execute_vulkan or args.cpu_abi_test) or any(v is None for v in limits)):
        p.error("Une série exige un mode d'exécution et trois seuils activation explicites")
    if args.variant == "no-mma-target" and (args.case == "rife" or args.target == "generic" or args.cpu_abi_test):
        p.error("La variante no-mma-target est disponible pour TFix/SPAN, Ada ou RDNA3, côté Vulkan seulement")
    if args.execute_vulkan:
        if not args.device or not args.device.startswith("vulkan://") or not args.expect_device_name:
            p.error("--execute-vulkan exige un URI Vulkan UUID et le nom matériel attendu")
        try:
            uuid_path(args.device)
        except ValueError as e:
            p.error(str(e))
    elif args.device or args.expect_device_name:
        p.error("Les paramètres de carte ne s'utilisent qu'avec --execute-vulkan")
    if args.report and (not args.report.resolve().is_relative_to(HERE) or args.report.exists()):
        p.error("Nouveau fichier de rapport requis sous le dossier iree-burn")
    return args


def main(argv=None):
    args = arguments(argv)
    mode = "vulkan" if args.execute_vulkan else ("cpu-abi" if args.cpu_abi_test else "offline")
    case = next(c for c in json.loads((HERE.parent / "fixtures.json").read_text())["cases"]
                if c["id"] == CASE_IDS[args.case])
    model, input_name = authenticate(case)
    path, fact = receipt(case, args.case, args.target, mode, args.variant)
    rt = load_runtime()
    instance = rt.VmInstance()
    module, function = verify_exports(rt, instance, path, model.graph.name + "$async")
    report = {"case": case["id"], "status": "static-preflight-no-gpu", "variant": args.variant,
              "target": "llvm-cpu" if mode == "cpu-abi" else args.target,
              "model_sha256": case["sha256"], "module_sha256": fact["sha256"], "entry_abi": repr(function),
              "vmfb_exports": module.function_names, "requested_device": args.device}
    exit_code = 0
    try:
        if mode != "offline":
            values = payload(case)
            expected, input_sha = reference(case, model, input_name, values)
            report["input_sha256"] = input_sha
            if mode == "vulkan":
                with gpu_locks():
                    device, info = select_vulkan(rt, args.device, args.expect_device_name)
                    report["device"] = info
                    report.update(execute(rt, instance, module, function, device, values, expected, True, args))
                    report["status"] = "vulkan-block-only"
                    del device
            else:
                device = rt.get_device("local-sync")
                report.update(execute(rt, instance, module, function, device, values, expected, False, args))
                report["device"] = "local-sync"
                report["status"] = "cpu-abi-test-not-gpu"
                previous = json.loads((OUT / "iree-cpu-parity.json").read_text())[args.case]["difference"]
                if report["difference"]["sha256_output_f16"] != previous["sha256_output_f16"]:
                    raise ValueError("Le test ABI async CPU diffère du témoin CPU synchrone")
            if report["activation_gate"]["status"] == "fail":
                report["status"] += "-gate-failed"
                exit_code = 1
    except Exception as error:
        report["status"] = mode + "-failed"
        report["error"] = f"{type(error).__name__}: {error}"
        exit_code = 1
    text = json.dumps(report, indent=2) + "\n"
    if args.report:
        with args.report.open("x") as f:
            f.write(text)
    print(text, end="")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
