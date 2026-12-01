#!/usr/bin/env python3
"""Éprouvette d'import CPU ; le sous-ordre plan-vulkan ne charge aucun pilote."""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import onnx
from onnx import AttributeProto, TensorProto, helper, numpy_helper


def lift_model(model):
    """Préserver exactement les valeurs des constantes FP16, pas les arrondis intermédiaires."""
    lifted = onnx.ModelProto()
    lifted.CopyFrom(model)
    graph = lifted.graph
    inputs = {x.name for x in graph.input}
    if any(t.name in inputs for t in graph.initializer):
        raise ValueError("initialiseur également exposé en entrée")
    supported = {"Conv", "ConvTranspose", "Add", "Mul", "Relu", "LeakyRelu", "Tanh"}
    for node in graph.node:
        if node.domain or node.op_type not in supported:
            raise ValueError(f"conversion FP32 hors contrat: {node.domain}:{node.op_type}")
        for attr in node.attribute:
            if attr.type in {AttributeProto.GRAPH, AttributeProto.GRAPHS, AttributeProto.SPARSE_TENSOR,
                             AttributeProto.SPARSE_TENSORS, AttributeProto.TENSORS}:
                raise ValueError(f"attribut hors contrat: {node.name}:{attr.name}")
            if attr.type == AttributeProto.TENSOR and attr.t.data_type == TensorProto.FLOAT16:
                attr.t.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(attr.t).astype("f4"),
                                                        name=attr.t.name))
    if graph.sparse_initializer or lifted.functions:
        raise ValueError("constantes creuses ou fonctions locales hors contrat")
    for tensor in graph.initializer:
        if tensor.data_type == TensorProto.FLOAT16:
            tensor.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(tensor).astype("f4"),
                                                    name=tensor.name))
    for value in [*graph.input, *graph.output, *graph.value_info]:
        if not value.type.HasField("tensor_type"):
            raise ValueError(f"valeur non tensorielle hors contrat: {value.name}")
        if value.type.tensor_type.elem_type == TensorProto.FLOAT16:
            value.type.tensor_type.elem_type = TensorProto.FLOAT
    lifted = onnx.shape_inference.infer_shapes(lifted, check_type=True, strict_mode=True)
    onnx.checker.check_model(lifted)
    return lifted


def make_synthetic(path):
    weights = (np.arange(36, dtype="f4").reshape(2, 2, 3, 3) / 40 - 0.4).astype("f2")
    bias = np.array([-0.15, 0.32], dtype="f2")
    shape = [1, 2, 5, 7]
    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("Conv", ["X", "W", "B"], ["A"], pads=[1, 1, 1, 1]),
             helper.make_node("LeakyRelu", ["A"], ["Y"], alpha=0.2)],
            "synthetique_nchw",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT16, shape)],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT16, shape)],
            [numpy_helper.from_array(weights, name="W"), numpy_helper.from_array(bias, name="B")],
        ),
        opset_imports=[helper.make_opsetid("", 18)], ir_version=9,
    )
    onnx.checker.check_model(model)
    onnx.save(model, path)


def one_tensor(graph):
    if len(graph.input) != 1 or len(graph.output) != 1:
        raise ValueError("exige une entrée et une sortie")
    in_, out = graph.input[0], graph.output[0]
    shape = tuple(d.dim_value for d in in_.type.tensor_type.shape.dim)
    if len(shape) != 4 or shape[0] != 1 or min(shape) <= 0:
        raise ValueError(f"exige NCHW statique au lot 1, reçu {shape}")
    if in_.type.tensor_type.elem_type != TensorProto.FLOAT:
        raise ValueError("l'oracle doit être le graphe levé FP32")
    return in_.name, out.name, shape


def checked_name(names, kind):
    if len(names) != 1:
        raise ValueError(f"exige un seul nom de {kind}, reçu {names}")
    return names[0]


def run_ncnn(param, weights, input_fp32, threads):
    import ncnn

    net = ncnn.Net()
    net.opt.num_threads = threads
    net.opt.use_vulkan_compute = False
    net.opt.use_fp16_packed = False
    net.opt.use_fp16_storage = False
    net.opt.use_fp16_arithmetic = False
    net.opt.use_packing_layout = False
    if net.load_param(str(param)) != 0 or net.load_model(str(weights)) != 0:
        raise RuntimeError("ncnn: échec chargement param/modèle")
    in_name = checked_name(net.input_names(), "entrée")
    out_name = checked_name(net.output_names(), "sortie")
    with net.create_extractor() as extractor:
        if extractor.input(in_name, ncnn.Mat(input_fp32[0])) != 0:
            raise RuntimeError("ncnn: entrée refusée")
        code, output = extractor.extract(out_name)
        if code != 0:
            raise RuntimeError(f"ncnn: sortie refusée ({code})")
        result = np.array(output)[None, ...]
    return result, {"version": ncnn.__version__, "input": in_name, "output": out_name,
                    "backend": "CPU demandé; use_vulkan_compute=false"}


def run_ncnn_vulkan(args, half, expected_shape, reps):
    if not args.require_gpu:
        raise ValueError("Vulkan exige --require-gpu ; aucun repli CPU")
    if args.weights is None or len(expected_shape) != 4 or expected_shape[0] != 1:
        raise ValueError("Vulkan exige poids et sortie NCHW lot=1")
    command = [str(args.runner.resolve(strict=True)), "--require-gpu",
               str(args.device_index), args.vendor, args.device_name,
               str(args.model.resolve(strict=True)), str(args.weights.resolve(strict=True)),
               *map(str, half.shape[1:]), *map(str, expected_shape[1:]), str(reps), args.precision]
    if getattr(args, "diagnostic_receipt", None):
        command.append(str(args.warmups))
    if args.slang_layout:
        command.extend(["1", str(args.slang_layout.resolve(strict=True))])
    process = subprocess.run(command, input=memoryview(half).cast("B"), capture_output=True,
                             timeout=args.timeout, check=False)
    stderr = process.stderr.decode("utf-8", errors="replace")
    print(stderr, file=sys.stderr, end="")
    if process.returncode != 0:
        raise RuntimeError(f"NCNN Vulkan refusé ({process.returncode}), aucun repli")
    prefix = "KIRARI_NCNN_RESULT "
    receipts = [json.loads(line[len(prefix):]) for line in stderr.splitlines() if line.startswith(prefix)]
    if len(receipts) != 1:
        raise RuntimeError("reçu NCNN Vulkan absent ou ambigu")
    receipt = receipts[0]
    predicted_bytes = int(np.prod(expected_shape)) * 4
    storage = args.precision != "fp32"
    arithmetic = args.precision == "fp16-arithmetic"
    bits = 16 if storage else 32
    checks = {
        "cpu_fallback": False, "precision": args.precision, "device_index": args.device_index,
        "device": args.device_name, "vendor": int(args.vendor, 0),
        "explicit_h2d_count": 1, "explicit_d2h_count": 1,
        "fp16_packed": storage, "fp16_storage": storage, "fp16_arithmetic": arithmetic,
        "device_input_bits": bits, "device_output_bits": bits,
        "logical_h2d_bytes": half.size * (bits // 8),
        "logical_d2h_bytes": int(np.prod(expected_shape)) * (bits // 8),
        "host_input_fp16_bytes": half.size * 2, "host_output_fp32_bytes": predicted_bytes,
    }
    if any(receipt.get(key) != value for key, value in checks.items()):
        raise RuntimeError("contrat de route Vulkan/transfert non attesté")
    if args.slang_layout:
        layout = receipt.get("slang_layout", {})
        if (layout.get("stages"), layout.get("chain_submissions"), layout.get("explicit_boundary_copies")) != (2, 1, 0):
            raise RuntimeError("contrat de chaînage Slang/NCNN non attesté")
        layout["shader_sha256"] = sha(args.slang_layout)
    times = receipt.get("service_ms_host_excluding_explicit_io", [])
    if len(times) != reps or not all(np.isfinite(t) and t > 0 for t in times):
        raise RuntimeError("chronométrage Vulkan incomplet ou invalide")
    if getattr(args, "diagnostic_receipt", None) and receipt.get("warmups") != args.warmups:
        raise RuntimeError("warmup NCNN inattendu")
    if len(process.stdout) != predicted_bytes:
        raise RuntimeError("flux de sortie Vulkan FP32 trop court/long")
    result = np.frombuffer(process.stdout, dtype="<f4").reshape(expected_shape)
    return result, receipt | {"backend": "NCNN Vulkan device-only (dispatch audit)",
                              "version": "20261020 C++", "runner_sha256": sha(args.runner)}


def run_mnn(path, input_fp32, threads):
    import MNN
    from importlib.metadata import version

    interpreter = MNN.Interpreter(str(path))
    session = interpreter.createSession({"backend": "CPU", "numThread": threads, "precision": "high"})
    in_tensors = interpreter.getSessionInputAll(session)
    out_tensors = interpreter.getSessionOutputAll(session)
    in_name = checked_name(list(in_tensors), "entrée")
    out_name = checked_name(list(out_tensors), "sortie")
    in_tensor = in_tensors[in_name]
    in_shape = tuple(in_tensor.getShape())
    if in_shape != input_fp32.shape:
        raise RuntimeError(f"MNN: forme entrée {in_shape} != {input_fp32.shape}")
    host_input = MNN.Tensor(in_shape, MNN.Halide_Type_Float,
                           input_fp32, MNN.Tensor_DimensionType_Caffe)
    in_tensor.copyFromHostTensor(host_input)
    code = interpreter.runSession(session)
    if code != 0:
        raise RuntimeError(f"MNN: échec d'exécution ({code})")
    out_tensor = out_tensors[out_name]
    out_shape = tuple(out_tensor.getShape())
    host_output = MNN.Tensor(out_shape, MNN.Halide_Type_Float, MNN.Tensor_DimensionType_Caffe)
    out_tensor.copyToHostTensor(host_output)
    return np.array(host_output.getNumpyData()), {
        "version": version("MNN"), "input": in_name, "output": out_name,
        "backend": "CPU explicitement demandé", "precision": "high",
    }


def run_mnn_cpp(args, half, expected_shape):
    if args.weights is not None or len(expected_shape) != 4 or expected_shape[0] != 1:
        raise ValueError("MNN C++ exige un seul .mnn et NCHW lot 1")
    command = [str(args.runner.resolve(strict=True)), "--require-cpu",
               str(args.model.resolve(strict=True)), *map(str, half.shape[1:]), *map(str, expected_shape[1:]),
               str(args.winograd_level)]
    process = subprocess.run(command, input=memoryview(half).cast("B"), capture_output=True,
                             timeout=args.timeout, check=False)
    stderr = process.stderr.decode("utf-8", errors="replace")
    print(stderr, file=sys.stderr, end="")
    if process.returncode:
        raise RuntimeError(f"MNN source CPU refusé ({process.returncode})")
    prefix = "KIRARI_MNN_RESULT "
    receipts = [json.loads(line[len(prefix):]) for line in stderr.splitlines() if line.startswith(prefix)]
    size = int(np.prod(expected_shape)) * 4
    if (len(receipts) != 1 or receipts[0].get("backend") != "CPU"
            or receipts[0].get("main_forward_type") != 0 or receipts[0].get("output_bytes") != size
            or receipts[0].get("winograd_hint") != args.winograd_level
            or len(process.stdout) != size):
        raise RuntimeError("contrat MNN CPU/forme de sortie non attesté")
    return np.frombuffer(process.stdout, dtype="<f4").reshape(expected_shape), receipts[0] | {
        "runner_sha256": sha(args.runner),
    }


def parse_mnn_dispatch(stderr):
    lines = stderr.splitlines()
    begin, end = "KIRARI_MNN_EXPLICIT_RUN_BEGIN", "KIRARI_MNN_EXPLICIT_RUN_END"
    if lines.count(begin) != 1 or lines.count(end) != 1 or any(
            line.startswith("KIRARI_MNN_REJECT ") for line in lines):
        raise RuntimeError("MNN : exécution explicite/audit refusé ou incomplet")
    first, last = lines.index(begin), lines.index(end)
    if first >= last:
        raise RuntimeError("MNN : séquence d'audit invalide")
    active, commands, completed, constants = None, 0, 0, 0
    for line in lines[first + 1:last]:
        if line == "KIRARI_MNN_DISPATCH_BEGIN":
            if active is not None:
                raise RuntimeError("MNN : pipelines imbriqués non attestés")
            active = 0
        elif line.startswith("KIRARI_MNN_COMMAND "):
            if active is None:
                raise RuntimeError("MNN : commande hors pipeline")
            try:
                fields = {key: int(value) for key, value in
                          (entry.split("=", 1) for entry in line.split()[1:])}
            except ValueError as error:
                raise RuntimeError("MNN : reçu de commande invalide") from error
            expected = {"op", "backend", "copy", "non_vk_inputs", "host_constants", "non_vk_outputs"}
            if (set(fields) != expected or fields["op"] < 0 or fields["backend"] != 7
                    or fields["copy"] != 0 or fields["non_vk_inputs"] != 0
                    or fields["non_vk_outputs"] != 0 or fields["host_constants"] < 0):
                raise RuntimeError("MNN : commande CPU, copie bridge ou tenseur backend non attesté")
            active += 1
            constants += fields["host_constants"]
        elif line.startswith("KIRARI_MNN_DISPATCH_END count="):
            count = int(line.split("=", 1)[1])
            if active is None or active != count or count <= 0:
                raise RuntimeError("MNN : nombre de commandes non attesté")
            commands += count
            completed += 1
            active = None
    if active is not None or completed == 0 or commands == 0:
        raise RuntimeError("MNN : preuve de dispatch Vulkan manquante")
    return {"cpu_fallback": False, "audited_pipelines": completed, "gpu_dispatch_commands": commands,
            "host_constant_inputs_at_dispatch": constants, "active_bridge_copy_commands": 0,
            "dispatch_proof": "instrumentation Pipeline::execute avant onExecute"}


def run_mnn_vulkan(args, half, expected_shape):
    if not args.require_gpu or args.weights is not None or len(expected_shape) != 4 or expected_shape[0] != 1:
        raise ValueError("MNN Vulkan exige --require-gpu, un modèle et NCHW lot 1")
    timing = bool(getattr(args, "diagnostic_receipt", None))
    d2d = bool(getattr(args, "d2d_reset", False))
    library = args.audit_library.resolve(strict=True)
    if library.name != "libMNN.so":
        raise ValueError("bibliothèque MNN auditée explicite requise")
    lib_sha = sha(library)
    if lib_sha != args.audit_library_sha:
        raise ValueError("SHA-256 de libMNN auditée différent")
    if timing and lib_sha != "d4d10820664264354162b54745382e204cfaf2356e7804c9afade47bc394a223":
        raise ValueError("lib Buffer upstream non instrumentée exacte requise")
    mode = ("--require-gpu-d2d-timing" if timing else "--require-gpu-d2d-audit") if d2d else (
        "--require-gpu-timing" if timing else "--require-gpu")
    command = [str(args.runner.resolve(strict=True)), mode,
               str(args.device_index), args.vendor, args.device_name,
               str(args.model.resolve(strict=True)), *map(str, half.shape[1:]), *map(str, expected_shape[1:])]
    if timing:
        command += [str(args.warmups), str(args.reps)]
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(library.parent)
    env.pop("LD_PRELOAD", None)
    process = subprocess.run(command, input=memoryview(half).cast("B"), capture_output=True,
                             timeout=args.timeout, check=False, env=env)
    stderr = process.stderr.decode("utf-8", errors="replace")
    print(stderr, file=sys.stderr, end="")
    if process.returncode != 0:
        raise RuntimeError(f"MNN Vulkan refusé ({process.returncode}), aucun repli admis")
    if timing:
        if "KIRARI_MNN_COMMAND " in stderr:
            raise RuntimeError("instrumentation présente dans la série temporelle")
        dispatch = {"dispatch_proof": "jumeau instrumenté antérieur; non observé directement pendant série"}
    else:
        dispatch = parse_mnn_dispatch(stderr)
    prefix = "KIRARI_MNN_VULKAN_RESULT "
    receipts = [json.loads(line[len(prefix):]) for line in stderr.splitlines() if line.startswith(prefix)]
    if len(receipts) != 1:
        raise RuntimeError("MNN : reçu Vulkan absent ou ambigu")
    receipt = receipts[0]
    size = int(np.prod(expected_shape)) * 4
    checks = {
        "backend": "Vulkan", "main_forward_type": 7, "precision": "fp32", "version": "3.6.2",
        "device": args.device_name, "device_index": args.device_index, "vendor": int(args.vendor, 0),
        "tuning": "none", "record_batch": True, "device_input_bits": 32, "device_output_bits": 32,
        "explicit_h2d_count": 1, "explicit_d2h_count": 1,
        "logical_h2d_bytes": half.size * 4, "logical_d2h_bytes": size,
    }
    if (any(receipt.get(k) != v for k, v in checks.items()) or len(process.stdout) != size
            or receipt.get("input_buffer_size", 0) < half.size * 4
            or receipt.get("output_buffer_size", 0) < size):
        raise RuntimeError("MNN : identité GPU, forme ou buffers FP32 non attestés")
    if d2d:
        resets = args.warmups + args.reps if timing else 2
        d2d_contract = {"d2d_reset": True, "d2d_snapshot_count": 1, "d2d_reset_count": resets,
                        "logical_d2d_bytes": (resets + 1) * half.size * 4}
        if any(receipt.get(key) != value for key, value in d2d_contract.items()):
            raise RuntimeError("MNN : nombre/volume des remises à neuf D2D non attesté")
        if not timing and dispatch.get("audited_pipelines") != 2:
            raise RuntimeError("MNN : les deux exécutions D2D doivent être auditées")
    if timing:
        times = receipt.get("host_service_ms_resident", [])
        if (receipt.get("timing_uninstrumented") is not True or receipt.get("warmups") != args.warmups
                or len(times) != args.reps or not all(np.isfinite(t) and t > 0 for t in times)):
            raise RuntimeError("chronométrage MNN incomplet")
        return np.frombuffer(process.stdout, dtype="<f4").reshape(expected_shape), receipt | dispatch | {
            "runner_sha256": sha(args.runner), "upstream_library_sha256": lib_sha,
        }
    return np.frombuffer(process.stdout, dtype="<f4").reshape(expected_shape), receipt | dispatch | {
        "runner_sha256": sha(args.runner), "audit_library_sha256": lib_sha,
    }


def check_output(actual, expected, atol, rtol):
    same_shape = actual.shape == expected.shape
    result = {"shape": list(actual.shape), "reference_shape": list(expected.shape),
              "dtype": str(actual.dtype), "atol": atol, "rtol": rtol, "pass": False}
    if not same_shape or actual.dtype != np.float32 or expected.dtype != np.float32:
        return result
    sumsq = 0.
    worst = 0.
    bad = 0
    flat_actual, flat_expected = actual.ravel(), expected.ravel()
    for start in range(0, flat_actual.size, 1 << 18):
        out = flat_actual[start:start + (1 << 18)]
        ref = flat_expected[start:start + (1 << 18)]
        if not np.isfinite(out).all() or not np.isfinite(ref).all():
            return result | {"finite": False}
        delta = np.abs(out.astype("f8") - ref)
        bad += int(np.count_nonzero(delta > atol + rtol * np.abs(ref.astype("f8"))))
        sumsq += float(np.sum(delta * delta))
        worst = max(worst, float(delta.max(initial=0)))
    return result | {"finite": True, "max_abs": worst, "rmse": (sumsq / flat_actual.size) ** 0.5,
                     "outside_tolerance": bad, "elements": flat_actual.size, "pass": bad == 0}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prior_diagnostic(args, digest, reference_sha, original_sha):
    p = json.loads(args.diagnostic_receipt.read_text())
    r = p["runtime"]
    if (p["input"]["fixture"] != args.fixture or p["input"]["sha256_raw_le"] != digest
            or p["oracle"]["output_sha256_raw_le"] != reference_sha
            or p["original_f16_onnx_sha256"] != original_sha or p["import_basis_sha256"] != sha(args.oracle)
            or r["model_sha256"] != sha(args.model) or r["device"] != args.device_name
            or r["device_index"] != args.device_index or r["vendor"] != int(args.vendor, 0)
            or r["precision"] != args.precision or r.get("cpu_fallback") is not False
            or r["explicit_h2d_count"] != 1 or r["explicit_d2h_count"] != 1 or p.get("finite") is not True):
        raise ValueError("reçu fonctionnel antérieur incompatible")
    if args.precision == "fp32":
        if p.get("pass") is not True or p["atol"] != args.atol or p["rtol"] != args.rtol:
            raise ValueError("garde FP32 antérieure différente")
    elif p.get("functional_output_finite_and_shaped") is not True:
        raise ValueError("reçu FP16 non fonctionnel")
    if args.command == "vulkan-ncnn":
        if r["weights_sha256"] != sha(args.weights) or r["layer_audit_non_input"] <= 0:
            raise ValueError("NCNN : poids/route antérieurs différents")
    else:
        if (r.get("audit_library_sha256") != "49c4a7d56ecdabf69c61c9a5156d8a5e752580dab15e917e23a3d4eba07f659a"
                or r["main_forward_type"] != 7 or r["gpu_dispatch_commands"] <= 0
                or r["active_bridge_copy_commands"] != 0 or r["host_constant_inputs_at_dispatch"] != 0):
            raise ValueError("MNN : audit exact des commandes antérieures requis")
        d2d = bool(getattr(args, "d2d_reset", False))
        if d2d != bool(r.get("d2d_reset", False)):
            raise ValueError("MNN : route D2D différente du reçu")
        if d2d and (r["d2d_reset_count"] != 2 or r["d2d_snapshot_count"] != 1
                    or r["audited_pipelines"] != 2):
            raise ValueError("MNN : audit D2D répété requis")
    return p


def run(args):
    import onnxruntime as ort

    model = onnx.load(args.oracle)
    in_name, out_name, shape = one_tensor(model.graph)
    entries = args.input
    reference_model = model
    original_sha = None
    if args.fixture:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        import fixture_oracle as shared

        cases = json.loads((Path(shared.__file__).parent / "fixtures.json").read_text())["cases"]
        case = next(c for c in cases if c["id"] == args.fixture)
        original, source_name = shared.authenticate(case)
        original_sha = case["sha256"]
        if source_name != in_name:
            raise ValueError("nom d'entrée différent du témoin commun")
        reference_model = shared.promote(original)
        half = shared.payload(case)
    elif entries:
        if entries.suffix == ".npy":
            half = np.load(entries, allow_pickle=False)
        else:
            half = np.fromfile(entries, dtype="<f2").reshape(shape)
    else:
        rng = np.random.default_rng(args.seed)
        half = (rng.random(shape, dtype=np.float32) * 2 - 1).astype("<f2")
    if half.dtype != np.dtype("<f2") or half.shape != shape or not np.isfinite(half).all():
        raise ValueError("l'entrée doit correspondre au NCHW FP16 fini du manifeste")
    half = np.ascontiguousarray(half)
    digest = hashlib.sha256(memoryview(half).cast("B")).hexdigest()
    if args.input_sha and digest != args.input_sha:
        raise ValueError("SHA-256 des octets FP16 différente du contrat")
    input_fp32 = half.astype("f4")
    config = ort.SessionOptions()
    config.intra_op_num_threads = args.threads
    config.inter_op_num_threads = 1
    config.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    reference_bytes = reference_model.SerializeToString()
    session = ort.InferenceSession(reference_bytes, config, providers=["CPUExecutionProvider"])
    if session.get_providers() != ["CPUExecutionProvider"]:
        raise RuntimeError(f"oracle non CPU: {session.get_providers()}")
    (expected,) = session.run([out_name], {in_name: input_fp32})
    diagnostic = bool(getattr(args, "diagnostic_receipt", None))
    if diagnostic:
        ref_sha = hashlib.sha256(memoryview(np.ascontiguousarray(expected)).cast("B")).hexdigest()
        prior = prior_diagnostic(args, digest, ref_sha, original_sha)
        # Exécuter le binaire de mesure une fois sans chronométrage explicite;
        # toute copie/readback de cette passe distincte reste hors série.
        check_args = copy.copy(args)
        check_args.reps = 0
        check_args.warmups = 1
        if args.command == "vulkan-ncnn":
            checked, _ = run_ncnn_vulkan(check_args, half, expected.shape, 0)
        else:
            checked, _ = run_mnn_vulkan(check_args, half, expected.shape)
        checked_stats = check_output(checked, expected, args.atol, args.rtol)
        if (checked_stats.get("finite") is not True
                or (args.precision == "fp32" and checked_stats["pass"] is not True)):
            raise RuntimeError("sortie du binaire de mesure hors garde, pas de série")
        checked_sha = hashlib.sha256(memoryview(np.ascontiguousarray(checked)).cast("B")).hexdigest()
        del checked
        if args.command == "vulkan-ncnn":
            actual, runtime = run_ncnn_vulkan(args, half, expected.shape, args.reps)
            times = runtime["service_ms_host_excluding_explicit_io"]
            # Le reçu FP32 v0 précède l'ajout des champs elembits. Il atteste
            # les octets logiques 4*éléments ; le runner actuel vérifie aussi bits.
            keys = ("driver_version", "device_id", "layer_audit_non_input",
                    "logical_h2d_bytes", "logical_d2h_bytes")
            if args.precision != "fp32":
                keys += ("device_input_bits", "device_output_bits")
        else:
            actual, runtime = run_mnn_vulkan(args, half, expected.shape)
            times = runtime["host_service_ms_resident"]
            keys = ("driver_version", "device_id", "queue_family", "backend", "tuning", "record_batch",
                    "input_buffer_size", "output_buffer_size", "input_dimension_type", "output_dimension_type")
        if any(runtime[k] != prior["runtime"][k] for k in keys):
            raise RuntimeError("route/device différente du reçu fonctionnel")
        actual_sha = hashlib.sha256(memoryview(np.ascontiguousarray(actual)).cast("B")).hexdigest()
        if actual_sha != checked_sha:
            # Conserver la preuve numérique, sans promouvoir une série dont
            # la répétition résidente n'a pas restitué la même sortie brute.
            after_stats = check_output(actual, expected, args.atol, args.rtol)
            print(json.dumps({"status": "REJECTED_NONIDENTICAL_RESIDENT_OUTPUT", "fixture": args.fixture,
                "precision": args.precision, "untimed_metrics": checked_stats, "timed_metrics": after_stats,
                "untimed_output_sha256_raw_le": checked_sha, "timed_output_sha256_raw_le": actual_sha,
                "prior_receipt_sha256": sha(args.diagnostic_receipt), "model_sha256": sha(args.model),
                "input_sha256_raw_le": digest, "oracle_output_sha256_raw_le": ref_sha}, indent=2, allow_nan=False))
            print("sortie variable entre contrôle et série, temps non retenu", file=sys.stderr)
            return 1
        scope = ("host D2D restoration + runSession through GPU completion; no host transfers"
                 if getattr(args, "d2d_reset", False) else
                 "host submit through GPU completion; resident inputs/outputs")
        runtime["diagnostic_timing"] = {"scope": scope,
            "prior_receipt_sha256": sha(args.diagnostic_receipt), "samples": times,
            "untimed_output_sha256_raw_le": checked_sha, "timed_output_sha256_raw_le": actual_sha,
            "p50_ms": float(np.percentile(times, 50)), "p95_ms": float(np.percentile(times, 95)),
            "p99_ms": float(np.percentile(times, 99)), "gpu_event_samples": None}
    elif args.command == "vulkan-ncnn":
        # Aucune série chronométrée n'est déclenchée si la première sortie Vulkan ne passe pas la garde.
        actual, runtime = run_ncnn_vulkan(args, half, expected.shape, 0)
        qualification = check_output(actual, expected, args.atol, args.rtol)
        if args.precision == "fp32":
            runtime["qualification_before_timing"] = qualification
        if args.reps and qualification["pass"]:
            actual, runtime = run_ncnn_vulkan(args, half, expected.shape, args.reps)
            runtime["qualification_before_timing"] = qualification
    elif args.command == "mnn-vulkan":
        actual, runtime = run_mnn_vulkan(args, half, expected.shape)
    elif args.command == "mnn-cpp":
        actual, runtime = run_mnn_cpp(args, half, expected.shape)
    elif args.backend == "ncnn":
        if args.weights is None:
            raise ValueError("ncnn exige --weights")
        actual, runtime = run_ncnn(args.model, args.weights, input_fp32, args.threads)
    else:
        if args.weights is not None:
            raise ValueError("MNN n'utilise pas --weights")
        actual, runtime = run_mnn(args.model, input_fp32, args.threads)
    result = check_output(actual, expected, args.atol, args.rtol) | {
        "oracle": {"version": ort.__version__, "backend": session.get_providers()[0],
                   "onnx_sha256": hashlib.sha256(reference_bytes).hexdigest(), "output": out_name,
                   "output_sha256_raw_le": hashlib.sha256(memoryview(np.ascontiguousarray(expected)).cast("B")).hexdigest()},
        "output_sha256_raw_le": hashlib.sha256(memoryview(np.ascontiguousarray(actual, dtype="<f4")).cast("B")).hexdigest(),
        "import_basis_sha256": sha(args.oracle),
        "original_f16_onnx_sha256": original_sha,
        "runtime": runtime | {"model_sha256": sha(args.model)},
        "input": {"shape": list(shape), "dtype": "float16", "sha256_raw_le": digest,
                  "fixture": args.fixture, "seed": case["seed"] if args.fixture else (None if entries else args.seed)},
    }
    if args.weights is not None:
        result["runtime"]["weights_sha256"] = sha(args.weights)
    if args.command == "vulkan-ncnn" and args.precision != "fp32":
        # Cette garde était définie pour la sonde FP32, pas pour juger la qualité FP16.
        # En demi-précision, fournir des écarts mesurés sans inventer ni abaisser un seuil produit.
        result["diagnostic_fp32_tolerance_pass"] = result.pop("pass")
        result["quality_status"] = "UNQUALIFIED_FP16_NO_QUALITY_THRESHOLD"
        structure_ok = (result.get("finite") is True and result["shape"] == result["reference_shape"]
                        and result["dtype"] == "float32")
        result["functional_output_finite_and_shaped"] = structure_ok
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0 if structure_ok else 1
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["pass"] else 1


def vulkan_plan(args):
    # On n'initialise ni NCNN, ni MNN, ni le loader Vulkan. Cette action est consultative.
    print(json.dumps({
        "status": "PLAN_ONLY_GPU_NOT_EXECUTED", "runtime": args.backend, "device": args.device,
        "NCNN": "C++: NCNN_VULKAN=ON, dispositif explicite; auditer les couches et enregistrer VkMat/VkCompute",
        "MNN": "C++: MNN_VULKAN=ON; vérifier l'affectation par opérateur, le backend de secours n'est pas une preuve",
        "gate": "arrêt si GPU/ICD incorrect, opérateur CPU, précision différente ou sortie hors garde",
    }, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    lift = commands.add_parser("lift")
    lift.add_argument("source", type=Path)
    lift.add_argument("destination", type=Path)
    synth = commands.add_parser("synth")
    synth.add_argument("destination", type=Path)
    cpu = commands.add_parser("cpu")
    cpu.add_argument("backend", choices=["ncnn", "mnn"])
    vk = commands.add_parser("vulkan-ncnn", help="exécute le Vulkan C++ explicitement autorisé")
    vk.set_defaults(backend="ncnn")
    vk.add_argument("--require-gpu", action="store_true", required=True)
    vk.add_argument("--runner", type=Path, required=True)
    vk.add_argument("--device-index", type=int, required=True)
    vk.add_argument("--vendor", required=True, help="identifiant PCI hexadécimal explicite")
    vk.add_argument("--device-name", required=True, help="nom exact du VkPhysicalDevice")
    vk.add_argument("--precision", choices=["fp32", "fp16-storage", "fp16-arithmetic"], default="fp32")
    vk.add_argument("--slang-layout", type=Path, help="SPIR-V du témoin RGB entrelacé ↔ planaire")
    def bounded_int(low, high):
        def parse(value):
            number = int(value)
            if not low <= number <= high:
                raise argparse.ArgumentTypeError(f"entier entre {low} et {high}")
            return number
        return parse
    vk.add_argument("--reps", type=bounded_int(0, 30), default=0,
                    help="0 : qualification uniquement ; autres : qualification avant répétitions")
    vk.add_argument("--timeout", type=bounded_int(1, 600), default=180, help="secondes par passage")
    mnn_cpp = commands.add_parser("mnn-cpp", help="CPU MNN C++ source sans import Python")
    mnn_cpp.set_defaults(backend="mnn")
    mnn_cpp.add_argument("--runner", type=Path, required=True)
    mnn_cpp.add_argument("--timeout", type=bounded_int(1, 600), default=180)
    mnn_cpp.add_argument("--winograd-level", type=int, choices=[0, 3], default=3)
    mnn_vk = commands.add_parser("mnn-vulkan", help="qualification MNN Vulkan Buffer instrumentée")
    mnn_vk.set_defaults(backend="mnn")
    mnn_vk.add_argument("--require-gpu", action="store_true", required=True)
    mnn_vk.add_argument("--runner", type=Path, required=True)
    mnn_vk.add_argument("--audit-library", type=Path, required=True)
    mnn_vk.add_argument("--audit-library-sha", required=True)
    mnn_vk.add_argument("--device-index", type=int, required=True)
    mnn_vk.add_argument("--vendor", required=True)
    mnn_vk.add_argument("--device-name", required=True)
    mnn_vk.add_argument("--timeout", type=bounded_int(1, 600), default=180)
    mnn_vk.set_defaults(precision="fp32")
    mnn_vk.add_argument("--d2d-reset", action="store_true",
                        help="nouvelle route MNN : entrée immuable distincte remise à neuf par copie D2D")
    mnn_vk.add_argument("--reps", type=bounded_int(0, 30), default=0)
    for timed in (vk, mnn_vk):
        timed.add_argument("--diagnostic-receipt", type=Path)
        timed.add_argument("--warmups", type=bounded_int(1, 10), default=3)
    for probe in (cpu, vk, mnn_cpp, mnn_vk):
        probe.add_argument("oracle", type=Path)
        probe.add_argument("model", type=Path)
        probe.add_argument("--weights", type=Path)
        probe.add_argument("--input", type=Path)
        probe.add_argument("--fixture", choices=["temporalfix-b2", "span-c64-b4", "rife425-b4"])
        probe.add_argument("--input-sha")
        probe.add_argument("--seed", type=int, default=20261130)
        probe.add_argument("--threads", type=int, choices=[1, 2], default=2)
        probe.add_argument("--atol", type=float, default=1e-4)
        probe.add_argument("--rtol", type=float, default=1e-4)
    plan = commands.add_parser("plan-vulkan")
    plan.add_argument("backend", choices=["ncnn", "mnn"])
    plan.add_argument("--device", required=True, help="identité du dispositif cible, sans ouverture")
    args = parser.parse_args()
    if args.command == "lift":
        if args.source.resolve() == args.destination.resolve():
            parser.error("ne jamais remplacer le graphe source")
        onnx.save(lift_model(onnx.load(args.source)), args.destination)
    elif args.command == "synth":
        make_synthetic(args.destination)
    elif args.command in {"cpu", "vulkan-ncnn", "mnn-cpp", "mnn-vulkan"}:
        if args.fixture and args.input:
            parser.error("--fixture et --input sont exclusifs")
        if not all(np.isfinite(x) and x >= 0 for x in [args.atol, args.rtol]):
            parser.error("tolérances finies positives")
        diagnostic = getattr(args, "diagnostic_receipt", None)
        if diagnostic and (not args.fixture or args.reps != 10 or args.warmups != 3):
            parser.error("série diagnostique exige fixture, 3 échauffements et 10 répétitions")
        if args.command == "mnn-vulkan" and args.reps and not diagnostic:
            parser.error("MNN chronométré exige reçu instrumenté antérieur")
        if args.command == "vulkan-ncnn" and args.precision != "fp32" and args.reps and not diagnostic:
            parser.error("pas de chrono FP16 avant définition et qualification d'une garde qualité")
        if args.command == "vulkan-ncnn" and args.slang_layout and (
            args.precision != "fp32" or args.reps or diagnostic
        ):
            parser.error("--slang-layout est réservé au témoin FP32 sans série")
        return run(args)
    else:
        vulkan_plan(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
