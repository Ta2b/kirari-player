#!/usr/bin/env python3
"""Relit les preuves Strong pleine taille sans plan chargé ni GPU."""

import argparse
import hashlib
import json
import re
import shlex
from pathlib import Path

import onnx

ROOT = Path(__file__).resolve().parents[4]
PUBLIC = ROOT / "build/chantier-nvidia/upgrade-11.5-20261130/rc11-public-tfix-full1080-v1"
PRIVATE = ROOT / "reports/nvidia-stack-upgrade-20261130/builder-receipts-hardening/qualification-reader/results-v1"
S3 = "671aa090c89fa048dd3051551fe34f081291a902713831afedafa17fb7dda333"
CONF = "d202b103a29716ae099a29e61ef77f0c9e99ddc7f51626a6829eaca23495e8d3"
WARM = "ddd85d8fc98f1957344c7e7eaa9666d1678ed771f64841a96bca7105dac82462"


def require(test, message):
    if not test:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text())


def model_io(path):
    model = onnx.shape_inference.infer_shapes(onnx.load(path, load_external_data=False), check_type=True,
                                              strict_mode=True, data_prop=True)
    result = {}
    for mode, fields in (("Input", model.graph.input), ("Output", model.graph.output)):
        require(len(fields) == 1, f"frontière {mode} inattendue : {path}")
        value = fields[0]
        shape = value.type.tensor_type.shape.dim
        require(value.type.tensor_type.elem_type == onnx.TensorProto.FLOAT16 and len(shape) == 4 and
                all(d.HasField("dim_value") and d.dim_value > 0 for d in shape), f"contrat ONNX non FP16 fixe : {path}")
        result[mode] = {"name": value.name, "nchw": [d.dim_value for d in shape]}
    return result


def inspect_layer(path):
    raw = load(path)
    layers, tensors = raw["Layers"], raw["I/O Tensors"]
    require(len(tensors) == 2 and layers and all(row.get("LayerType") for row in layers), f"Inspector incomplet : {path}")
    result = {}
    for row in tensors:
        mode = row["IOMode"]
        profile, = row["ProfileInfo"]
        require(mode in ("Input", "Output") and mode not in result and row["DataType"] == "Half" and
                row["Location"] == "Device" and row["IsShapeInferenceIO"] is False and
                profile["Format"] == "Row major linear FP16 format (kLINEAR)", f"format Inspector inattendu : {path}")
        if mode == "Input":
            require(all(profile[k] == row["Dimensions"] for k in ("MinShape", "OptShape", "MaxShape")),
                    f"profil Inspector non fixe : {path}")
        result[mode] = {"name": row["Name"], "nchw": row["Dimensions"]}
    return result, len(layers)


def check_build_log(path, expected_onnx):
    lines = re.findall(r"(?m)^&&&& (RUNNING|PASSED) TensorRT\.trtexec \[TensorRT v110500\] \[b63\] # (.+)$",
                       path.read_text())
    require([label for label, _ in lines] == ["RUNNING", "PASSED"] and lines[0][1] == lines[1][1],
            f"constructeur ou commande incomplète : {path}")
    onnx_args = [v.split("=", 1)[1] for v in shlex.split(lines[0][1]) if v.startswith("--onnx=")]
    require(len(onnx_args) == 1 and Path(onnx_args[0]).name == expected_onnx, f"autre modèle construit : {path}")


def receipt_files(role, conf_key):
    if role == "conf":
        prefix = PRIVATE / "conf-new"
        return conf_key, {suffix: prefix.with_suffix(suffix) for suffix in (".sha256", ".build.log", ".layers.json")}
    folder = PUBLIC / "strong-plan-receipts"
    layers, = folder.glob(f"{role}-*.engine.layers.json")
    plan_key = layers.name.removeprefix(f"{role}-").removesuffix(".layers.json")
    return plan_key, {suffix: folder / f"{role}-{plan_key}{suffix}" for suffix in (".sha256", ".build.log", ".layers.json")}


def check(reference):
    original = PUBLIC / "failure-artifacts"
    old_log = original / "observed-conf.build.log"
    old_inspector = original / "observed-conf.layers.json"
    preflight = load(PRIVATE.parent / "preflight-v1.json")
    old_conf = preflight["plans"][preflight["conf"]]
    require(old_conf["sha256"] == CONF and old_conf["sidecars"] == {
        ".sha256": None,
        ".build.log": {"bytes": 24_576, "sha256": sha(old_log)},
        ".layers.json": {"bytes": 0, "sha256": sha(old_inspector)},
    } and old_log.stat().st_size == 24_576 and old_inspector.stat().st_size == 0, "preuve publique du refus différente")
    warm_path = PRIVATE / "result-resume-v2.json"
    cold_path = PRIVATE / "phase02-validation-v2.json"
    warm, cold = load(warm_path), load(cold_path)
    require(sha(warm_path) == WARM and warm["status"] == "completed" and
            warm["phase02_validation_sha256"] == sha(cold_path) and warm["original_unchanged"] and
            warm["phase03"]["all26_unchanged"], "reprise 26 plans non attestée")
    plans = cold["snapshot_after_phase02"]
    require(len(plans) == 26 and cold["builder_absent"] and cold["original_unchanged"], "reçu froid différent")
    conf_key, = [name for name, metadata in plans.items() if metadata["sha256"] == CONF]
    require(plans[conf_key]["bytes"] == 146132, "plan conf différent")
    contracts = load(PUBLIC / "full-contract.json")["full"]
    require(contracts["source_sha256"] == S3 and len(contracts["pieces"]) == 5, "source S3 différente")
    for name, digest in contracts["manifests"].items():
        require(sha(reference / name) == digest, f"manifeste différent : {name}")
    roles = {}
    for role, expected in contracts["pieces"].items():
        path = reference / expected["name"]
        require(path.stat().st_size == expected["bytes"] and sha(path) == expected["sha256"], f"dérivé différent : {path}")
        io = model_io(path)
        plan_key, files = receipt_files(role, conf_key)
        entry = plans[plan_key]
        for suffix, receipt in files.items():
            require(entry["sidecars"][suffix] == {"sha256": sha(receipt), "bytes": receipt.stat().st_size},
                    f"reçu différent : {role}/{suffix}")
        sidecar = files[".sha256"].read_text().split()
        require(len(sidecar) >= 2 and sidecar[0] == entry["sha256"] and int(sidecar[1]) == entry["bytes"],
                f"SHA du plan différent : {role}")
        check_build_log(files[".build.log"], expected["name"])
        inspector, layers = inspect_layer(files[".layers.json"])
        require(io == inspector and io["Input"]["nchw"] == expected["input_nchw"], f"I/O incohérentes : {role}")
        roles[role] = {"plan_sha256_in_receipt": entry["sha256"], "onnx_sha256": expected["sha256"], "io": io,
                       "layer_count": layers, "inspector_sha256": sha(files[".layers.json"])}
    ident = load(PRIVATE / "identity.json")
    require(sha(Path(ident["app"])) == ident["app_sha256"] and sha(Path(ident["module"])) == ident["module_sha256"],
            "binaires durcis différents")
    return {"scope": "CPU, ONNX exacts et reçus archivés, aucun plan moteur rechargé", "verified_bindings": roles,
            "builder_version": "11.5.0.63", "gpu_in_archived_warm": warm["device"],
            "historical_ram_profile_present": Path(ident["scratch"]).is_dir(), "app": ident["app_sha256"],
            "module": ident["module_sha256"], "warm_receipt_sha256": WARM}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--onnx-reference", type=Path, default=Path.home() / ".cache/kirari/modeles")
    args = p.parse_args()
    print(json.dumps(check(args.onnx_reference), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
