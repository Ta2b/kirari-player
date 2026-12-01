#!/usr/bin/env python3
"""Qualification des réglages GridNet : ordre fixé prod → mixte → FP32, oracle avant chronos."""
import argparse
import importlib.util
import json
from pathlib import Path
import shlex
import tempfile

import calibrate
import benchmark_product_fusion as product
import numpy as np
split = product.split
HERE = Path(__file__).resolve().parent
HINTS = split.UP / "gmfss-signed-reader/profil/.cache/kirari/engines/gmfss-mix-6e49f44153e6c5fe273c1264b27ef12a45a19bb9a4afd8b6b458c90f8fef7b3e.formes"
HINTS_SHA = "4732f89f606da377cfa4eafbebd3cb410e7cef677e9b71df8135df16cb000c31"
PLANS = {
    "product": (product.LOCAL, product.LOCAL_SHA, 228763620),
    "v1": (Path("/dev/shm/kirari-gmfss-precise-nonconv-expanded-v1/ifnet.engine"),
           "5514dfc99c56902383f1c41b05b6c418b0e8bbe9f9acd1a08d2763d63c95e2ab",228760108),
    "v2": (Path("/dev/shm/kirari-gmfss-precise-nonconv-expanded-independent-v2/ifnet.engine"),
           "82a2f03b1e5e9fd4ac81793b0cc8a3be5bdc3e56cd524ab2375fa35496028c5a",228746932),
    "native": (HERE/"precise-ifnet-cpu/source-static.onnx",
               "10889bcf408bb272864eb331d93702fe443b36020b192798be219d33f7c59d2a",10736271),
    "full": (Path("/dev/shm/kirari-gmfss-precise-full-v1/ifnet.engine"),
             "ed841f66531d6ac7df07e7ab6cd828ce7b4500889acf7733f03d894083100ffb",177818300),
    "full-product": (Path("/dev/shm/kirari-gmfss-fullf32-fullcold-py_js3zj/profil/.cache/kirari/engines/aji-v3-ddcaa3c3c8e59d1ee2bfd50915cd6be9bed199ee02e7ace953c749abc55f289b.engine"),
                     "03ef8385e64178f1129a19a2591089306fc8d539cde055f18c40d1e8fbf6804d",177803660),
}


def synthetic_compare(out, label, oracle, candidate):
    red = json.loads(calibrate.RED_REFERENCE.read_text())
    prior = red["baseline"]
    spec = importlib.util.spec_from_file_location("exact_compare", split.COMPARE)
    exact = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exact)
    a = np.fromfile(oracle / "out.f32", dtype=np.float32).reshape(exact.SHAPE)
    b = np.fromfile(candidate, dtype=np.float16).reshape(exact.SHAPE)
    measured = exact.metrics(a, b)
    valid = (all(g >= max(73., p-.25) for g,p in zip(measured["psnr_db"],prior["psnr_db"])) and
             measured["max_abs"] <= 1.1*prior["max_abs"] and measured["p99_abs"] <= 1.1*prior["p99_abs"] and
             measured["min"] >= 0 and measured["max"] <= 1)
    split.dump(out / (label + ".json"), {"oracle_sha256": split.sha(oracle / "out.f32"),
        "candidate_sha256": split.sha(candidate),"fixed_baseline": prior,"candidate": measured,"valid": valid})
    return valid


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--local-authorized",required=True,action="store_true")
    p.add_argument("--second",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--shape-mode",choices=("hints","fixed","ablation","ladder","native-ladder"),default="hints")
    p.add_argument("--plan",choices=PLANS,default="product")
    a=p.parse_args()
    out=a.out.resolve()
    split.require(out.parent==HERE and not out.exists(),"nouvelle sortie attendue")
    plan, plan_sha, plan_bytes = PLANS[a.plan]
    split.attest(plan,plan_sha,plan_bytes)
    split.require((a.plan == "native" and a.shape_mode == "native-ladder") or
                  (a.plan != "native" and a.shape_mode != "native-ladder" and (a.plan == "product" or a.shape_mode == "ladder")),
                  "plans indépendants réservés au diagnostic ladder")
    split.attest(split.MODEL,split.MODEL_SHA,26504467)
    split.attest(split.COMPARE,split.COMPARE_SHA)
    split.attest(HINTS,HINTS_SHA)
    split.attest(calibrate.RED_REFERENCE,calibrate.RED_REFERENCE_SHA)
    split.runtime_identity()
    historical,second=split.baseline_fixture(),split.second_fixture(a.second.resolve())
    for f in (historical,second): split.validate_fixture(*f)
    out.mkdir()
    with tempfile.TemporaryDirectory(prefix="kirari-grid-precision-",dir="/dev/shm") as temp:
        scratch=Path(temp)
        synth_in,synth_oracle=calibrate.emit(scratch/"synth")
        results=scratch/"result"; results.mkdir()
        with split.gpu_lock(quiet=False):
            split.dump(out/"graphics.json",split.require_graphics_diagnostic())
            program = {"ablation":"grid-precision-ablation","ladder":"grid-precision-ladder",
                       "native-ladder":"grid-precision-native-ladder"}.get(a.shape_mode,"grid-precision-probe")
            if a.plan == "full": program = "grid-precision-full-ladder"
            if a.plan == "full-product": program = "grid-precision-full-product-ladder"
            command=[HERE/program,a.shape_mode,split.MODEL,plan,HINTS,
                synth_in,synth_oracle/"out.f32",historical[0],historical[1]/"out.f32",historical[2],
                second[0],second[1]/"out.f32",second[2],results]
            try:
                split.run(out,"grid",command,seconds=120,exact_runtime=True)
            except ValueError:
                # Garder les sorties d'un éventuel refus de toutes les précisions pour analyse.
                pass
        hints=results/"conv-hints.txt"
        if hints.is_file():
            (out/"conv-hints.txt").write_bytes(hints.read_bytes())
            split.dump(out/"hints-receipt.json",{"historical":HINTS_SHA,"actual":split.sha(hints)})
        if a.plan == "full-product":
            actual=out/"ifnet.layers.json"
            actual.write_bytes((results/"ifnet.layers.json").read_bytes())
            builder=Path(str(plan)+".layers.json")
            build_log=Path(str(plan)+".build.log")
            argv=shlex.split(next(s for s in build_log.read_text().splitlines() if s.startswith("&&&& RUNNING")).split(" # ",1)[1])
            split.dump(out/"product-build.argv.json",argv)
            split.dump(out/"ifnet-inspector.json",split.inspect_files(builder,actual))
            split.dump(out/"ifnet-precision.json",product.precise_ifnet.inspect_precision(actual,"full-f32",argv))
        decisions={}
        variants = ["mixed","line0","line1","line2","queue"] if a.shape_mode == "ablation" else ["prod","mixed","f32"]
        if a.shape_mode in ("ladder","native-ladder"): variants = ["combined-14","mixed","fixed-f32"]
        if a.shape_mode == "ablation":
            variants.extend(p.name.removesuffix("-synthetic.f16") for p in results.glob("combined-*-synthetic.f16"))
        for variant in variants:
            if not (results/f"{variant}-synthetic.f16").is_file(): continue
            row={}
            row["synthetic"]=synthetic_compare(out,f"{variant}-synthetic",synth_oracle,results/f"{variant}-synthetic.f16")
            for label,fixture in (("historical",historical),("second",second)):
                candidate=results/f"{variant}-{label}.f16"
                try:
                    split.compare(out,f"{variant}-{label}",fixture,candidate)
                    row[label]=True
                except ValueError:
                    row[label]=False
            decisions[variant]=row
        chosen=next((v for v,d in decisions.items() if all(d.values())),None)
        log=(out/"grid.log").read_text(errors="replace")
        selected=next((s.split(",")[1] for s in log.splitlines() if s.startswith("chosen,")),None)
        if a.shape_mode == "ablation":
            # Le C++ compare les seules routes 3/3 en ABBA ; le second oracle confirme celle retenue.
            chosen = selected if selected in decisions and all(decisions[selected].values()) else None
        split.dump(out/"decision.json",{"gates":decisions,"selected":selected,"independent_choice":chosen,
                                        "source_plan":plan_sha,"shape_mode":a.shape_mode})
        print(decisions,"chosen",chosen,flush=True)
        split.require(chosen is not None and chosen==selected and (out/"grid.exit").read_text().strip()=="0",
                      "aucun candidat admis ou verdict C++ différent")


if __name__=="__main__":
    main()
