#!/usr/bin/env python3
"""Réévaluer le flux réellement consommé par la paire GMFSS fullcold avec les quatre oracles M3 historiques."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("split_run",HERE.parent/"gmfss-ifnet-gridnet-split/run.py")
split=importlib.util.module_from_spec(spec); spec.loader.exec_module(split)
spec=importlib.util.spec_from_file_location("gmflow_m3",split.ROOT/"tools/bench/span_native/gmflow_m3.py")
m3=importlib.util.module_from_spec(spec); spec.loader.exec_module(m3)
TRIAL=split.CAMPAIGN/"lot3-gmflow-m3.AEiSBV"
PROFILE=Path("/dev/shm/kirari-gmfss-fullf32-fullcold-py_js3zj/profil/.cache/kirari")
MODEL=PROFILE/"modeles/gmfss_fortuna_union_s05_pair-1920x1152-t2-7b8e76826304da62-natif1-576x960-3a97c5c7739732c7-flow.onnx"
PLAN=PROFILE/"engines/aji-v3-b4e5834c7ec80f28a24868bb572db10e84f1151595f25e73a306e03e476bfa7d.engine"
PLAN_SHA="2a9fe9d6bbfe46e8d07fa8baf58236033f2c7793ba095331ad24d6f2b77fea9d"

def baseline(root,case):
    path=root/case
    rows=json.loads((path/"metrics.json").read_text())
    m3.require(set(rows)==set(m3.OUTPUTS),"témoin historique incomplet")
    for role,shape in m3.OUTPUTS.items():
        split.attest(path/m3.raw_filename(role,"output",shape),rows[role]["sha256_raw"])
    return rows

def min_channel(row):
    return min(c["psnr_db"] for c in row["channels"])

def functional_graphics_snapshot():
    # Même liste de processus graphiques que le prévol Kirari ; seule la borne SM est
    # retirée pour cette parité numérique sans aucun chrono, après réservation explicite.
    env={**os.environ,"LC_ALL":"C"}
    pmon=subprocess.check_output(["nvidia-smi","pmon","-s","u","-d","1","-c","3"],
                                 timeout=6,text=True,env=env)
    summary=subprocess.check_output(["nvidia-smi","--query-gpu=utilization.gpu,utilization.decoder,utilization.encoder",
                                     "--format=csv,noheader,nounits"],timeout=4,text=True,env=env)
    aggregate=[s.strip() for s in summary.strip().split(",")]
    split.require(len(aggregate)==3 and all(s.isdecimal() for s in aggregate),"télémétrie GPU incomplète")
    sm,dec,enc=map(int,aggregate)
    whitelist={"kwin_wayland","plasmashell","polkit-kde-auth","Xwayland","Code","Codex"}
    samples=[]
    for line in pmon.splitlines():
        fields=line.split()
        if not fields or fields[0].startswith("#"): continue
        split.require(len(fields)>=10 and fields[0].isdecimal() and fields[2] in ("G","C+G") and
                      fields[9] in whitelist,"charge GPU autre que le bureau autorisé")
        numbers=(fields[3],fields[5],fields[6])
        split.require(all(s=="-" or s.isdecimal() for s in numbers),"télémétrie processus incomplète")
        ps,pe,pd=(int(s.replace("-","0")) for s in numbers)
        split.require(not pe and not pd,"encodage/décodage concurrent")
        samples.append({"process":fields[9],"type":fields[2],"sm":ps,"encode":pe,"decode":pd})
    split.require(samples and not dec and not enc,"encodage/décodage ou télémétrie absente")
    return {"scope":"parité numérique sans chrono, bureau actif autorisé","aggregate_sm_pct":sm,
            "decode_pct":dec,"encode_pct":enc,"samples":samples}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--local-authorized",required=True,action="store_true")
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--allow-graphics-load",action="store_true")
    a=p.parse_args()
    out=a.out.resolve()
    split.require(out.parent==HERE and not out.exists(),"nouvelle sortie attendue")
    split.attest(PLAN,PLAN_SHA,19694508)
    split.attest(MODEL,m3.MODEL_SHA256)
    split.runtime_identity()
    args=SimpleNamespace(prepared=TRIAL/"cpu",model=MODEL,trtexec=split.RUNTIME/"trtexec")
    manifest=m3.verify_prepare(args)
    before={name:(baseline(TRIAL/"production-113",name),baseline(TRIAL/"fast/baseline",name))
            for name in m3.CASE_NAMES}
    out.mkdir()
    split.dump(out/"identity.json",{"model_sha256":m3.MODEL_SHA256,"plan_sha256":PLAN_SHA,
        "plan_bytes":PLAN.stat().st_size,"prepared_manifest_sha256":split.sha(TRIAL/"cpu/manifest.json"),
        "cases":list(m3.CASE_NAMES),"scope":"aucun build ni tuner, garde M3 historique"})
    old_run=m3.run_cmd
    def bounded(*args,**kwargs):
        kwargs["timeout"]=min(60,kwargs.get("timeout",60))
        return old_run(*args,**kwargs)
    m3.run_cmd=bounded
    results={}
    snapshot=functional_graphics_snapshot if a.allow_graphics_load else split.require_graphics_diagnostic
    with split.gpu_lock(quiet=False), tempfile.TemporaryDirectory(prefix="kirari-gmflow-fullcold-audit-",dir="/dev/shm") as temp:
        scratch=Path(temp)
        split.dump(out/"graphics-before.json",snapshot())
        os.environ.update(LD_LIBRARY_PATH=f"{split.RUNTIME}:{split.CUDART.parent}",
                          CUDA_CACHE_DISABLE="1",HOME=str(scratch),XDG_CACHE_HOME=str(scratch),
                          LD_DEBUG="libs",LD_DEBUG_OUTPUT=str(scratch/"loader"))
        os.environ.pop("LD_PRELOAD",None)
        for index,name in enumerate(m3.CASE_NAMES):
            first,second=before[name]
            case=scratch/name
            inspector=scratch/"actual.layers.json" if index==0 else None
            got=m3.inference(args,PLAN,name,case,base=first,report=inspector)
            row={}
            for role in m3.OUTPUTS:
                current,old113,old115=got[role],first[role],second[role]
                row[role]={"absolute_eligible":m3.eligible(current,None,role),
                    "eligible_vs_113":m3.eligible(current,old113,role),
                    "eligible_vs_115":m3.eligible(current,old115,role),
                    "min_channel_db": {"current":min_channel(current),"11.3":min_channel(old113),"11.5_old":min_channel(old115)},
                    "max_abs":{"current":current["max_abs"],"11.3":old113["max_abs"],"11.5_old":old115["max_abs"]},
                    "p99_abs":{"current":current["p99_abs"],"11.3":old113["p99_abs"],"11.5_old":old115["p99_abs"]},
                    "bit_identical_vs_113":current["sha256_raw"]==old113["sha256_raw"],
                    "bit_identical_vs_115":current["sha256_raw"]==old115["sha256_raw"],
                    "current":current}
            results[name]=row
            dest=out/name; dest.mkdir()
            for receipt in ("infer.command.json","infer.log","metrics.json"):
                shutil.copy2(case/receipt,dest/receipt)
            split.dump(dest/"comparison.json",row)
        actual=scratch/"actual.layers.json"
        builder=Path(str(PLAN)+".layers.json")
        contract1,inspect1=m3.load_contract(builder)
        contract2,inspect2=m3.load_contract(actual)
        split.require(contract1==contract2,"contrat Inspector changé")
        shutil.copy2(actual,out/"actual.layers.json")
        split.dump(out/"inspection.json",{"builder":inspect1,"context":inspect2})
        libs=[]
        for loader in scratch.glob("loader.*"):
            selected=[line.split("calling init:",1)[1].strip() for line in loader.read_text(errors="replace").splitlines()
                      if "calling init:" in line and line.strip().endswith("/libnvinfer.so.11")]
            if selected: libs.extend(selected)
        split.require(len(libs)==4 and set(libs)=={str(split.RUNTIME/"libnvinfer.so.11")},"runtime autre que le vendor exact")
        split.dump(out/"runtime-loader.json",libs)
        split.dump(out/"graphics-after.json",snapshot())
    flat=[row for case in results.values() for row in case.values()]
    verdict={"absolute_pass_count":sum(r["absolute_eligible"] for r in flat),
             "relative_to_113_and_absolute_pass_count":sum(r["eligible_vs_113"] for r in flat),
             "relative_to_115_and_absolute_pass_count":sum(r["eligible_vs_115"] for r in flat),
             "bit_identical_to_113":sum(r["bit_identical_vs_113"] for r in flat),
             "bit_identical_to_115":sum(r["bit_identical_vs_115"] for r in flat),
             "role_count":len(flat),"all_pass":all(r["eligible_vs_113"] and r["eligible_vs_115"] for r in flat)}
    split.dump(out/"decision.json",verdict)
    print(verdict,flush=True)

if __name__=="__main__": main()
