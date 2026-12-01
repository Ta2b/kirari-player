#!/usr/bin/env python3
"""Plan court sous bureau actif. Sans --execute, aucune commande ou télémétrie GPU n'est lancée."""
import argparse
import contextlib
import csv
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import tempfile
import time

import perf_fixture
import perf_plan

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
LOCKS = (Path("/run/user/1000/kirari-banc-zml-1000.lock"), REPO/"build/chantier-nvidia/rtx.lock")
GPU_QUERY = "timestamp,name,uuid,pci.bus_id,display_active,utilization.gpu,utilization.memory,temperature.gpu,power.draw,clocks.sm,clocks.mem,pstate,memory.used"


def stamp():
    return datetime.now(timezone.utc).isoformat()


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2)+"\n")


def plan(args):
    old = json.loads(args.plan.read_text())
    fixture = Path(old["fixture"])
    assert perf_fixture.sha(fixture/"manifest.json") == old["fixture_manifest_sha256"]
    meta = json.loads((fixture/"manifest.json").read_text())
    assert [meta["atol"], meta["rtol"]] == [1e-5,2e-5]
    for n,digest in meta["sha256"].items():
        assert perf_fixture.sha(fixture/n) == digest
    source = {(s["backend"],s["op"]):s for s in old["quality"]}
    for backend in ("slang","cubecl"):
        assert perf_fixture.sha(Path(source[backend,"conv"]["command"][0])) == old["sha256_binaries"][backend]
    for name,digest in old["sha256_shaders"].items():
        assert perf_fixture.sha(ROOT/"perf-shaders"/name) == digest
    witness = json.loads((args.witness_pack/"manifest.json").read_text())
    assert witness["fixture_sha256"] == old["fixture_manifest_sha256"]
    for n,digest in witness["files"].items():
        assert perf_fixture.sha(args.witness_pack/n) == digest
    ctx = {"mode":"diagnostic sous bureau actif, pas classement", "device":old["expected_device"],
           "fixture":str(fixture), "fixture_manifest_sha256":old["fixture_manifest_sha256"],
           "gate":old["gate"], "batch":args.batch, "iterations":args.iterations, "rounds":args.rounds,
           "condition":"garde en p50/p95; l'écart de fond est observé, jamais soustrait", "steps":[]}
    wg,pix = args.wg,args.pix
    vkname=f"vulkan-q4-wg{wg}-pix{pix}"
    for op in ("conv","warp","fused","split"):
        for rnd in range(args.rounds):
            if op=="conv":
                order=["slang","cubecl",vkname,vkname,"cubecl","slang"]
                if rnd%2: order=[vkname,"cubecl","slang","slang","cubecl",vkname]
            else:
                order=["slang","cubecl","cubecl","slang"]
                if rnd%2: order=order[::-1] if order[0]!=order[-1] else ["cubecl","slang","slang","cubecl"]
            for pos,backend in enumerate(order):
                if backend==vkname:
                    cmd=[str(ROOT/"vulkan_conv_witness"),str(args.witness_pack),str(fixture),"TEMP",str(wg),str(pix),str(args.iterations),str(args.batch),old["expected_device"]]
                    output_index=3
                else:
                    cmd=list(source[backend,op]["command"])
                    output_index=3 if backend=="slang" else 2
                    cmd[output_index]="TEMP"
                    cmd[output_index+1]=str(args.iterations)
                    cmd[5 if backend=="slang" else 6]=str(args.batch)
                ctx["steps"].append({"block":f"{op}-r{rnd+1}","pos":pos+1,"backend":backend,"op":op,
                                     "command":cmd,"output_index":output_index,"binary_sha256":perf_fixture.sha(Path(cmd[0]))})
    return ctx


def telemetry_cmd(loop=False):
    cmd=["nvidia-smi","--id=0",f"--query-gpu={GPU_QUERY}","--format=csv,noheader,nounits"]
    if loop: cmd+= ["--loop-ms=250"]
    return cmd


def background(expected):
    samples=[]
    for _ in range(3):
        result=subprocess.run(telemetry_cmd(),capture_output=True,text=True,timeout=5,check=True)
        row=next(csv.reader(result.stdout.splitlines(),skipinitialspace=True))
        if len(row)!=13 or row[1]!=expected:
            raise ValueError(f"télémétrie de carte inattendue : {result.stdout!r}")
        samples.append(row)
        time.sleep(.15)
    proc=subprocess.run(["nvidia-smi","--id=0","--query-compute-apps=pid,process_name,used_gpu_memory","--format=csv,noheader,nounits"],
                        capture_output=True,text=True,timeout=5,check=True)
    identities=sorted([row[:2] for row in csv.reader(proc.stdout.splitlines(),skipinitialspace=True) if len(row)>=2])
    return {"samples":samples,"compute_apps":proc.stdout.strip(),"compute_ids":identities}


def numeric_median(rows,index):
    try: return statistics.median(float(row[index]) for row in rows)
    except (ValueError,IndexError): return None


def during(path, expected):
    rows=[r for r in csv.reader(path.read_text().splitlines(),skipinitialspace=True) if len(r)==13]
    if any(r[1]!=expected for r in rows): raise ValueError("identité GPU différente dans la télémétrie")
    return {"samples":len(rows), "median_util_gpu":numeric_median(rows,5),
            "median_temp_c":numeric_median(rows,7), "median_power_w":numeric_median(rows,8),
            "median_sm_mhz":numeric_median(rows,9), "median_mem_mhz":numeric_median(rows,10)}


def blocks(records):
    out={}
    for r in records:
        if not r.get("pass"): continue
        out.setdefault(r["block"],[]).append(r)
    summary={}
    for name,group in out.items():
        start=[numeric_median(r["pre"]["samples"],5) for r in group]
        end=[numeric_median(r["post"]["samples"],5) for r in group]
        temps=[numeric_median(r["pre"]["samples"],7) for r in group]
        clocks=[r["during"]["median_sm_mhz"] for r in group]
        ranges=lambda values: max(values)-min(values) if all(x is not None for x in values) else None
        apps={json.dumps(r["pre"]["compute_ids"]) for r in group}|{json.dumps(r["post"]["compute_ids"]) for r in group}
        summary[name]={"arms":len(group),"pre_gpu_util_range_pp":ranges(start),"post_gpu_util_range_pp":ranges(end),
                      "pre_temp_range_c":ranges(temps),"during_sm_mhz_range":ranges(clocks),
                      "compute_app_lists_equal":len(apps)==1,"background_homogeneous_diagnostic_only":
                      (ranges(start) is not None and ranges(start)<=10 and ranges(temps) is not None and ranges(temps)<=5 and len(apps)==1)}
        for backend in sorted({r["backend"] for r in group}):
            rows=[r for r in group if r["backend"]==backend]
            values=[t for r in rows for v in r["timing"]["samples_us_per_logical_op"].values() for t in v]
            summary[name][backend]={"n":len(values),"p50_us":perf_plan.percentile(values,.5),"p95_us":perf_plan.percentile(values,.95),
                                    "per_run_p50_us":[r["timing"]["p50_us"] for r in rows]}
    return summary


def execute(ctx,args):
    args.out.mkdir(exist_ok=False)
    args.scratch.mkdir(exist_ok=True)
    save(args.out/"plan.json",ctx)
    records=[]
    start=time.monotonic()
    with contextlib.ExitStack() as locks:
        for path in LOCKS:
            fd=locks.enter_context(path.open("r+"))
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            for i,step in enumerate(ctx["steps"]):
                if time.monotonic()-start>args.max_seconds: break
                rec={**step,"start_utc":stamp()}
                name=f"{i+1:02d}-{step['block']}-{step['backend']}"
                dest=args.out/name
                dest.mkdir()
                tmp=Path(tempfile.mkdtemp(prefix=name+"-",dir=args.scratch))
                cmd=list(step["command"]); cmd[step["output_index"]]=str(tmp)
                rec["command"]=cmd
                print(f"Diagnostic: {name}",flush=True)
                try:
                    rec["pre"]=background(ctx["device"])
                    with (dest/"telemetry.csv").open("w") as monout,(dest/"telemetry.stderr").open("w") as monerr:
                        monitor=subprocess.Popen(telemetry_cmd(loop=True),stdout=monout,stderr=monerr,text=True)
                        try: result=subprocess.run(cmd,capture_output=True,text=True,errors="replace",timeout=75)
                        finally:
                            monitor.terminate()
                            try: monitor.wait(timeout=3)
                            except subprocess.TimeoutExpired: monitor.kill();monitor.wait()
                    (dest/"stdout.txt").write_text(result.stdout); (dest/"stderr.txt").write_text(result.stderr)
                    rec["exit_code"]=result.returncode
                    rec["post"]=background(ctx["device"])
                    rec["during"]=during(dest/"telemetry.csv",ctx["device"])
                    devices=[l.split("\t")[1] for l in result.stdout.splitlines() if l.startswith("device\t")]
                    if result.returncode!=0 or not devices or any(n!=ctx["device"] for n in devices):
                        raise ValueError("lanceur ou identité GPU non conforme")
                    rec["oracle"]=perf_fixture.check(Path(ctx["fixture"]),tmp,step["op"])
                    if not rec["oracle"]["pass"]: raise ValueError("parité non conforme")
                    rec["output_sha256"]=perf_fixture.sha(tmp/f"{step['op']}.out.f32")
                    rec["timing"]=perf_plan.summarize(dest/"stdout.txt",step["op"],ctx["batch"],ctx["iterations"])
                    rec["pass"]=True
                except (OSError,ValueError,subprocess.SubprocessError) as e:
                    rec["pass"]=False; rec["error"]=f"{type(e).__name__}: {e}"; rec["retained_outputs"]=str(tmp)
                    if isinstance(e,subprocess.TimeoutExpired):
                        for label,value in (("stdout",e.stdout),("stderr",e.stderr)):
                            if isinstance(value,str): value=value.encode("utf-8",errors="replace")
                            (dest/f"timeout-{label}.txt").write_bytes(value or b"")
                rec["finish_utc"]=stamp()
                if rec["pass"]:
                    assert tmp.parent==args.scratch.resolve()
                    shutil.rmtree(tmp)
                save(dest/"receipt.json",rec); records.append(rec)
                if not rec["pass"]: break
                if rec["pre"]["compute_ids"]!=rec["post"]["compute_ids"]:
                    # Changement de tâche calcul externe : ne pas multiplier les répétitions sous un nouveau fond implicite.
                    rec["external_compute_change"]=True; save(dest/"receipt.json",rec); break
        finally:
            save(args.out/"summary.json",{"mode":ctx["mode"],"device":ctx["device"],"runs":len(records),
                                            "planned":len(ctx["steps"]),"all_quality_pass":all(r.get("pass") for r in records),
                                            "complete":len(records)==len(ctx["steps"]),"blocks":blocks(records),"records":records})
    return 0 if len(records)==len(ctx["steps"]) and all(r.get("pass") for r in records) else 1


def main():
    p=argparse.ArgumentParser()
    p.add_argument("plan",type=Path);p.add_argument("witness_pack",type=Path);p.add_argument("scratch",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--batch",type=int,default=4);p.add_argument("--iterations",type=int,default=8);p.add_argument("--rounds",type=int,default=1)
    p.add_argument("--wg",type=int,default=128);p.add_argument("--pix",type=int,default=2)
    p.add_argument("--max-seconds",type=int,default=180);p.add_argument("--execute",action="store_true")
    a=p.parse_args();a.scratch=a.scratch.resolve();a.out=a.out.resolve()
    assert a.out.parent==ROOT and 1<=a.batch<=16 and 1<=a.iterations<=32 and 1<=a.rounds<=2
    assert a.wg in (64,128) and a.pix in (1,2,4) and 30<=a.max_seconds<=600
    ctx=plan(a)
    if not a.execute: print(json.dumps(ctx,indent=2));return
    raise SystemExit(execute(ctx,a))


if __name__=="__main__":main()
