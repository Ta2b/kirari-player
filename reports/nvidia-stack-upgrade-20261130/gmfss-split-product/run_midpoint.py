#!/usr/bin/env python3
"""A,C→B : deux vraies paires, cache seul de chaque runtime, même fusion produit, puis CPU indépendant."""
import argparse
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import tempfile

import audit_fullcold_gmflow as audit
import midpoint_cpu as cpu
import reader_full_reviewed_warm as reviewed
import reader_candidate as base
split=audit.split
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import run_gmfss_canaries as prior

PROBE=HERE/"midpoint_probe115"
PROBE_SHA="4e16ef3b334b86f673d9af4f99809099812c8bfb7f6403935d976ebc048269ac"
SPLAT=HERE/"midpoint_ref_splat"
SPLAT_SHA="76332e52204cf5354618f69a905b0b348caa1bae1a5b1b128498beff2c526c7d"
MODULE115=base.RELINK/"src/gpu/cuda/backend/kirari_backend_tensorrt.so"
OLD_HINTS=Path("/tmp/kirari-gmfss-conv-cache-final-20261129/profil/.cache/kirari/engines")
IMAGES={"real13":split.CAMPAIGN/"lot3-gmflow-m3.AEiSBV/triplet","real18":HERE/"midpoint-triplet18"}
PTS={"real13":[542,584,626],"real18":[751,792,834]}
FRAMES={"real13":["7127c38f38665cf25702e922eb03823ad580cdfdec586d97cbb70f2a7d1798ea",
                   "41cadd4b2b7fea303d7ab7d76892c5411ec07e18f61f17525cfeb20598ca600a",
                   "b823cb6b1ed7d092decc95f238c1ba197a40714d6ddbde83b207e3bc2f870098"],
        "real18":split.SECOND_FRAME_SHAS}


def fixtures():
    out={}
    for name,path in IMAGES.items():
        row=cpu.triplet(path,int(name[4:]));assert row["pts"]==PTS[name]
        assert [x["sha256"] for x in row["frames"]]==FRAMES[name]
        out[name]=row
    return out


def bound(cpu_only=False):
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    resource.setrlimit(resource.RLIMIT_FSIZE,(192*2**20,192*2**20))
    if cpu_only: resource.setrlimit(resource.RLIMIT_AS,(9*2**30,9*2**30))


def invoke(out,label,cmd,*,runtime=None,deadline=120,env=None):
    assert not (out/(label+".log")).exists()
    cmd=list(map(str,cmd));cpu.save(out/(label+".argv.json"),cmd)
    runenv=dict(os.environ if env is None else env)
    for key in list(runenv):
        if key.startswith("KIRARI_AB_") or key in ("LD_PRELOAD","LD_DEBUG","LD_DEBUG_OUTPUT","LD_AUDIT"):
            runenv.pop(key,None)
    runenv["PYTHONDONTWRITEBYTECODE"]="1"
    if runtime:
        runenv.update(LD_LIBRARY_PATH=f"{prior.RUNTIME[runtime]}:{prior.CUDART.parent}",LD_DEBUG="libs",
                      LD_DEBUG_OUTPUT=str(out/(label+".loader")),CUDA_VISIBLE_DEVICES="0",CUDA_CACHE_DISABLE="1")
    else:
        runenv["CUDA_VISIBLE_DEVICES"]=""
    with (out/(label+".log")).open("xb") as log:
        try: rc=subprocess.run(cmd,env=runenv,stdout=log,stderr=subprocess.STDOUT,timeout=deadline,
                               preexec_fn=lambda:bound(runtime is None)).returncode
        except subprocess.TimeoutExpired: rc=124
    (out/(label+".exit")).write_text(str(rc)+"\n")
    if rc!=0: raise RuntimeError(f"{label} exit {rc}; preuves conservées")
    if runtime:
        expected=prior.CAPTURE_RPATH if runtime=="113" else prior.RUNTIME[runtime]/"libnvinfer.so.11"
        loaded=[Path(line.split("calling init:",1)[1].strip()) for p in out.glob(label+".loader.*")
                for line in p.read_text(errors="replace").splitlines() if "calling init:" in line and line.rstrip().endswith("/libnvinfer.so.11")]
        assert loaded and all(p==expected for p in loaded),(label,loaded)


def clone_plans(source,dest,names):
    dest.mkdir()
    for name in names:
        for leaf in (name,name+".sha256"):
            shutil.copyfile(source/leaf,dest/leaf)
    for file in source.glob("gmfss-mix-*"):
        if file.suffix in (".formes",".verdict") and file.is_file() and not file.is_symlink():
            shutil.copyfile(file,dest/file.name)


def attested_payload(path):
    row={}
    for label,folder,shapes in (("pair",path/"pair",cpu.PAIR_SHAPES),("fusion",path,cpu.FUSION_SHAPES)):
        row[label]={}
        for name,shape in shapes.items():
            f=folder/(name+".f16");data=cpu.load(f,shape,"<f2")
            row[label][name]={"sha256":cpu.sha(f),"shape":list(shape),"min":float(data.min()),"max":float(data.max())}
    return row


def gpu(out,allow_graphics):
    assert out.is_relative_to(split.UP) and not out.exists()
    triplets=fixtures()
    split.attest(PROBE,PROBE_SHA);split.attest(MODULE115,base.MODULE_SHA);split.attest(prior.MODULE,prior.FIXED[prior.MODULE])
    split.attest(prior.PAIR,prior.FIXED[prior.PAIR]);split.runtime_identity()
    legacy=json.loads((prior.LEGACY/"stage-proof.json").read_text());old_trt=legacy["vendor"]["libnvinfer.so.11"]["sha256"]
    split.attest(prior.CAPTURE_RPATH,old_trt)
    current=Path((reviewed.PRIOR/"ram-profile.txt").read_text().strip())/"profil/.cache/kirari"
    expected=json.loads((reviewed.PRIOR/"warm.result.json").read_text())["cache_after"]
    assert json.loads(json.dumps(base.cache_identity(current/"engines")))==expected
    pair115=list((current/"modeles").glob("*.gmfsspair"));fusion115=list((current/"modeles").glob("*.gmfssfused"))
    assert len(pair115)==len(fusion115)==1
    split.attest(pair115[0],prior.FIXED[prior.PAIR])
    # Source de la fusion statique exacte, l'IFNet 03ef est attesté dans expected.
    split.attest(cpu.FUSION,cpu.FUSION_SHA)
    fusion_digest=cpu.sha(fusion115[0])
    old_plans=prior.read_shas(split.CAMPAIGN/"gmfss-reuse-abba-20261129/plans.sha256")
    old_names=[p.name for p in old_plans if p!=prior.REFERENCE]
    for p,digest in old_plans.items():
        if p!=prior.REFERENCE: split.attest(p,digest)
    assert shutil.disk_usage("/dev/shm").free>5*2**30,"RAM tmpfs nécessaire à deux captures, pas de disque"
    out.mkdir()
    ram=Path(tempfile.mkdtemp(prefix="kirari-gmfss-midpoint-",dir="/dev/shm"))
    (out/"ram.txt").write_text(str(ram)+"\n")
    old_cache,new_cache=ram/"cache113",ram/"cache115"
    clone_plans(prior.PRIOR/"cache",old_cache,old_names)
    clone_plans(current/"engines",new_cache,expected)
    for hint in OLD_HINTS.glob("gmfss-mix-*"):
        if hint.suffix in (".formes",".verdict") and hint.is_file() and not hint.is_symlink():
            dest=old_cache/hint.name
            if not dest.exists():shutil.copyfile(hint,dest)
    before_old=base.cache_identity(old_cache);before_new=base.cache_identity(new_cache)
    assert set(before_old)==set(old_names) and json.loads(json.dumps(before_new))==expected
    env={**os.environ,"HOME":str(ram),"XDG_CACHE_HOME":str(ram)}
    cpu.save(out/"identity.json",{"probe":PROBE_SHA,"module113":prior.FIXED[prior.MODULE],"module115":base.MODULE_SHA,
        "pair_manifest":prior.FIXED[prior.PAIR],"fusion_manifest":fusion_digest,"plans113":before_old,
        "plans115":before_new,"triplets":triplets,"scope":"captures numériques, aucune modification des gardes M3"})
    snapshot=audit.functional_graphics_snapshot if allow_graphics else split.require_graphics_diagnostic
    with split.gpu_lock(quiet=False):
        cpu.save(out/"graphics-before.json",snapshot())
        for name,images in IMAGES.items():
            case=ram/name;case.mkdir();log=out/name;log.mkdir()
            instant=repr(triplets[name]["t"])
            for route,module,cache,manifest in (("113",prior.MODULE,old_cache,prior.PAIR),("115",MODULE115,new_cache,pair115[0])):
                dst=case/(route+"-payload")
                invoke(log,"capture-"+route,[PROBE,"pair",module,cache,manifest,prior.FIXED[prior.PAIR],
                    images/"A.f16",images/"C.f16",instant,dst],runtime=route,deadline=90,env=env)
                payload=attested_payload(dst)
                assert cpu.load(dst/"time.f16",(1,1,1,1),"<f2").item()==cpu.np.float16(float(instant)).item()
                cpu.save(log/("payload-"+route+".json"),payload)
                invoke(log,"fusion-"+route,[PROBE,"fusion",MODULE115,new_cache,fusion115[0],fusion_digest,dst,
                    case/(route+"-gpu")],runtime="115",deadline=45,env=env)
                f=case/(route+"-gpu")/"out.f16";arr=cpu.load(f,cpu.OUT,"<f2");assert arr.min()>=0 and arr.max()<=1
                cpu.save(log/("image-"+route+".json"),{"sha256":cpu.sha(f),"shape":list(cpu.OUT)})
        assert base.cache_identity(old_cache)==before_old and base.cache_identity(new_cache)==before_new
        assert json.loads(json.dumps(base.cache_identity(current/"engines")))==expected
        cpu.save(out/"graphics-after.json",snapshot())
    cpu.save(out/"gpu.result.json",{"plans_unchanged":True,"triplets":list(IMAGES),"same_fusion":"03ef8385e64178f1129a19a2591089306fc8d539cde055f18c40d1e8fbf6804d"})


def cpu_phase(out):
    ram=Path((out/"ram.txt").read_text().strip());assert ram.parent==Path("/dev/shm") and ram.name.startswith("kirari-gmfss-midpoint-")
    assert json.loads((out/"gpu.result.json").read_text())["plans_unchanged"]
    split.attest(SPLAT,SPLAT_SHA)
    fixtures()
    env=dict(os.environ)
    env["PYTHONPATH"]=os.pathsep.join(["/home/ta2b/.cache/uv/archive-v0/"+x for x in
        ("fGsD5C5jyYi8kFme","l_3Pi4cCA7cfr3jC","21e5rICDFvujBkeT","aCUETtV4OWgqFov3")])
    for name,images in IMAGES.items():
        case=ram/name;log=out/name
        for route in ("113","115"):
            invoke(log,"ort-fusion-"+route,[sys.executable,HERE/"midpoint_cpu.py","fusion",case/(route+"-payload"),
                   case/(route+"-fusion-oracle"),"--dtype","<f2"],deadline=90,env=env)
            shutil.copyfile(case/(route+"-fusion-oracle")/"oracle.json",log/(route+"-fusion-oracle.json"))
        paths={role:case/role/("out.f16" if role.endswith("-gpu") else "out.f32") for role in
               ("113-gpu","115-gpu","113-fusion-oracle","115-fusion-oracle")}
        cpu.compare(images,paths,log/"comparison-fusion-only")
        # F32 paire et softsplat CPU ne partagent aucun flot du runtime.
        instant=repr(fixtures()[name]["t"])
        # Scratch en RAM, nettoyage automatique des intermédiaires sur sortie. Les résultats/commandes
        # et le code de refus éventuel sont sur disque; seulement les tenseurs de travail sont éphémères.
        try:
            with tempfile.TemporaryDirectory(dir=case,prefix="cpu-full-oracle-") as temp:
                scratch=Path(temp)
                invoke(log,"ort-pair",[sys.executable,HERE/"midpoint_cpu.py","pair",images,scratch/"pair-oracle"],deadline=180,env=env)
                shutil.copyfile(scratch/"pair-oracle"/"oracle.json",log/"pair-oracle.json")
                invoke(log,"ref-splat",[SPLAT,scratch/"pair-oracle",scratch/"splats-oracle",instant],deadline=180,env=env)
                invoke(log,"ort-full-fusion",[sys.executable,HERE/"midpoint_cpu.py","fusion",scratch/"splats-oracle",
                       case/"oracle-pair-fusion","--dtype","<f4"],deadline=90,env=env)
                shutil.copyfile(case/"oracle-pair-fusion"/"oracle.json",log/"oracle-pair-fusion.json")
            paths["oracle-pair-fusion"]=case/"oracle-pair-fusion"/"out.f32"
            cpu.compare(images,paths,log/"comparison")
        except (RuntimeError, OSError) as e:
            cpu.save(log/"full-oracle-refused.json",{"reason":str(e),"fusion-only-comparison-retained":True})


def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True)
    p.add_argument("--gpu-local-authorized",action="store_true");p.add_argument("--cpu",action="store_true")
    p.add_argument("--allow-graphics-load",action="store_true")
    a=p.parse_args();assert a.cpu!=a.gpu_local_authorized
    if a.gpu_local_authorized: gpu(a.out.resolve(),a.allow_graphics_load)
    else: cpu_phase(a.out.resolve())

if __name__=="__main__":main()
