"""Compare les trois moteurs dans le lecteur sur le même affichage SDR et les mêmes exports FFV1."""
import argparse
import hashlib
from itertools import combinations
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import tomllib

sys.path.insert(0,str(Path(__file__).resolve().parents[2] / "zml"))
from lecture import compare_frames, configuration, frames, player_environment, presentation, run
from serie import essai_exclusif


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def passage(args, scratch, engine, tag, duration, source, export=None):
    out = args.out / tag
    settings = scratch / f"reglages-{engine}"
    if not settings.exists():
        configuration(settings,"zml" if engine in args.paquets else engine)
    binary = args.binaires[engine]
    argv = [str(binary),"play",str(source),"--debug","--mute","--sdr","--no-resume","--rife=0",
            "--no-scene-map","--no-span-reuse","--no-span-tiles","--no-span-native",
            "--present=open" if export else "--present=auto","--work-height=1080","--window=1600x900",
            f"--seconds={duration}",f"--data-dir={settings}",f"--model={args.modele}",
            f"--bench-out={out}.toml",f"--stats={out}.tsv"]
    if export:
        argv.append(f"--keys=0.5:export-lossless={export}")
    env = player_environment(scratch)
    with essai_exclusif():
        run(argv,Path(f"{out}.log"),args.timeout,env)
    log = Path(f"{out}.log").read_text(errors="replace")
    stats = tomllib.loads(Path(f"{out}.toml").read_text())
    if (stats["work_height"] != 1080 or stats["span_variant"] != "FP16" or
        "4070 Ti" not in stats["gpu"] or f" · {engine} · 1920x1080 → 3840x2160" not in log):
        raise RuntimeError(f"moteur/GPU/forme inattendus pour {tag}")
    if engine in (*args.paquets,"zml"):
        counts = re.findall(r"interop · "+engine+r" [^\n]* pour (\d+)/(\d+) passes", log)
        if not counts or any(a != b or a=="0" for a,b in counts):
            raise RuntimeError(f"interop GPU manquante pour {tag}")
    if engine in args.paquets:
        plan_rows = (binary.parent / "paquet" / "plan.tsv").read_text().splitlines()
        launches = sum(line.startswith("launch\t") for line in plan_rows)
        kernels = sum(line.startswith("kernel\t") for line in plan_rows)
        name, kind = ("Triton", "CUBIN") if engine == "triton" else ("Slang", "SPIR-V")
        marqueur = f"{name} SPAN direct : {launches} lancements, {kernels} {kind}, paquet {args.paquets[engine]}"
        if engine == "slang":
            marqueur += ", X/Y Vulkan sans copie"
        if marqueur not in log:
            raise RuntimeError(f"paquet {engine} attendu absent")
    if export:
        if not any("export : " in line and "FFV1" in line and f" · {engine} · " in line for line in log.splitlines()):
            raise RuntimeError(f"export {engine} absent")
        return {}
    if tag.startswith("chauffe"):
        return {}
    screen = presentation(out)
    stage, = [s for s in stats["gpu_stage"] if s["name"]=="rôle agrandissement" and s["count"]]
    return {"moteur":engine,"passage":tag,"mesures_gpu":stage["count"],"mediane_ms":stage["median_ms"],
            "p95_ms":stage["p95_ms"],"neuves_s":screen["fresh_fps"],"datees_s":screen["visible_fps"],
            "nombre_retours":screen["feedback"],"neuves":stats["new_frames"],"manquees":stats["missing"]}


def comparer_exports(args,scratch,result):
    clip = scratch/"source-qualite.mkv"
    with essai_exclusif():
        run([args.ffmpeg,"-nostdin","-loglevel","error","-i",str(args.source),"-t",str(args.quality_seconds),
             "-map","0:v:0","-an","-sn","-c:v","ffv1",str(clip)],args.out/"source-qualite.log",args.timeout)
    exports = {}
    for engine in args.moteurs:
        exports[engine] = scratch/f"qualite-{engine}.mkv"
        passage(args,scratch,engine,"export-"+engine,1,clip,exports[engine])
    with essai_exclusif():
        fmt, times = frames(args,exports["triton"])
        if (fmt["width"],fmt["height"]) != (3840,2160) or not re.fullmatch(r"(?:yuv\w*|gbrp)10(?:le|be)",fmt["pix_fmt"]):
            raise ValueError(f"Sortie FFV1 3840×2160 10 bits attendue, obtenu {fmt}")
        if any(frames(args, p)!=(fmt,times) for p in exports.values()):
            raise ValueError("Formats ou PTS différents")
        count = len(times)
        source_count = len(frames(args,clip)[1])
        if source_count != count:
            raise ValueError(f"{count}/{source_count} images alignées avec la source")
        scores = {f"{a}-{b}":compare_frames(args,exports[a],exports[b],count,f"{a}-{b}")
                  for a,b in (combinations(reversed(args.moteurs),2) if args.slang else (("triton","zml"),("triton","vulkan"),("vulkan","zml")))}
        result["qualite"] = {
            "images":count,"format":fmt,
            "psnr_min_db":{k:(s if math.isfinite(s) else None) for k,s in scores.items()},
            "pixels_identiques":[k for k,s in scores.items() if s == math.inf],
            "sha_exports":{k:sha(p) for k,p in exports.items()},
        }
        (args.out/"pts.json").write_text(json.dumps(times))
        if args.slang and min(scores.values()) < 50:
            raise ValueError(f"Une image du comparatif Slang passe sous 50 dB : {scores}")
    if args.conserver:
        args.conserver.mkdir(parents=True,exist_ok=True)
        for path in [clip,*exports.values()]:
            shutil.copyfile(path,args.conserver/path.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("stock","clone","source","modele","out","temp"):
        p.add_argument("--"+key, type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--slang",type=lambda s:Path(s).resolve(),help="Comparer Slang, Triton et ZML")
    p.add_argument("--seconds",type=int,default=15)
    p.add_argument("--quality-seconds",type=float,default=1.5)
    p.add_argument("--timeout",type=int,default=240)
    p.add_argument("--ffmpeg",default="ffmpeg")
    p.add_argument("--ffprobe",default="ffprobe")
    p.add_argument("--conserver",type=Path)
    p.add_argument("--smoke",action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    args.moteurs=("zml","triton","slang") if args.slang else ("vulkan","zml","triton")
    args.binaires={"triton":args.clone,"vulkan":args.stock,"zml":args.stock}
    args.paquets={"triton":sha(args.clone.parent/"paquet/SHA256SUMS")}
    if args.slang:
        args.binaires["slang"]=args.slang
        args.paquets["slang"]=sha(args.slang.parent/"paquet/SHA256SUMS")
    args.package_sha=args.paquets["triton"]
    result={"source_sha":sha(args.source),"modele_sha":sha(args.modele),"paquet_sha":args.package_sha,
            "lecteurs_sha":{b:sha(getattr(args,b)) for b in ("stock","clone")},"passes":[]}
    if args.slang:
        result["lecteurs_sha"]["slang"]=sha(args.slang)
        result["paquets_sha"]=args.paquets
        result["modules_sha"]={engine:sha(args.binaires[engine].parent/"kirari_backend_zml.so")
                               for engine in args.moteurs}
    if len(set(result["lecteurs_sha"].values())) != 1:
        raise ValueError("lecteurs différents")
    def save():
        (args.out/"rapport.json").write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    with tempfile.TemporaryDirectory(dir=args.temp,prefix="kirari-triton-") as work:
        scratch=Path(work)
        for engine in ((args.moteurs[-1],) if args.smoke else reversed(args.moteurs)):
            passage(args,scratch,engine,"chauffe-"+engine,3,args.source)
        if not args.smoke:
            for i,engine in enumerate((*args.moteurs,*reversed(args.moteurs)),1):
                result["passes"].append(passage(args,scratch,engine,f"{i}-{engine}",args.seconds,args.source))
                save()
            comparer_exports(args,scratch,result)
        save()
