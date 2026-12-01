#!/usr/bin/env python3
"""Premier démarrage entièrement vierge IFNet full-f32 + GridNet, puis chaud sans constructeur."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import tempfile
import reader_nonconv_fullcold as fullcold
import reader_candidate as base

base.RELINK=base.UP/"gmfss-full-f32-product-relink"
base.MODULE_SHA="77cc92cbf497af3c06580437aac1ce10898534256815ffeecf72cc4fbc227410"
base.PLAYER_SHA="3c0af35bc2ca930301cbc7cc9f553457ad10580ec37fa899d254cdb8b726154d"
base.REQUIRE_LADDER=True
base.FULL_COLD=True

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--local-authorized",required=True,action="store_true")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    out=a.out.resolve()
    assert out.is_relative_to(base.UP) and not out.exists() and base.SOURCE.is_file()
    out.mkdir()
    ram=Path(tempfile.mkdtemp(prefix="kirari-gmfss-fullf32-fullcold-",dir="/dev/shm"))
    (out/"ram-profile.txt").write_text(str(ram)+"\n")
    env=base.player_environment(ram)
    env["LD_LIBRARY_PATH"]=str(base.RUNTIME)
    env.pop("LD_PRELOAD",None)
    cache=Path(env["XDG_CACHE_HOME"])/"kirari/engines"
    cache.mkdir(parents=True)
    assert not base.cache_identity(cache) and not any(cache.iterdir()) and not (cache.parent/"modeles").exists()
    cold=base.stage(out,"cold",True)
    warm=base.stage(out,"warm",False)
    base.player_run=fullcold.run
    with base.essai_exclusif(), (base.UP.parent/"rtx.lock").open("rb") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for name in ("kirari","trtexec","nvcc"):
            assert subprocess.run(["pgrep","-x",name],stdout=subprocess.DEVNULL).returncode==1
        base.play(out,"cold",cache,env,cold,False)
        base.play(out,"warm",cache,env,warm,True)
    a,b=(json.loads((out/(phase+".result.json")).read_text()) for phase in ("cold","warm"))
    stable=a["gmfss_grid_recipe"]==b["gmfss_grid_recipe"] and a["cache_after"]==b["cache_after"]
    (out/"fullcold.result.json").write_text(json.dumps({"cold":a["gmfss_grid_recipe"],"warm":b["gmfss_grid_recipe"],
          "same_route_and_plans":stable,"ram_profile":str(ram)},indent=2)+"\n")
    assert stable,"route/plan non reproductibles après reprise"

if __name__=="__main__": main()
