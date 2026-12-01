#!/usr/bin/env python3
"""Froid fusion puis cache seul de la cascade, profil RAM, paire seule semée."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import tempfile
import reader_nonconv_candidate
import reader_candidate as base

base.RELINK = base.UP / "gmfss-grid-ladder-product-relink-v2"
base.MODULE_SHA = "c943d9f00a26c5f037bca1145f0b56cb1964ffddcd754eea8a7718a3687af670"
base.PLAYER_SHA = "9e6a5ce8bf351c754af3923bce110493b2e46c18272ee2fbbbdf5e6ce7a5cfdd"
base.REQUIRE_LADDER = True


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--local-authorized",required=True,action="store_true")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    out=a.out.resolve()
    assert out.is_relative_to(base.UP) and not out.exists() and base.SOURCE.is_file()
    out.mkdir()
    ram=Path(tempfile.mkdtemp(prefix="kirari-gmfss-ladder-reader-",dir="/dev/shm"))
    (out/"ram-profile.txt").write_text(str(ram)+"\n")
    env=base.player_environment(ram)
    env["LD_LIBRARY_PATH"]=str(base.RUNTIME)
    env.pop("LD_PRELOAD",None)
    cache=Path(env["XDG_CACHE_HOME"])/"kirari/engines"
    cache.mkdir(parents=True)
    base.seed_pairs(cache,reflink=False)
    cold=base.stage(out,"cold",True)
    warm=base.stage(out,"warm",False)
    with base.essai_exclusif(), (base.UP.parent/"rtx.lock").open("rb") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for name in ("kirari","trtexec","nvcc"):
            assert subprocess.run(["pgrep","-x",name],stdout=subprocess.DEVNULL).returncode==1
        base.play(out,"cold",cache,env,cold,False)
        base.play(out,"warm",cache,env,warm,True)
    a,b=(json.loads((out/(phase+".result.json")).read_text()) for phase in ("cold","warm"))
    route_stable=a["gmfss_grid_recipe"]==b["gmfss_grid_recipe"]
    (out/"ladder.result.json").write_text(json.dumps({"cold":a["gmfss_grid_recipe"],"warm":b["gmfss_grid_recipe"],
        "route_stable":route_stable,"ram_profile":str(ram)},indent=2)+"\n")
    assert route_stable, "route de la cascade non reproductible après reprise"

if __name__=="__main__":
    main()
