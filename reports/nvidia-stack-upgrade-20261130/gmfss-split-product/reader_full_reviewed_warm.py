#!/usr/bin/env python3
"""Requalifier le module après revue sur les trois plans fullcold EXACTS, sans constructeur."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import reader_nonconv_candidate
import reader_candidate as base

base.RELINK=base.UP/"gmfss-full-f32-reviewed-relink-v2"
base.MODULE_SHA="17cbb3d43b1b7271581b996014999b0818d2a6fd07815d759c8b67d0e3218d0f"
base.PLAYER_SHA="3c0af35bc2ca930301cbc7cc9f553457ad10580ec37fa899d254cdb8b726154d"
base.REQUIRE_LADDER=True
PRIOR=base.UP/"gmfss-full-f32-fullcold-v1"

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--local-authorized",required=True,action="store_true")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    out=a.out.resolve()
    assert out.is_relative_to(base.UP) and not out.exists()
    out.mkdir()
    ram=Path((PRIOR/"ram-profile.txt").read_text().strip()).resolve()
    assert ram.parent==Path("/dev/shm") and ram.name.startswith("kirari-gmfss-fullf32-fullcold-")
    expected=json.loads((PRIOR/"warm.result.json").read_text())["cache_after"]
    env=base.player_environment(ram)
    env["LD_LIBRARY_PATH"]=str(base.RUNTIME)
    env.pop("LD_PRELOAD",None)
    cache=Path(env["XDG_CACHE_HOME"])/"kirari/engines"
    assert json.loads(json.dumps(base.cache_identity(cache)))==expected
    binary=base.stage(out,"warm",False)
    observed={}
    with base.essai_exclusif(), (base.UP.parent/"rtx.lock").open("rb") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for name in ("kirari","trtexec","nvcc"):
            assert subprocess.run(["pgrep","-x",name],stdout=subprocess.DEVNULL).returncode==1
        for phase,folded,wanted in (("default",True,"combo14"),("folded-off",False,"mixte")):
            base.FOLDED_TAIL_SETTING=folded
            after=base.play(out,phase,cache,env,binary,True)
            row=json.loads((out/(phase+".result.json")).read_text())
            assert row["gmfss_grid_recipe"]==wanted and json.loads(json.dumps(after))==expected
            observed[phase]=row["gmfss_grid_recipe"]
    (out/"reviewed.result.json").write_text(json.dumps({"recipes":observed,"plans_unchanged":True},indent=2)+"\n")

if __name__=="__main__": main()
