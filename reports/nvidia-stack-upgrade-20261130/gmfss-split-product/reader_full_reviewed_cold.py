#!/usr/bin/env python3
"""Rejouer uniquement le froid IFNet après revue; deux plans paire exacts, isolés en RAM."""
import argparse
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import reader_full_reviewed_warm as reviewed
import reader_candidate as base


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--local-authorized",required=True,action="store_true")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    out=a.out.resolve()
    assert out.is_relative_to(base.UP) and not out.exists() and base.SOURCE.is_file()
    out.mkdir()
    prior=Path((reviewed.PRIOR/"ram-profile.txt").read_text().strip()).resolve()
    assert prior.parent==Path("/dev/shm") and prior.name.startswith("kirari-gmfss-fullf32-fullcold-")
    expected=json.loads((reviewed.PRIOR/"warm.result.json").read_text())["cache_after"]
    source=Path(base.player_environment(prior)["XDG_CACHE_HOME"])/"kirari/engines"
    assert json.loads(json.dumps(base.cache_identity(source)))==expected
    assert shutil.disk_usage("/dev/shm").free >= 2*1024**3
    ram=Path(tempfile.mkdtemp(prefix="kirari-gmfss-fullf32-reviewed-cold-",dir="/dev/shm"))
    (out/"ram-profile.txt").write_text(str(ram)+"\n")
    env=base.player_environment(ram)
    env["LD_LIBRARY_PATH"]=str(base.RUNTIME)
    env.pop("LD_PRELOAD",None)
    cache=Path(env["XDG_CACHE_HOME"])/"kirari/engines"
    cache.mkdir(parents=True)
    for name in base.PAIRS:
        for leaf in (name,name+".sha256"):
            shutil.copyfile(source/leaf,cache/leaf)
    assert json.loads(json.dumps(base.cache_identity(cache)))=={k:expected[k] for k in base.PAIRS}
    assert len(list(cache.iterdir())) == 4 and not (cache.parent/"modeles").exists()
    binary=base.stage(out,"cold",True)
    base.FULL_COLD=False
    base.FOLDED_TAIL_SETTING=True
    with base.essai_exclusif(), (base.UP.parent/"rtx.lock").open("rb") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for name in ("kirari","trtexec","nvcc"):
            assert subprocess.run(["pgrep","-x",name],stdout=subprocess.DEVNULL).returncode==1
        after=base.play(out,"cold",cache,env,binary,False)
    assert set(after)==set(expected) and json.loads(json.dumps(base.cache_identity(source)))==expected
    print("Nouveau plan, paires inchangées; RAM",ram, flush=True)


if __name__=="__main__": main()
