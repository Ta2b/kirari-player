#!/usr/bin/env python3
"""Premier démarrage GMFSS entièrement vierge, stockage des caches exclusivement tmpfs."""
import argparse
import fcntl
from pathlib import Path
import subprocess
import tempfile
import reader_nonconv_candidate as nonconv
import reader_candidate as base


def run(argv, log, timeout, env):
    # Phase paire + phase fusion ; borne explicite 12 min, pas de repli long.
    return nonconv.run(argv, log, 720, env)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-authorized", required=True, action="store_true")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    assert out.is_relative_to(base.UP) and not out.exists() and base.SOURCE.is_file()
    out.mkdir()
    private_ram = Path(tempfile.mkdtemp(prefix="kirari-gmfss-nonconv-fullcold-", dir="/dev/shm"))
    (out / "ram-profile.txt").write_text(str(private_ram) + "\n")
    env = base.player_environment(private_ram)
    env["LD_LIBRARY_PATH"] = str(base.RUNTIME)
    env.pop("LD_PRELOAD", None)
    cache = Path(env["XDG_CACHE_HOME"]) / "kirari/engines"
    cache.mkdir(parents=True)
    assert not base.cache_identity(cache) and not any(cache.iterdir())
    assert not (cache.parent / "modeles").exists()
    cold = base.stage(out, "cold", True)
    base.FULL_COLD = True
    base.player_run = run
    with base.essai_exclusif(), (base.UP.parent / "rtx.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name in ("kirari", "trtexec", "nvcc"):
            assert subprocess.run(["pgrep", "-x", name], stdout=subprocess.DEVNULL).returncode == 1
        base.play(out, "cold", cache, env, cold, False)
    print("Cache vierge construit dans", private_ram, "; conserver jusqu'à décision de qualification.", flush=True)


if __name__ == "__main__":
    main()
