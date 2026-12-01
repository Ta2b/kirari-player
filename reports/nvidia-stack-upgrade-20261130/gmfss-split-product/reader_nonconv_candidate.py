#!/usr/bin/env python3
"""Vrai froid nonconv-f32 puis cache seul, sans reroll ; arrêt dès un refus du split."""
import os
import signal
import subprocess
import time
from pathlib import Path
import reader_candidate as base

base.RELINK = base.UP / "gmfss-nonconv-product-relink"
base.MODULE_SHA = "b3e11309a311f3d18a89319fed871c5af511717e51ed12e5567a2b7f5efb1a9a"
base.PLAYER_SHA = "9e6a5ce8bf351c754af3923bce110493b2e46c18272ee2fbbbdf5e6ce7a5cfdd"


def run(argv, log, timeout, env):
    # Même player_run, mais un split rouge ne justifie pas de construire RIFE pendant ce banc.
    deadline = time.monotonic() + timeout
    refusal = None
    watch = Path(env["XDG_CACHE_HOME"]) / "kirari/present-stall.txt"
    original = watch.stat().st_mtime_ns if watch.exists() else None
    with log.open("wb") as stream, subprocess.Popen(argv, stdout=stream, stderr=subprocess.STDOUT,
                                                    env=env, start_new_session=True) as proc:
        while True:
            try:
                status = proc.wait(timeout=0.5)
                break
            except subprocess.TimeoutExpired:
                lines = log.read_text(errors="replace").splitlines()
                red = [s for s in lines if "GMFSS séparé refusé" in s or "GMFSS union refusé" in s or
                       (base.REQUIRE_COMBO14 and "combo14 non admis" in s)]
                stalled = watch.exists() and watch.stat().st_mtime_ns != original
                if red or stalled or time.monotonic() > deadline:
                    refusal = red[-1] if red else ("blocage présentation" if stalled else "délai dépassé")
                    # Seulement notre groupe lecteur créé ci-dessus ; fermeture normale annule son constructeur.
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        status = proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        status = proc.wait(timeout=5)
                    break
    if refusal is not None:
        with log.with_suffix(".refused.txt").open("x") as note:
            note.write(refusal + "\n")
        raise RuntimeError(refusal)
    if status != 0:
        raise RuntimeError(f"lecteur exit {status}, voir {log}")


base.player_run = run
if __name__ == "__main__":
    base.main()
