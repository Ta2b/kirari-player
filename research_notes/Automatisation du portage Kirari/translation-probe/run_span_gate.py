#!/usr/bin/env python3
"""One exact historical Slang qualification only; requires owner's explicit exclusive GPU reservation."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PRE=HERE/'span-preflight-public'
PACKAGE=ROOT/'build/lecteur-zml/slang-winograd-portes/paquet-sans-res'

def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def step(argv,log,timeout):
    with log.open('x') as f:
        p=subprocess.run(list(map(str,argv)),stdout=f,stderr=subprocess.STDOUT,timeout=timeout)
    if p.returncode: raise RuntimeError(f'exit {p.returncode}: {log}')

def main():
    assert len(sys.argv)==3 and sys.argv[1]=='--authorized-owner'
    out=Path(sys.argv[2]).resolve()
    assert out.parent==HERE and out.name.startswith('gpu-span-historical-gate-') and not out.exists()
    assert shutil.disk_usage(HERE).free >= 768*1024**2
    receipt=json.loads((PRE/'receipt.json').read_text())
    assert sha(receipt['artifact'])==receipt['artifact_sha256']
    gate_binary=Path(receipt['gate_binary']);slang_binary=Path(receipt['slang_binary'])
    assert receipt['cpu_verify_artifact_passed'] and sha(receipt['public_shader_archive'])==receipt['public_shader_archive_sha256']
    assert sha(gate_binary)==receipt['gate_binary_sha256'] and sha(slang_binary)==receipt['slang_binary_sha256']
    subprocess.run([gate_binary,'--verify-artifact-cpu',receipt['artifact']],check=True,timeout=20)
    assert sha(PACKAGE/'SHA256SUMS')==receipt['package_sha256']
    subprocess.run(['sha256sum','-c','SHA256SUMS','--quiet'],cwd=PACKAGE,check=True,timeout=15)
    locks=[Path('/run/user/1000/kirari-banc-zml-1000.lock'),ROOT/'build/chantier-nvidia/rtx.lock']
    fd=[]
    try:
        for lock in locks:
            f=lock.open('a');fd.append(f);fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir()
        telemetry=['nvidia-smi','--query-gpu=name,uuid,driver_version,temperature.gpu,power.draw,clocks.sm,utilization.gpu,memory.used','--format=csv']
        step(telemetry,out/'gpu-before.csv',10)
        # gate-export needs a new directory, created by itself. Reuse its files only on success.
        gate=out/'oracle-gate'
        try:
            step([gate_binary,'--authorized-owner',receipt['artifact'],gate],out/'gate-export.log',75)
            for name in ('gate-input.f16','gate-twin.f32'):
                (gate/name).rename(out/name)
            step([slang_binary,'--authorized-owner',PACKAGE,out/'gate-input.f16',out/'gate-candidate.f16'],out/'slang-quality.log',40)
        finally:
            step(telemetry,out/'gpu-after.csv',10)
    finally:
        for f in reversed(fd): f.close()
    step([sys.executable,HERE/'validate_span_gate.py',out],out/'validate.log',25)

if __name__=='__main__':main()
