#!/usr/bin/env python3
"""One fixed accumulation candidate after historical red; no timing, no rebuild."""

import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from run_span_gate import HERE, ROOT, sha, step

PACKAGE=HERE/'acc32-package'
HISTORY=HERE/'gpu-span-historical-gate-public-20261130'

def main():
    assert len(sys.argv)==3 and sys.argv[1]=='--authorized-owner'
    out=Path(sys.argv[2]).resolve()
    assert out.parent==HERE and out.name=='gpu-span-acc32-gate-20261130' and not out.exists()
    assert shutil.disk_usage(HERE).free >= 256*1024**2
    new=json.loads((HERE/'acc32-package-receipt.json').read_text())
    old=json.loads((HISTORY/'slang-gate.json').read_text())
    public=json.loads((HERE/'span-preflight-public/receipt.json').read_text())
    binary=Path(public['slang_binary']);assert sha(binary)==public['slang_binary_sha256']
    assert new['guard_db']==old['threshold_db']==75.5711 and old['strict_pass'] is False
    assert old['candidate_db']<new['guard_db'] and new['validated_shader_count']==6
    assert sha(PACKAGE/'SHA256SUMS')==new['package_sha256'] and sha(PACKAGE/'plan.tsv')==new['unchanged_plan_sha256']
    subprocess.run(['sha256sum','-c','SHA256SUMS','--quiet'],cwd=PACKAGE,check=True,timeout=10)
    assert sha(HISTORY/'gate-input.f16')==old['input_sha256'] and sha(HISTORY/'gate-twin.f32')==old['twin_sha256']
    assert sha(HISTORY/'gate-export.log')==old['gate_log_sha256']
    locks=[Path('/run/user/1000/kirari-banc-zml-1000.lock'),ROOT/'build/chantier-nvidia/rtx.lock']
    fd=[]
    try:
        for lock in locks:
            f=lock.open('a');fd.append(f);fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir()
        # Reuse exact already attested oracle/entry bytes; no duplicate 112MB. No writes to linked inputs.
        for name in ('gate-input.f16','gate-twin.f32'):
            os.link(HISTORY/name,out/name)
        shutil.copy2(HISTORY/'gate-export.log',out/'gate-export.log')
        telemetry=['nvidia-smi','--query-gpu=name,uuid,driver_version,temperature.gpu,power.draw,clocks.sm,utilization.gpu,memory.used','--format=csv']
        step(telemetry,out/'gpu-before.csv',10)
        try:
            step([binary,'--authorized-owner',PACKAGE,out/'gate-input.f16',out/'gate-candidate.f16'],out/'slang-quality.log',40)
        finally:
            step(telemetry,out/'gpu-after.csv',10)
    finally:
        for f in reversed(fd):f.close()
    assert sha(out/'gate-input.f16')==old['input_sha256'] and sha(out/'gate-twin.f32')==old['twin_sha256']
    step([sys.executable,HERE/'validate_span_gate.py',out],out/'validate.log',25)

if __name__=='__main__':main()
