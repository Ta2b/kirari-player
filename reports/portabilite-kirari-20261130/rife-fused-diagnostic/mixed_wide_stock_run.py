#!/usr/bin/env python3
"""One stock strict quality cell, two exclusive locks, no reroll, explicit authorization."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

import mixed_wide_reader_prepare as b
import mixed_reader_qualify as common


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--case',choices=('425-1080','422lite-1080'),required=True);p.add_argument('--fixture',choices=('stress1080','nia1080'),required=True);p.add_argument('--local-authorized',action='store_true');p.add_argument('--local-catalog-cold',action='store_true');a=p.parse_args()
    common.check(a.local_authorized,'explicit authorization required')
    rec=json.loads(b.REC.read_text());out=b.REPORT/f'stock-{a.case}-{a.fixture}-run-v1';common.check(not out.exists(),'no reroll')
    cmp=[sys.executable,'-B',str(Path(__file__).with_name('mixed_wide_stock_compare.py')),'--case',a.case,'--fixture',a.fixture]
    if a.local_catalog_cold:cmp+=['--local-catalog-cold']
    tag='[.rife_stock_'+('425' if a.case=='425-1080' else 'lite')+'_'+('stress' if a.fixture=='stress1080' else 'nia')+']'
    env=os.environ.copy();env.update(VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json',VK_DRIVER_FILES='/usr/share/vulkan/icd.d/nvidia_icd.json')
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as lock1,(common.ROOT/'build/chantier-nvidia/rtx.lock').open('rb') as lock2:
        for lock in (lock1,lock2):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir();common.graphics_preflight(out);common.snapshot(out/'gpu-before.csv')
        subprocess.run(cmp+['--before'],check=True,timeout=30)
        log=out/'capture.log';cmd=['timeout','90',rec['stock_stage_binary'],tag];common.dump(out/'command.json',{'argv':cmd,'binary_sha256':rec['stock_stage_binary_sha256'],'gpu_only_timeout_s':90})
        with log.open('wb') as f:run=subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT)
        common.dump(out/'exit.json',{'exit_code':run.returncode});common.snapshot(out/'gpu-after.csv')
    if run.returncode:return run.returncode
    return subprocess.run(cmp+['--after','--capture-log',str(log)],timeout=240).returncode


if __name__=='__main__':sys.exit(main())
