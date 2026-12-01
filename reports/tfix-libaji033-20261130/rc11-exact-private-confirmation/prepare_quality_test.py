#!/usr/bin/env python3
"""Relink CPU du seul test matériel [.tfix_fused] avec le nouveau module B exact ; jamais exécution GPU."""
import importlib.util
import json
from pathlib import Path
import subprocess

from prepare_exact import HERE,ROOT,OUT,need,sha


def main():
    proof=json.loads((OUT/'receipt.json').read_text());need(proof['status']=='pass','module B absent')
    stage=Path(proof['stages']['B']['stage']);need(sha(stage/'kirari_backend_tensorrt.so')==proof['stages']['B']['module_sha256'],'module B différent')
    path=ROOT/'reports/nvidia-stack-upgrade-20261130/prepare-hardware-exact.py'
    spec=importlib.util.spec_from_file_location('hw',path);hw=importlib.util.module_from_spec(spec);spec.loader.exec_module(hw)
    hw.STAGE=stage;hw.SOURCES={'backend_fixture.cpp','tfix_fused_test.cpp'}
    dest=HERE/'quality-test-cpu';dest.mkdir()
    for cwd,argv,log in hw.compile_commands(dest)+[hw.linker_command(dest)]:
        if '.compile.log' in log:argv+=['-Werror']
        (dest/(log+'.command.json')).write_text(json.dumps(argv,indent=2)+'\n')
        with (dest/log).open('x') as f:subprocess.run(argv,cwd=cwd,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=120)
    exe=dest/'kirari_backend_tensorrt_tests';t=subprocess.check_output([exe,'[.tfix_fused]','--list-tests'],text=True,cwd=dest)
    previous=(HERE.parent/'conf-product-candidate/test/catalog.txt').read_text();need(t==previous,"catalogue différent de l'ancien test intégré")
    (dest/'catalog.txt').write_text(t);(dest/'receipt.json').write_text(json.dumps({'gpu':False,'module_sha256':sha(stage/'kirari_backend_tensorrt.so'),
           'test_sha256':sha(exe),'catalogue_exact':True,'command_future':[str(exe),'[.tfix_fused]','--reporter','junit','--out','hardware.xml']},indent=2)+'\n')
    print('CPU test exact prêt; aucune exécution matérielle')


if __name__=='__main__':main()
