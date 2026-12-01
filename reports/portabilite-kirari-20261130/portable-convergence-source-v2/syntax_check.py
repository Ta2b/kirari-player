#!/usr/bin/env python3
"""CPU source-tree overlay syntax checks for the exact RC11 compile configuration."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];UP=ROOT/'build/chantier-nvidia/upgrade-11.5-20261130';BUILD=UP/'build';BASE=UP/'rc115-stack-only-candidate';SCRATCH=UP/'portable-convergence-source-v2';TREE=SCRATCH/'src-tree'
CHECK=('app/play/player_engines.cpp','app/play/chain_rife.cpp','gpu/vulkan/backend/rife_fused_engine.cpp')


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    proof=json.loads((HERE/'receipt.json').read_text());db=json.loads((BUILD/'compile_commands.json').read_text());rec={}
    for rel in CHECK:
        path=TREE/'src'/rel;expected=proof['changes']['src/'+rel]['final_sha256'] if rel!='app/play/chain_rife.cpp' else proof['optional_app']['final_sha256'];assert sha(path)==expected
        row,=[x for x in db if x['file'].endswith('/src/'+rel)];raw=shlex.split(row['command']);argv=[raw[0],'-I'+str(TREE/'src'),'-I'+str(SCRATCH/'mini-build/rife_private_spirv')];i=1
        while i<len(raw):
            arg=raw[i];i+=1
            if arg=='-o':i+=1;continue
            if arg=='-c' or arg==row['file']:continue
            argv.append(arg.replace(str(UP/'src'),str(BASE)))
        argv+=['-Werror','-fsyntax-only',str(path)];log=HERE/(Path(rel).name+'.syntax.log')
        with log.open('x') as out:
            out.write(shlex.join(argv)+'\n');out.flush();subprocess.run(argv,cwd=row['directory'],stdout=out,stderr=subprocess.STDOUT,check=True,timeout=90)
        rec[rel]={'source_sha256':expected,'command':argv,'log_sha256':sha(log),'status':'PASS'}
    (HERE/'syntax.json').write_text(json.dumps({'gpu':False,'scope':'syntax only against original compile DB with sparse patched tree and generated real RIFE shader includes; optional app motion not linked/executed','receipt_sha256':sha(HERE/'receipt.json'),'results':rec},indent=2)+'\n');print('PASS',len(rec),'syntax-only')


if __name__=='__main__':main()
