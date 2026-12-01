#!/usr/bin/env python3
"""Compile and execute only the CPU artifact inspector; never open Vulkan or mutate the player cache."""
import argparse
import json
from pathlib import Path
import subprocess

from prepare import SOURCE, SOURCE_SHA, compile_link, here, need, sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scratch',type=Path,required=True)
    p.add_argument('--artifact',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    d=a.scratch.resolve(); artifact=a.artifact.resolve()
    need(d.parent==Path('/dev/shm') and d.name.startswith('kirari-span-choice-plan-') and not d.exists(), 'scratch RAM neuf')
    need(a.out.resolve().parent==here and not a.out.exists(), 'reçu neuf')
    need(artifact.is_file() and artifact.name.endswith('b29b2451673ccf33.ajpvk') and sha(SOURCE)==SOURCE_SHA,'artefact/source exacts')
    initial=sha(artifact)
    d.mkdir()
    src=here/'choice_plan.cpp'; binary=d/'choice-plan';obj=d/'choice-plan.o'
    compile_link(src,obj,binary,d)
    argv=[str(binary),str(artifact),SOURCE_SHA]
    result=subprocess.run(argv,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=120)
    need(sha(artifact)==initial,'artefact lecteur modifié pendant lecture')
    report={'scope':'CPU artifact introspection and lowering; no GPU, no new player cache',
            'artifact':str(artifact),'artifact_sha256':initial,'source_sha256':SOURCE_SHA,
            'runner_sha256':sha(binary),'runner_source_sha256':sha(src),'argv':argv,'exit':result.returncode,
            'stdout':result.stdout}
    a.out.write_text(json.dumps(report,indent=2)+'\n')
    for line in result.stdout.splitlines():
        if line.startswith(('ARTIFACT','TOTAL','CELL','REFUS')): print(line)
    raise SystemExit(result.returncode)
if __name__=='__main__': main()
