#!/usr/bin/env python3
"""CPU compile/link only for the private SPAN mixed-accumulation harness. Never run it here."""
import argparse
import json
from pathlib import Path

from prepare import FRAME, FRAME_SHA, ORACLE_SHA, SOURCE, SOURCE_SHA, compile_link, derive, here, need, sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scratch',type=Path,required=True)
    p.add_argument('--oracle-scratch',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    d=a.scratch.resolve()
    need(d.parent==Path('/dev/shm') and d.name.startswith('kirari-span-mix-') and not d.exists(),'scratch RAM neuf')
    need(a.out.resolve().parent==here and not a.out.exists(),'reçu local neuf')
    plan=json.loads((here/'choice-plan-v2.json').read_text())
    artifact=Path(plan['artifact'])
    need(plan['exit']==0 and sha(artifact)==plan['artifact_sha256'] and sha(SOURCE)==SOURCE_SHA and
         sha(FRAME)==FRAME_SHA and sha(a.oracle_scratch/'oracle.f32')==ORACLE_SHA,'fixtures exactes')
    d.mkdir()
    base=d/'vkgraph-full.cpp'; base.write_text(derive())
    wrapper=d/'mix.cpp'
    wrapper.write_text('#define main original_vkgraph_main\n'+f'#include "{base}"\n'+
                       '#undef main\n'+f'#include "{here / "mix_run.inc"}"\n')
    binary=d/'mix-vkgraph'; obj=d/'mix.o'
    compile_link(wrapper,obj,binary,d)
    commands={}
    for cell in ('base','mix4','mix8'):
        sub=d/cell
        # Must be executed one at a time under two locks and explicit owner authorization, never from this script.
        commands[cell]={'quality':[str(binary),'--authorized-owner',str(artifact),cell,str(sub/'cache'),str(FRAME),
                                   str(sub/'quality.f16'),'strict-v1','0'],
                        'service_after_guard':[str(binary),'--authorized-owner',str(artifact),cell,str(sub/'cache'),
                                               str(FRAME),str(sub/'service.f16'),'strict-v1','10',str(sub/'quality.f16')]}
    report={'scope':'CPU compile/link only; no Vulkan API, no GPU run, no product cache write',
            'artifact':str(artifact),'artifact_sha256':plan['artifact_sha256'],'source_sha256':SOURCE_SHA,
            'input_sha256':FRAME_SHA,'oracle_sha256':ORACLE_SHA,'binary_sha256':sha(binary),
            'base_source_sha256':sha(base),'mix_source_sha256':sha(here/'mix_run.inc'),
            'scratch':str(d),'strict_product_gate':True,'future_commands_require_owner_gpu_authorization':commands}
    a.out.write_text(json.dumps(report,indent=2)+'\n')
    print('CPU compile/link OK',binary,report['binary_sha256'])

if __name__=='__main__':main()
