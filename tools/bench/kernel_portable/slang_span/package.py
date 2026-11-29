"""Construit le plan SPIR-V de SPAN Balanced avec les mêmes poids que le banc Triton."""
import argparse
from pathlib import Path
import shutil
import subprocess

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("poids", type=Path, help="Paquet de poids et plan de SPAN Balanced")
    parser.add_argument("shaders", type=Path, help="Les cinq SPV des extrémités, portes et projection")
    parser.add_argument("sortie", type=Path)
    parser.add_argument("--slangc",default="slangc")
    args = parser.parse_args()
    args.sortie.mkdir(exist_ok=True,parents=True)
    records = [line.split('\t') for line in (args.poids/'plan.tsv').read_text().splitlines()]
    header, *items = records
    if header[:3] != ['span-triton-v1','1920','1080']:
        raise ValueError("Le banc attend un paquet Balanced 1080p")
    header[0] = 'span-slang-v1'
    plan = [header, ['buffer','X',str(1920*1080*3*2),'-'], ['buffer','Y',str(3840*2160*3*2),'-']]
    body = {i+4*j for i in (1,2,3) for j in range(8)}
    for record in items:
        if record[0]!='buffer':
            continue
        _, name, _, file = record
        if file != '-':
            source = args.poids/file
            target = args.sortie/file
            if name in {f'w{i}' for i in body}:
                # Quatre groupes de canaux d'entrée et de sortie, tuiles K16×N16.
                raw=np.fromfile(source,dtype='<u2').reshape(4,16,9,4,16)
                raw.transpose(2,3,0,4,1).tofile(target)
            else:
                shutil.copyfile(source,target)
        plan.append(record)
    c64 = Path(__file__).resolve().parents[1]/'c64.slang'
    for name in ('relu','plain'):
        subprocess.run([args.slangc,c64,'-target','spirv','-entry','main','-O3','-DCHANNEL_PAD=8',
                        '-DPACKED_FILTER=1','-DTILE_WIDTH=32','-DTILE_HEIGHT=4',f'-DBODY_RELU={int(name=="relu")}',
                        '-o',args.sortie/(name+'.spv')],check=True)
    grids = {'unshuffle':(4050,1),'stem':(60,135),'relu':(30,135),'plain':(30,135),
             'gate':(8100,1),'project':(8100,1),'pixel':(60,135)}
    for name,(x,y) in grids.items():
        filename=name+'.spv'
        if name not in ('relu','plain'):
            shutil.copyfile(args.shaders/filename,args.sortie/filename)
        plan.append(['kernel',name,filename,str(x),str(y)])
    for record in items:
        if record[0]=='launch':
            if record[-2:]!=['0','0']:raise ValueError("Signature de noyau inattendue")
            plan.append(record[:-2])
    if sum(r[0]=='launch' for r in plan)!=36:
        raise ValueError("Graphe incomplet")
    (args.sortie/'plan.tsv').write_text(''.join('\t'.join(row)+'\n' for row in plan))


if __name__ == "__main__":
    main()
