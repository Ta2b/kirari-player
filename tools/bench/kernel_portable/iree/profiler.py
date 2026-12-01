"""Mesure GPU indépendante des allocations et de l'attente de l'hôte IREE, uniquement sur le driver CUDA."""
import argparse
import json
from pathlib import Path
import sqlite3
import subprocess
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'zml'))
from serie import essai_exclusif


def mesures(db):
    with sqlite3.connect(db) as con:
        memset = con.execute('SELECT start,end,bytes FROM CUPTI_ACTIVITY_KIND_MEMSET ORDER BY start').fetchall()
        kernels = con.execute('SELECT s.value,k.start,k.end FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName ORDER BY k.start').fetchall()
    if len(memset) != 32 or len(kernels) != 64:
        raise ValueError('32 remplissages et 64 noyaux requis')
    samples = []
    for (a,b,size),(copy,c,d),(op,e,f) in zip(memset,kernels[::2],kernels[1::2]):
        if 'slow_memcpy' not in copy or 'conv' not in op or not (a<b<=c<d<=e<f) or size!=542*962*64*2:
            raise ValueError('séquence remplissage, copie et convolution attendue')
        samples.append([(b-a)/1000,(d-c)/1000,(f-e)/1000,(f-a)/1000])
    keys=['remplissage','copie','convolution_epilogue','intervalle_total']
    values=np.asarray(samples)[8:]
    return dict(chauffes=8,mesures=24,halo_octets=size,colonnes=keys,samples_us=samples,
                statistiques_us={k:dict(mediane=float(np.median(v)),p95=float(np.percentile(v,95))) for k,v in zip(keys,values.T)})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('out','fixture','bin'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--relire-sqlite',action='store_true',help='Recalcule les statistiques sans exécuter le GPU')
    args=p.parse_args()
    root=args.out.resolve()
    report={}
    for acc in ('f16','f32'):
        folder=root/f'cuda-{acc}-960x540'
        if args.relire_sqlite:
            report[acc]=mesures(folder/'profil.sqlite')
            (root/'profil-gpu.json').write_text(json.dumps(report,indent=2)+'\n')
            continue
        prefix=folder/'profil'
        cmd=['nsys','profile','--trace=cuda','--sample=none','--cpuctxsw=none','--force-overwrite=true',
             '-o',prefix,args.bin/'iree-benchmark-module','--device=cuda',f'--module={folder/"module.vmfb"}',
             '--function=main',f'--input=1x540x960x64xf16=@{args.fixture/"activations.f16"}',
             '--batch_size=1','--benchmark_min_time=32x','--benchmark_repetitions=1']
        import shlex
        (folder/'profil.sh').write_text(shlex.join([str(v) for v in cmd])+'\n')
        with essai_exclusif(), (folder/'profil.log').open('w') as stream:
            subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=120)
        db=folder/'profil.sqlite'
        subprocess.run(['nsys','export','--force-overwrite=true','--type=sqlite','-o',db,prefix.with_suffix('.nsys-rep')],check=True)
        report[acc]=mesures(db)
        (root/'profil-gpu.json').write_text(json.dumps(report,indent=2)+'\n')
        print(acc,report[acc]['statistiques_us'],flush=True)


if __name__=='__main__':
    main()
