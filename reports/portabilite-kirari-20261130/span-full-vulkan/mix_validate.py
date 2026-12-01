#!/usr/bin/env python3
"""CPU-only comparison and service admission of one future SPAN mix cell."""
import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np

from analyze import SHAPE, STOCK, STOCK_SHA, gate_fp16, metrics
from prepare import FRAME, FRAME_SHA, ORACLE_SHA, SOURCE, SOURCE_SHA, here, need, sha


def gate_log(path, cell, phase):
    text=path.read_text()
    done=f'PASS strict gate; exact input/replay; double readback; cell={cell} reps={0 if phase=="quality" else 10}'
    need(done in text and '\nFAIL ' not in text,'garde interne/rejeu non attestés')
    found=re.search(r'^strict gate floor=([0-9.eE+-]+) candidate=([0-9.eE+-]+) fallback= against_float=1$',text,re.M)
    need(found is not None,'reçu gate strict')
    floor,db=map(float,found.groups())
    need(np.isfinite([floor,db]).all(),'gate non finie')
    return {'floor_db':floor,'candidate_db':db,'against_float':True,'fallback':False,'log_sha256':sha(path)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cell',choices=('base','mix4','mix8'),required=True)
    p.add_argument('--oracle-scratch',type=Path,required=True)
    p.add_argument('--prepare-receipt',type=Path,default=here/'mix-prepare-v3.json')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--prior-quality',type=Path,help='required if service output exists')
    a=p.parse_args()
    prep=json.loads(a.prepare_receipt.read_text());scratch=Path(prep['scratch']); cell=scratch/a.cell
    oracle=a.oracle_scratch/'oracle.f32';quality=cell/'quality.f16'
    need(a.out.resolve().parent==here and not a.out.exists(),'reçu neuf')
    need(sha(SOURCE)==SOURCE_SHA==prep['source_sha256'] and sha(FRAME)==FRAME_SHA==prep['input_sha256'] and
         sha(oracle)==ORACLE_SHA==prep['oracle_sha256'] and sha(STOCK)==STOCK_SHA and
         sha(Path(prep['artifact']))==prep['artifact_sha256'] and sha(scratch/'mix-vkgraph')==prep['binary_sha256'],
         'empreintes')
    want=np.fromfile(oracle,dtype='<f4').reshape(SHAPE);need(np.isfinite(want).all(),'oracle non fini')
    baseline=metrics(np.fromfile(STOCK,dtype='<f4').reshape(SHAPE),want)
    score=metrics(np.fromfile(quality,dtype='<f2').reshape(SHAPE).astype(np.float32),want)
    admitted=gate_fp16(score,baseline)
    internal=gate_log(cell/'quality.log',a.cell,'quality')
    report={'scope':'SPAN entier, CPU analyse octets; garde interne RC11 strict inchangée, garde image indépendante',
            'cell':a.cell,'source_sha256':SOURCE_SHA,'input_sha256':FRAME_SHA,'oracle_sha256':ORACLE_SHA,
            'stock_sha256':STOCK_SHA,'artifact_sha256':prep['artifact_sha256'],'binary_sha256':prep['binary_sha256'],
            'quality_sha256':sha(quality),'strict_gate':internal,'metrics_stock':baseline,'metrics_candidate':score,
            'external_guard_passed':admitted,'service_admitted':False}
    service=cell/'service.f16'
    if service.exists():
        need(a.prior_quality is not None,'reçu qualité antérieur requis')
        prior=json.loads(a.prior_quality.read_text())
        need(prior['external_guard_passed'] and all(prior[k]==report[k] for k in
              ('cell','source_sha256','input_sha256','oracle_sha256','stock_sha256','artifact_sha256',
               'binary_sha256','quality_sha256')),'reçu antérieur non admis ou autre recette')
        report['service_strict_gate']=gate_log(cell/'service.log',a.cell,'service')
        same=sha(service)==report['quality_sha256'];report['service_equal_quality']=same
        if admitted and same:
            rows=list(csv.DictReader(Path(str(service)+'.times.csv').open()))
            ms=np.asarray([float(r['service_ms']) for r in rows]);need(len(ms)==10 and np.isfinite(ms).all() and min(ms)>0,'temps')
            report['service_admitted']=True
            report['service_ms']={'samples':ms.tolist(),'p50':float(np.quantile(ms,.5)),'p95':float(np.quantile(ms,.95)),
                                  'p99':float(np.quantile(ms,.99)),'warmups':3,'scope':'hôte enqueue/flush/wait, I/O GPU résidentes'}
    a.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps(report,indent=2,allow_nan=False))
    return 0 if admitted and (not service.exists() or report['service_admitted']) else 3


if __name__=='__main__':raise SystemExit(main())
