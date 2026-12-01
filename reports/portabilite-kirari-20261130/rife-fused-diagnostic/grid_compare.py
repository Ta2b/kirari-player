#!/usr/bin/env python3
"""Read-only preflight and CPU analysis of one private normalized-grid RIFE capture."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
OLD=Path('/dev/shm/kirari-rife-stage');NEW=Path('/dev/shm/kirari-rife-stage-grid-v1')
BUILD=HERE/'grid-variant-build-v1.json'
PREVIOUS=HERE/'rife425-calibration-stage-gpu.json'
ANALYSIS=HERE/'rife425-calibration-stage-grid-v1.json'
RESULT=HERE/'grid-compare-v1.json'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(ok,msg):
    if not ok:raise RuntimeError(msg)


def cache_identity():
    build=json.loads(BUILD.read_text());prior=json.loads(PREVIOUS.read_text());cache=NEW/'cache/vulkan'
    actual={p.name:sha(p) for p in cache.glob('*.ajpvk')};require(actual==build['piece_artifact_sha256'],'six caches modifiés')
    require(sha(Path(build['binary']))==build['binary_sha256'],'binaire différent')
    require(sha(cache/'autotune.tsv')==build['autotune_sha256'],'autotune modifié')
    for name,digest in prior['gpu_stages']['sha256'].items():require(sha(OLD/name)==digest,'ancienne capture modifiée')
    for path,digest in prior['source_sha256'].items():require(sha(Path(path))==digest,'ancien oracle modifié')
    return build,prior


def dump_shapes():
    h,w=384,640;r=(8,8,4,2,1)
    dims={'input':11*h*w*2,'input-legacy':11*h*w*2,'input-after':11*h*w*2,'output':3*h*w*2,'output-legacy':3*h*w*2,'encode':8*h*w*2}
    for k,d in enumerate(r):
        dims[f'X{k}']=(15 if k==0 else 28)*(h//d)*(w//d)*2;dims[f'Y{k}']=52*(h//d//2)*(w//d//2)*2
    return dims


def main():
    p=argparse.ArgumentParser(description=__doc__);m=p.add_mutually_exclusive_group(required=True);m.add_argument('--before',action='store_true');m.add_argument('--after',action='store_true')
    p.add_argument('--capture-log',type=Path);a=p.parse_args();build,prior=cache_identity()
    if a.before:
        require(not list(NEW.glob('*.f16')) and not ANALYSIS.exists() and not RESULT.exists(),'capture déjà effectuée')
        print(json.dumps({'preflight':'PASS','binary_sha256':build['binary_sha256'],'cache_artifacts':6,'duration_bound_s':90,'gpu_accessed':False}));return 0
    require(a.capture_log and a.capture_log.is_file() and not ANALYSIS.exists() and not RESULT.exists(),'sortie ou journal invalide')
    text=a.capture_log.read_text(errors='strict')
    require('All tests passed (160 assertions in 1 test case)' in text and '734b8f770247bd1e82eb5a94bb031e31' in text and 'NVIDIA 620.70.06' in text,'capture GPU terminal différente')
    actual={p.stem:p.stat().st_size for p in NEW.glob('*.f16')};require(actual==dump_shapes(),'16 dumps incomplets')
    checks={name:{'old_sha256':sha(OLD/(name+'.f16')),'new_sha256':sha(NEW/(name+'.f16'))} for name in ('input','encode','X0','Y0')}
    report={'scope':'one grid variant, 55dB guard unmodified; not a product qualification','comparison':checks,
            'old_capture_receipt_sha256':sha(PREVIOUS),'build_receipt_sha256':sha(BUILD),
            'capture_log_sha256':sha(a.capture_log),'cache_pieces_unchanged':True}
    readbacks=sha(NEW/'input.f16')==sha(NEW/'input-legacy.f16')==sha(NEW/'input-after.f16') and sha(NEW/'output.f16')==sha(NEW/'output-legacy.f16')
    report['readbacks_byte_identical']=readbacks
    if not readbacks or any(row['old_sha256']!=row['new_sha256'] for row in checks.values()):
        report['status']='stopped';report['reason']='frontière avant la grille différente : attribution invalide';RESULT.write_text(json.dumps(report,indent=2)+'\n');return 3
    cmd=[sys.executable,'-B',str(HERE/'stage_oracle.py'),'--scene','calibration','--gpu-dump',str(NEW),'--gpu-grid','normalized','--out',str(ANALYSIS)]
    subprocess.run(cmd,check=True,timeout=180)
    result=json.loads(ANALYSIS.read_text())['gpu_stages'];score=result['output_to_whole'];report['new_gpu_vs_whole']=score
    report['old_gpu_vs_whole']=prior['gpu_stages']['output_to_whole'];report['finish_teacher']=result['finish_teacher']
    report['glue_teacher']=[{'k':row['k'],'comparison':row['glue_teacher']} for row in result['blocks']]
    report['admitted_55db_on_one_fixture']=bool(score['finite'] and score['db_unit'] is not None and score['db_unit']>=55.)
    report['status']='completed' if report['admitted_55db_on_one_fixture'] else 'red-unchanged-gate';report['analysis_sha256']=sha(ANALYSIS)
    RESULT.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');return 0 if report['admitted_55db_on_one_fixture'] else 3


if __name__=='__main__':sys.exit(main())
