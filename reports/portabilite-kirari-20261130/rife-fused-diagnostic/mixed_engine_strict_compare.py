#!/usr/bin/env python3
"""Read-only CPU proof of one strict private-engine fixture and untouched reader artifacts."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
import onnx
import stage_oracle as s
from grid_compare import require,sha
import mixed_engine_strict_build as b


def inventory(cache):
    return {p.name:{'sha256':sha(p),'bytes':p.stat().st_size,'inode':p.stat().st_ino,'mtime_ns':p.stat().st_mtime_ns}
            for p in sorted([*cache.glob('*.ajpvk'),cache/'autotune.tsv'])}


def main():
    p=argparse.ArgumentParser(description=__doc__);m=p.add_mutually_exclusive_group(required=True);m.add_argument('--before',action='store_true');m.add_argument('--after',action='store_true')
    p.add_argument('--scene',choices=('stress','anime','calibration'),required=True);p.add_argument('--capture-log',type=Path)
    p.add_argument('--calibration-mechanical-check',action='store_true',help='separate CPU receipt for existing exit42 calibration capture; never reruns GPU');a=p.parse_args()
    require(not a.calibration_mechanical_check or (a.after and a.scene=='calibration'),'dérogation uniquement à la preuve mécanique calibration existante')
    rec=json.loads(b.RESULT.read_text());root=b.DEST;dest=root/a.scene;cache=root/'cache/vulkan';report=b.REPORT
    pre=report/f'strict-stage-{a.scene}-pre-v1.json';out=report/f'strict-stage-{a.scene}-v1.json'
    require(not out.exists(),'reçu existant, aucun reroll')
    try:
        current=inventory(cache);expected=rec['strict_cache_sha256']|{'autotune.tsv':rec['autotune_sha256']}
        require({n:v['sha256'] for n,v in current.items()}==expected,'six artefacts reader strict et autotune différents')
        require(sha(rec['binary'])==rec['binary_sha256'],'binaire différent')
        require(all(sha(root/'models'/n)==h for n,h in rec['derived_model_sha256'].items()),'neuf modèles non conformes')
        input_path=Path(rec['inputs'][a.scene]['path']);require(sha(input_path)==rec['inputs'][a.scene]['sha256'],'archive non conforme')
        prior=json.loads((b.HERE/'rife425-calibration-stage-gpu.json').read_text())
        require(all(sha(path)==digest for path,digest in prior['source_sha256'].items()),'whole indépendant ou archive originale modifié')
        # Every original test receipt is kept; strict is a distinct cache, not a reroll of those tests.
        if a.scene!='stress':
            require(json.loads((report/'strict-stage-stress-v1.json').read_text())['status']=='completed','stress strict rouge/non tenté')
    except Exception as err:
        if a.before:raise
        stopped={'status':'stopped','scene':a.scene,'reason':str(err),'cpu_only':True,'build_sha256':sha(b.RESULT)}
        if a.capture_log and a.capture_log.is_file():stopped['capture_log_sha256']=sha(a.capture_log)
        out.write_text(json.dumps(stopped,indent=2)+'\n');print(json.dumps(stopped));return 3
    if a.before:
        require(not pre.exists() and not list(dest.glob('*.f16')) and not (dest/'ring.rgba16').exists(),'prévol/capture existe déjà')
        pre.write_text(json.dumps({'scene':a.scene,'cache':current,'build_sha256':sha(b.RESULT),'gpu_accessed':False},indent=2)+'\n')
        print(json.dumps({'preflight':'PASS','scene':a.scene,'strict_cache_artifacts':6,'binary_sha256':rec['binary_sha256'],'gpu':False,'timeout_s':90}));return 0
    require(pre.is_file() and a.capture_log and a.capture_log.is_file(),'prévol ou journal manque')
    result={'scope':'strict private RifeFusedEngine from reader archive, 3/3 gate prior to warm reader; no benchmark',
            'scene':a.scene,'build_sha256':sha(b.RESULT),'capture_log_sha256':sha(a.capture_log),'stage_preflight_sha256':sha(pre),'cpu_only':True}
    try:
        require(json.loads(pre.read_text())['cache']==current,'cache recréé/écrit même si SHA égaux')
        result['cache_and_inode_mtime_unchanged']=True
        log=a.capture_log.read_text(errors='strict');match=re.search(r'All tests passed \((\d+) assertions in 1 test case\)',log)
        require('734b8f770247bd1e82eb5a94bb031e31' in log and 'NVIDIA 620.70.06' in log,'journal GPU différent')
        if a.calibration_mechanical_check:
            source=b.probe_source(fix_calibration=False);corrected=b.probe_source(fix_calibration=True)
            require(hashlib.sha256(source.encode()).hexdigest()==rec['probe_source_sha256'],'source réelle du wrapper non reproduite')
            require('scene == "stress" ? "rife_v4.25-stress-public-input.f32" : "rife_v4.25-anime-input.f32"' in source
                    and 'scene + "-input.f32"' in corrected,'défaut mécanique de l’archive non démontré')
            require(not match and log.count('FAILED:')==1 and 'CHECK( exact_input == expected )' in log and 'RIFE moteur prive strict calibration' in log
                    and re.search(r'assertions:\s*80\s*\|\s*79 passed\s*\|\s*1 failed',log),'échec différent du CHECK unique connu')
            result.update(assertions=80,assertions_passed=79,original_catch_exit42=True,
                          qualification_kind='existing-capture-known-wrong-anime-expected-archive',source_error='expected_file chose anime for all non-stress cases',
                          original_wrapper_sha256=rec['probe_source_sha256'],corrected_wrapper_sha256=hashlib.sha256(corrected.encode()).hexdigest())
        else:
            require(match,'journal Catch non vert');result['assertions']=int(match[1])
        require('construit en ' not in log,'builder apparu sur strict chaud')
        h,w=384,640;ch=384 if a.scene=='stress' else 360;top=((h-ch)//2)&~1
        shapes={'input':11*h*w*2,'input-legacy':11*h*w*2,'input-after':11*h*w*2,'output':3*h*w*2,'output-legacy':3*h*w*2,'crop':3*ch*w*2}
        require({p.stem:p.stat().st_size for p in dest.glob('*.f16')}==shapes and (dest/'ring.rgba16').stat().st_size==ch*w*4*2,'7 captures non conformes')
        result['raw_sha256']={p.name:sha(p) for p in [*dest.glob('*.f16'),dest/'ring.rgba16']};hs=result['raw_sha256']
        require(hs['input.f16']==hs['input-legacy.f16']==hs['input-after.f16'] and hs['output.f16']==hs['output-legacy.f16'],'readbacks non identiques')
        archive=np.fromfile(input_path,'<f4').reshape(11,h,w)
        require((dest/'input.f16').read_bytes()==archive.astype('<f2').tobytes(),'entrée exacte différente')
        if a.calibration_mechanical_check:
            actual=np.fromfile(dest/'input.f16','<u2');anime=np.fromfile(s.DUMPS/'rife_v4.25-anime-input.f32','<f4').astype('<f2').view('<u2')
            wrong_count=int(np.count_nonzero(actual!=anime));require(wrong_count>0,'comparaison anime aurait aussi été exacte')
            old=Path('/dev/shm/kirari-rife-stage-grid-v1/input.f16')
            require(sha(old)==hs['input.f16'],'ancienne calibration corrigée différente')
            result['wrong_anime_archive_mismatches']=wrong_count
            result['calibration_archive_and_prior_same_bytes']=hs['input.f16']
        result['input_readbacks_byte_exact']=True
        padded=np.fromfile(dest/'output.f16','<u2').reshape(3,h,w);crop=np.fromfile(dest/'crop.f16','<u2').reshape(3,ch,w)
        require(np.array_equal(crop,padded[:,top:top+ch]),'crop non exact')
        image=padded.view('<f2').astype(np.float32);cropped=crop.view('<f2').astype(np.float32)
        require(np.isfinite(image).all(),'sortie non finie')
        ring=np.full((ch,w,4),65535,dtype='<u2');ring[:,:,:3]=(np.clip(cropped,0.,1.).transpose(1,2,0)*np.float32(65535)+np.float32(.5)).astype('<u2')
        require(np.array_equal(ring,np.fromfile(dest/'ring.rgba16','<u2').reshape(ch,w,4)),'ring RGBA16 non exact')
        result['crop_ring_exact']=True
        model=onnx.load(s.DUMPS/'rife_v4.25-promoted.onnx');whole=s.session(model,2);ref=s.run(whole,archive[None])[0]
        result['output_to_whole']=s.metric(image,ref);result['crop_to_whole']=s.metric(cropped,ref[:,top:top+ch]);result['historical_signature']=s.historical_signature(image,ref,archive)
        result['admitted_55db']=all(x['finite'] and (x['rmse']==0 or (x['db_unit'] is not None and x['db_unit']>=55.)) for x in (result['output_to_whole'],result['crop_to_whole']))
        result['status']='completed' if result['admitted_55db'] else 'red-unchanged-gate'
    except Exception as e:result.update(status='stopped',reason=str(e))
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:result.get(k) for k in ('scene','status','reason','admitted_55db','output_to_whole','crop_to_whole','crop_ring_exact')}))
    return 0 if result['status']=='completed' else 3


if __name__=='__main__':sys.exit(main())
