#!/usr/bin/env python3
"""CPU preflight/after wide strict stage; exact fixed graph keys and no reroll of a red cell."""
import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np
import onnx

import mixed_wide_cpu as w
import mixed_wide_stage_build as b
from mixed_reader_cache_audit import fnv
from grid_compare import require,sha
import stage_oracle as s


def inventory(cache):
    return {p.name:{'sha256':sha(p),'bytes':p.stat().st_size,'inode':p.stat().st_ino,'mtime_ns':p.stat().st_mtime_ns}
            for p in sorted([*cache.glob('*.ajpvk'),cache/'autotune.tsv'])}


def expected_keys(c):
    audit=json.loads((w.HERE/'mixed-engine-private/reader-adopted-cache-audit-v1.json').read_text())
    device={v['device_key'] for v in audit['pairs'].values()};require(len(device)==1,'device key ambigu');device=device.pop()
    h,width=c['height'],c['width'];r=c['reduce'];keys=set()
    for i,piece in enumerate(c['pieces']):
        shape=(1,3,h,width) if i==0 else (1,15 if i==1 else 28,h//r[i-1],width//r[i-1]);dims='['+','.join(map(str,shape))+']'
        model=Path(piece['run_name']).stem;half='false' if i<3 else 'true'
        key=fnv('|'.join((model,piece['run_sha256'],dims,half,device,'12','10'))+'|strict')
        keys.add(model+'-'+key+'.ajpvk')
    return keys


def main():
    p=argparse.ArgumentParser(description=__doc__);m=p.add_mutually_exclusive_group(required=True);m.add_argument('--before',action='store_true');m.add_argument('--after',action='store_true')
    p.add_argument('--case',choices=w.CASES,required=True);p.add_argument('--fixture',choices=('stress1080','nia1080','stress360'),required=True);p.add_argument('--capture-log',type=Path);p.add_argument('--check-only',action='store_true');a=p.parse_args()
    require(not a.check_only or a.before,'--check-only uniquement avant le GPU')
    build=json.loads(b.RESULT.read_text());prep=json.loads(w.RECEIPT.read_text());c=prep['contracts'][a.case]
    f=json.loads(w.NIA_RECEIPT.read_text()) if a.fixture=='nia1080' else prep['fixtures'][a.fixture]
    require(a.fixture in build['cases'][a.case],'fixture hors contrat')
    h,width=c['height'],c['width'];top,ch,cw=f['crop'];require(f['shape']==[11,h,width] and cw==width,'forme fixture non conforme')
    dest=b.DEST/a.case/a.fixture;cache=b.DEST/a.case/'cache/vulkan';report=b.REPORT;pre=report/f'gpu-{a.case}-{a.fixture}-pre-v1.json';out=report/f'gpu-{a.case}-{a.fixture}-v1.json'
    require(not out.exists(),'reçu existant, aucun reroll')
    try:
        require(sha(build['binary'])==build['binary_sha256'],'binaire différent')
        require(sha(f['file'])==f['sha256'] and sha(c['whole']['file'])==c['whole']['sha256'],'fixture/whole différent')
        for row in c['pieces']:
            require(sha(w.DEST/'models'/row['source_name'])==row['source_sha256'] and sha(w.DEST/'models'/row['run_name'])==row['run_sha256'],'source/promu différent')
        proof=report/f'oracle-{a.case}-{a.fixture}-v1.json';require(sha(proof)==build['cpu_oracle_sha256'][a.case+'/'+a.fixture] and json.loads(proof.read_text())['admitted_55db'],'proxy CPU non conforme')
        current=inventory(cache);keys=expected_keys(c)
        if a.before:
            require(not pre.exists() and not list(dest.iterdir()),'capture/prévol existe déjà')
            previous=[report/f'gpu-{a.case}-{s}-v1.json' for s in build['cases'][a.case] if s!=a.fixture]
            previous=[p for p in previous if p.exists()]
            if previous:
                require(len(previous)==1,'prédécesseur ambigu');q=json.loads(previous[0].read_text())
                require(q['status']=='completed' and q['cache_after']==current,'première capture rouge ou cache changé')
                phase='warm';require(set(current)==keys|{'autotune.tsv'},'clés strict warm différentes')
            else:
                phase='cold';require(set(current)=={'autotune.tsv'} and current['autotune.tsv']['sha256']==build['initial_autotune_sha256'],'cache non froid')
            if not a.check_only:
                pre.write_text(json.dumps({'case':a.case,'fixture':a.fixture,'phase':phase,'cache_before':current,'strict_keys':sorted(keys),
                                           'build_sha256':sha(b.RESULT),'gpu_accessed':False},indent=2)+'\n')
            print(json.dumps({'preflight':'PASS','case':a.case,'fixture':a.fixture,'phase':phase,'gpu':False,'strict_keys':len(keys),'timeout_s':600 if phase=='cold' else 90,'binary_sha256':build['binary_sha256'],'receipt_written':not a.check_only}));return 0
        require(pre.is_file() and a.capture_log and a.capture_log.is_file(),'prévol/journal absent')
        before=json.loads(pre.read_text());require(before['strict_keys']==sorted(keys) and before['build_sha256']==sha(b.RESULT),'contrat prévol changé')
        result={'scope':'actual wide private strict engine; CPU verification of fixed captured model/shape, no benchmark','case':a.case,'fixture':a.fixture,
                'phase':before['phase'],'build_sha256':sha(b.RESULT),'preflight_sha256':sha(pre),'capture_log_sha256':sha(a.capture_log),'cache_after':current,'cpu_only':True}
        require(set(current)==keys|{'autotune.tsv'},'clés strict exactes non présentes après exécution')
        if before['phase']=='warm':require(before['cache_before']==current,'warm a réécrit un artefact/autotune')
        result['cache_warm_unchanged']=before['phase']=='warm'
        log=a.capture_log.read_text(errors='strict');match=re.search(r'All tests passed \((\d+) assertions in 1 test case\)',log)
        require(match and '734b8f770247bd1e82eb5a94bb031e31' in log and 'NVIDIA 620.70.06' in log,'GPU terminal invalide/différent');result['assertions']=int(match[1])
        sizes={'input.f16':11*h*width*2,'output.f16':3*h*width*2,'crop.f16':3*ch*width*2,'ring.rgba16':ch*width*4*2}
        require({p.name:p.stat().st_size for p in dest.iterdir()}==sizes,'captures non conformes')
        result['raw_sha256']={p.name:sha(p) for p in dest.iterdir()};require(result['raw_sha256']['input.f16']==f['sha256'],'entrée GPU reconstruite différente')
        data=np.fromfile(dest/'input.f16','<f2').astype(np.float32).reshape(11,h,width)
        raw=np.fromfile(dest/'output.f16','<u2').reshape(3,h,width);crop=np.fromfile(dest/'crop.f16','<u2').reshape(3,ch,width);require(np.array_equal(crop,raw[:,top:top+ch]),'crop non exact')
        image=raw.view('<f2').astype(np.float32);cropped=crop.view('<f2').astype(np.float32);require(np.isfinite(image).all(),'sortie non finie')
        ring=np.full((ch,width,4),65535,dtype='<u2');ring[:,:,:3]=(np.clip(cropped,0.,1.).transpose(1,2,0)*np.float32(65535)+np.float32(.5)).astype('<u2')
        require(np.array_equal(ring,np.fromfile(dest/'ring.rgba16','<u2').reshape(ch,width,4)),'ring RGBA16 non exact')
        result['crop_ring_byte_exact']=True
        model=s.promote(onnx.load(c['whole']['file']));whole=w.session(model);ref=s.run(whole,data[None])[0]
        result['output_to_whole']=s.metric(image,ref);result['crop_to_whole']=s.metric(cropped,ref[:,top:top+ch]);result['admitted_55db']=all(x['finite'] and (x['rmse']==0 or (x['db_unit'] is not None and x['db_unit']>=55.)) for x in (result['output_to_whole'],result['crop_to_whole']))
        if a.fixture=='nia1080':
            require(sha(f['B_file'])==f['B_sha256'],'B réel changed');r=np.fromfile(f['B_file'],'<f2').astype(np.float32).reshape(3,ch,width)
            result['diagnostic_vs_B']={'scope':'vs actual B, not parity gate','gpu':s.metric(cropped,r),'whole':s.metric(ref[:,top:top+ch],r)}
        result['status']='completed' if result['admitted_55db'] else 'red-unchanged-gate'
    except Exception as err:
        if a.before:raise
        if 'result' not in locals():result={'case':a.case,'fixture':a.fixture,'cpu_only':True,'build_sha256':sha(b.RESULT)}
        result.update(status='stopped',reason=str(err))
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps({k:result.get(k) for k in ('status','case','fixture','reason','admitted_55db','output_to_whole','crop_to_whole','diagnostic_vs_B')}));return 0 if result['status']=='completed' else 3


if __name__=='__main__':sys.exit(main())
