#!/usr/bin/env python3
"""CPU oracle for stock whole-engine witness, same strict model/shape/fixtures as qualified mixed."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import onnx
import mixed_wide_reader_prepare as b
import mixed_wide_cpu as wide
import mixed_wide_stage_build as mixed
import mixed_wide_stock_adopt as adoption
from mixed_wide_compare import inventory
from grid_compare import require,sha
import stage_oracle as s


def main():
    p=argparse.ArgumentParser(description=__doc__);m=p.add_mutually_exclusive_group(required=True);m.add_argument('--before',action='store_true');m.add_argument('--after',action='store_true')
    p.add_argument('--case',choices=('425-1080','422lite-1080'),required=True);p.add_argument('--fixture',choices=('stress1080','nia1080'),required=True);p.add_argument('--capture-log',type=Path);p.add_argument('--check-only',action='store_true');p.add_argument('--diagnose-shader-drift',action='store_true');p.add_argument('--local-catalog-cold',action='store_true');a=p.parse_args()
    require(not a.check_only or a.before,'check-only avant capture seulement')
    rec=json.loads(b.REC.read_text());wide_rec=json.loads(wide.RECEIPT.read_text());c=wide_rec['contracts'][a.case];effective,adopted=adoption.load_contract(rec,a.case);variant=effective['variants']['stock']
    f=json.loads(wide.NIA_RECEIPT.read_text()) if a.fixture=='nia1080' else wide_rec['fixtures'][a.fixture]
    report=b.REPORT;dest=b.ROOT/'stock-stage'/a.case/a.fixture;cache=Path(variant['cache']);pre=report/f'stock-{a.case}-{a.fixture}-pre-v1.json';out=report/f'stock-{a.case}-{a.fixture}-v1.json'
    drift=None
    if a.local_catalog_cold:
        require((a.case,a.fixture)==('422lite-1080','stress1080') and adopted is None and not a.diagnose_shader_drift,'cold local seulement Lite pré-déclaré')
        out=adoption.diagnostic_file(a.case)
        # All nine public shader hashes are known to differ from the actual local catalog.
        old=b.STOCK_CACHE[a.case];audit=subprocess.run([str(b.ROOT/'catalog-audit'),str(old)],text=True,capture_output=True,timeout=10)
        require(sha(old)==b.STOCK_SHA[a.case] and audit.returncode==3 and audit.stdout.splitlines()[-1]=='catalogue_exact\tfalse\t0\t9','catalogue public différent de la preuve pré-déclarée')
        if a.after:drift={'predeclared_local_catalog_cold':True,'public_catalog_audit':audit.stdout.splitlines()}
    if a.diagnose_shader_drift:
        require(a.after and (a.case,a.fixture)==('425-1080','stress1080') and out.is_file(),'diagnostic seulement sur le défaut constaté')
        failure=json.loads(out.read_text());require(failure['status']=='stopped' and failure['reason']=='cache stock strict différent','défaut initial différent')
        drift={'failed_receipt_sha256':sha(out)};out=report/f'stock-{a.case}-{a.fixture}-shader-drift-diagnostic-v1.json'
    require(not out.exists(),'reçu existant, aucun reroll')
    try:
        require(sha(rec['stock_stage_binary'])==rec['stock_stage_binary_sha256'],'binaire stock différent')
        require(sha(rec['programs']['stock']['module'])==rec['programs']['stock']['module_sha256'],'module stock différent')
        current=inventory(cache)
        if drift is None:require({n:v['sha256'] for n,v in current.items()}==variant['cache_sha256'],'cache stock strict différent')
        else:
            old=b.STOCK_CACHE[a.case];new=cache/old.name;require(sha(old)==b.STOCK_SHA[a.case] and sha(new)!=sha(old),'ancien/nouveau artefact inattendu')
            if not a.local_catalog_cold:require(sha(new)=='72905b023bb8f99f1d148b627da868044bafd7426e14e0b61afa0652e3074854','SHA repris différent')
            require(set(current)==set(variant['cache_sha256']) and current['autotune.tsv']['sha256']==variant['cache_sha256']['autotune.tsv'],'autre cache modifié')
            comparison=subprocess.check_output([str(b.INSPECT),str(old),str(new)],text=True,timeout=15).splitlines()
            if a.local_catalog_cold:
                require(len(comparison)==5 and comparison[1]=='graph_same\ttrue' and comparison[2].startswith('choices_same\ttrue\t') and comparison[3].startswith('dispatches_same\ttrue\t') and comparison[4]=='shaders_same\tfalse','Lite: autre changement que le catalogue')
                loc=subprocess.check_output([str(b.ROOT/'catalog-audit'),str(new)],text=True,timeout=10);require(loc.splitlines()[-1].startswith('catalogue_exact\ttrue\t'),'Lite: nouveau catalogue invalide');drift['local_catalog_audit']=loc.splitlines()
            else:require(comparison[1:]==['graph_same\ttrue','choices_same\ttrue\t176\t176','dispatches_same\ttrue\t189\t189','shaders_same\tfalse'],'delta différent')
            drift.update(old_artifact_sha256=sha(old),new_artifact_sha256=sha(new),parser_sha256=sha(b.INSPECT),artifact_comparison=comparison)
        require(sha(c['whole']['file'])==c['whole']['sha256'] and sha(f['file'])==f['sha256'],'modèle/fixture différent')
        mixrec=wide.REPORT/f'gpu-{a.case}-{a.fixture}-v1.json';require(sha(mixrec)==rec['contracts'][a.case]['mixed_quality_receipts'][a.fixture],'témoin mixed changé')
        if a.fixture=='nia1080' and not a.check_only:
            if adopted is not None:require(current==adopted['adopted_inventory'],'cache local adopté modifié avant Nia')
            else:require(json.loads((report/f'stock-{a.case}-stress1080-v1.json').read_text())['status']=='completed','stress stock non qualifié')
        if a.before:
            require(not pre.exists() and not list(dest.iterdir()),'capture/prévol existe déjà')
            if not a.check_only:pre.write_text(json.dumps({'case':a.case,'fixture':a.fixture,'cache_before':current,'prepare_sha256':sha(b.REC),'gpu_accessed':False,'planned_local_catalog_cold':a.local_catalog_cold},indent=2)+'\n')
            print(json.dumps({'preflight':'PASS','case':a.case,'fixture':a.fixture,'stock_cache_artifacts':len(current)-1,'gpu':False,'timeout_s':90,'planned_local_catalog_cold':a.local_catalog_cold,'binary_sha256':rec['stock_stage_binary_sha256']}));return 0
        require(pre.is_file() and a.capture_log and a.capture_log.is_file(),'prévol/journal absent')
        result={'scope':'stock whole RIFE strict Vulkan, same source and independent oracle, CPU analysis only','case':a.case,'fixture':a.fixture,'prepare_sha256':sha(b.REC),'preflight_sha256':sha(pre),'capture_log_sha256':sha(a.capture_log)}
        if adopted is not None:result['local_stock_adoption_sha256']=sha(adoption.adoption_file(a.case))
        before=json.loads(pre.read_text())['cache_before']
        if drift is None:require(before==current,'cache stock a été réécrit');result['cache_sha_inode_mtime_unchanged']=True
        else:result.update(cache_sha_inode_mtime_unchanged=False,shader_drift=drift,cache_before=before,cache_after=current)
        log=a.capture_log.read_text();m=re.search(r'All tests passed \((\d+) assertions in 1 test case\)',log);require(m and '734b8f770247bd1e82eb5a94bb031e31' in log and 'NVIDIA 620.70.06' in log,'journal GPU invalide');result['assertions']=int(m[1])
        h,w=1088,1920;top,ch,cw=f['crop'];sizes={'input.f16':11*h*w*2,'output.f16':3*h*w*2,'crop.f16':3*ch*w*2,'ring.rgba16':ch*w*8}
        require({p.name:p.stat().st_size for p in dest.iterdir()}==sizes,'quatre dumps non conformes');result['raw_sha256']={p.name:sha(p) for p in dest.iterdir()};require(result['raw_sha256']['input.f16']==f['sha256'],'entrée reconstruite différente')
        data=np.fromfile(dest/'input.f16','<f2').astype(np.float32).reshape(11,h,w);raw=np.fromfile(dest/'output.f16','<u2').reshape(3,h,w);crop=np.fromfile(dest/'crop.f16','<u2').reshape(3,ch,w)
        require(np.array_equal(crop,raw[:,top:top+ch]),'crop non exact');image=raw.view('<f2').astype(np.float32);cropped=crop.view('<f2').astype(np.float32)
        require(np.isfinite(image).all(),'sortie non finie');ring=np.full((ch,w,4),65535,dtype='<u2');ring[:,:,:3]=(np.clip(cropped,0.,1.).transpose(1,2,0)*np.float32(65535)+np.float32(.5)).astype('<u2')
        require(np.array_equal(ring,np.fromfile(dest/'ring.rgba16','<u2').reshape(ch,w,4)),'ring non exact');result['crop_ring_byte_exact']=True
        model=s.promote(onnx.load(c['whole']['file']));whole=wide.session(model);ref=s.run(whole,data[None])[0]
        result['output_to_whole']=s.metric(image,ref);result['crop_to_whole']=s.metric(cropped,ref[:,top:top+ch]);result['admitted_55db']=all(q['finite'] and (q['rmse']==0 or(q['db_unit'] is not None and q['db_unit']>=55.)) for q in (result['output_to_whole'],result['crop_to_whole']))
        image_rec=json.loads(mixrec.read_text());mixedfile=mixed.DEST/a.case/a.fixture/'output.f16';require(image_rec['status']=='completed' and sha(mixedfile)==image_rec['raw_sha256']['output.f16'],'capture mixed différente')
        result['mixed_output_to_whole']=image_rec['output_to_whole'];result['stock_vs_mixed']=s.metric(image,np.fromfile(mixedfile,'<f2').astype(np.float32).reshape(image.shape))
        if a.fixture=='nia1080':
            require(sha(f['B_file'])==f['B_sha256'],'B changé');bref=np.fromfile(f['B_file'],'<f2').astype(np.float32).reshape(3,ch,w)
            result['diagnostic_vs_B']={'scope':'not gate','stock':s.metric(cropped,bref),'mixed':image_rec['diagnostic_vs_B']['gpu'],'whole':s.metric(ref[:,top:top+ch],bref)}
        result['status']=('diagnostic-captured-shader-drift-quality-green' if result['admitted_55db'] else 'diagnostic-captured-shader-drift-quality-red') if drift is not None else ('completed' if result['admitted_55db'] else 'red-unchanged-gate')
    except Exception as e:
        if a.before:raise
        if 'result' not in locals():result={'case':a.case,'fixture':a.fixture,'cpu_only':True,'prepare_sha256':sha(b.REC)}
        result.update(status='stopped',reason=str(e))
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps({k:result.get(k) for k in ('status','case','fixture','reason','admitted_55db','output_to_whole','crop_to_whole','mixed_output_to_whole','diagnostic_vs_B')}));return 0 if result['status']=='completed' or (a.local_catalog_cold and result['status']=='diagnostic-captured-shader-drift-quality-green') else 3


if __name__=='__main__':sys.exit(main())
