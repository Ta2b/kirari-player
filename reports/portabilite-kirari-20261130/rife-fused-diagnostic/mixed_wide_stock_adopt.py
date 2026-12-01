#!/usr/bin/env python3
"""CPU only, prove actual captured stock artifact's complete shader catalogue and adopt it explicitly."""
import argparse
import json
import subprocess
from pathlib import Path
import hashlib

import mixed_wide_reader_prepare as b
import grid_variant_build as g
from mixed_wide_compare import inventory

ADOPT=b.REPORT/'stock-425-1080-adoption-v1.json'
DIAG=b.REPORT/'stock-425-1080-stress1080-shader-drift-diagnostic-v1.json'


def adoption_file(case):return b.REPORT/f'stock-{case}-adoption-v1.json'
def diagnostic_file(case):return b.REPORT/f'stock-{case}-stress1080-shader-drift-diagnostic-v1.json'


def load_contract(rec,case):
    c=rec['contracts'][case]
    ap,dp=adoption_file(case),diagnostic_file(case)
    if not ap.exists():return c,None
    a=json.loads(ap.read_text());assert a['prepare_sha256']==g.sha(b.REC) and a['diagnostic_sha256']==g.sha(dp)
    assert a['case']==case and a['catalogue_exact'] and a['status']=='adopted-local-stock-after-actual-quality'
    assert all(g.sha(rec['programs'][v]['module'])==a['module_sha256'][v] for v in ('stock','mixed'))
    c['variants']['stock']['cache_sha256']=a['adopted_cache_sha256']
    return c,a


def main(case):
    ap,dp=adoption_file(case),diagnostic_file(case)
    assert not ap.exists();rec=json.loads(b.REC.read_text());c=rec['contracts'][case];diag=json.loads(dp.read_text())
    assert diag['status']=='diagnostic-captured-shader-drift-quality-green' and diag['admitted_55db'] and diag['crop_ring_byte_exact']
    auditor=b.ROOT/'catalog-audit';generated=g.BUILD/'src/gpu/vulkan/backend/kirari_vk_backend_spirv'
    modules={v:Path(rec['programs'][v]['module']) for v in ('stock','mixed')};module_bytes={v:p.read_bytes() for v,p in modules.items()}
    assert all(g.sha(p)==rec['programs'][v]['module_sha256'] for v,p in modules.items())
    audits={};used=set()
    for v in ('stock','mixed'):
        cache=Path(c['variants'][v]['cache']);actual=inventory(cache);expected=diag['cache_after'] if v=='stock' else None
        if expected is not None:assert actual==expected
        else:assert {n:r['sha256'] for n,r in actual.items()}==c['variants'][v]['cache_sha256']
        for path in sorted(cache.glob('*.ajpvk')):
            lines=subprocess.check_output([str(auditor),str(path)],text=True,timeout=10).splitlines()
            status=lines[-1].split('\t');assert status[0:2]==['catalogue_exact','true'] and status[2]==status[3]
            rows={}
            for line in lines[:-1]:
                name,declared,local,count=line.split('\t');assert declared==local
                blob=(generated/(name+'.spv')).read_bytes();assert len(blob)==int(count)*4 and all(blob in z for z in module_bytes.values()),name
                rows[name]={'fnv64':local,'spirv_sha256':hashlib.sha256(blob).hexdigest(),'bytes':len(blob),'present_byte_exact_in_both_module_files':True}
                used.add(name)
            audits[v+'/'+path.name]={'sha256':g.sha(path),'dispatch_shader_hashes':rows}
    assert len(audits)==(7 if case=='425-1080' else 6)
    # Exact same generated core catalog object was linked for stock and private. Check the five private glue
    # shaders separately in mixed DSO (they do not enter individual graph artifact manifests).
    import mixed_wide_engine as eng
    build=json.loads(eng.RESULT.read_text());private={}
    for name,digest in build['shaders'].items():
        p=eng.DEST/'compile'/(name+'.spv');blob=p.read_bytes();assert g.sha(p)==digest and blob in module_bytes['mixed'];private[name]=digest
    assert len(private)==5
    data={'case':case,'status':'adopted-local-stock-after-actual-quality','prepare_sha256':g.sha(b.REC),'diagnostic_sha256':g.sha(dp),
          'catalogue_exact':True,'auditor_sha256':g.sha(auditor),'auditor_source_sha256':g.sha(g.HERE/'mixed_wide_catalog_audit.cpp'),
          'module_sha256':{v:g.sha(p) for v,p in modules.items()},'artifact_audit':audits,'core_shader_count':len(used),'private_glue_shaders':private,
          'old_public_cache_sha256':c['variants']['stock']['cache_sha256'],'adopted_cache_sha256':{n:r['sha256'] for n,r in diag['cache_after'].items()},
          'adopted_inventory':diag['cache_after'],'scope':'old public cache not preserved in private clone; cold local rewrite; actual stress independent quality green; warm Nia and ABBA must not rebuild','gpu_accessed':False}
    ap.write_text(json.dumps(data,indent=2)+'\n');print('CPU catalogue adoption PASS',len(audits),'artifacts',len(used),'core shaders +5 private glue')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--case',choices=('425-1080','422lite-1080'),default='425-1080');main(p.parse_args().case)
