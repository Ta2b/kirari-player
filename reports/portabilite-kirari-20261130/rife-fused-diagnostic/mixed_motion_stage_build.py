#!/usr/bin/env python3
"""Compile CPU exact motion-private archive tests; reuse six/five already-qualified strict image pieces."""
import argparse
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile

import grid_variant_build as g
import mixed_wide_cpu as wide
import mixed_wide_stage_build as wide_stage
import mixed_motion_cpu as cpu
import mixed_motion_engine as eng

HERE=g.HERE;REPORT=cpu.REPORT;DEST=Path('/dev/shm/kirari-rife-motion-stage-v1');BIN=DEST/'motion-stage-probe';RESULT=REPORT/'stage-build-v1.json'


def main(resume=False):
    assert not RESULT.exists() and not BIN.exists() and DEST.exists()==resume and shutil.disk_usage('/dev/shm').free>1200*1024**2
    build=json.loads(eng.RESULT.read_text());pre=json.loads(wide.RECEIPT.read_text());nia=json.loads(wide.NIA_RECEIPT.read_text())
    archive=eng.DEST/'compile/libkirari_vk_backend.a';assert g.sha(archive)==build['archive']['private_sha256']
    overlay=eng.REPORT/'overlay/src';assert g.sha(overlay/'gpu/vulkan/backend/rife_fused_engine.h')==build['sources']['rife_fused_engine.h']['overlay_sha256']
    if not resume:DEST.mkdir();(DEST/'models').mkdir()
    models=DEST/'models';contracts={};files={};proxy={}
    for case in ('425-1080','422lite-1080'):
        c=pre['contracts'][case];assert g.sha(Path(c['whole']['file']))==c['whole']['sha256']
        for p in c['pieces']:
            for n,h in ((p['source_name'],p['source_sha256']),(p['run_name'],p['run_sha256'])):
                source=wide.DEST/'models'/n;assert g.sha(source)==h
                target=models/n
                if not target.exists():assert not resume;shutil.copy2(source,target)
                assert g.sha(target)==h;files[n]=h
        man=Path(c['manifest_source']);assert g.sha(man)==c['manifest_sha256'] and '\noutput motion\n' in man.read_text()
        if not resume:shutil.copy2(man,models/man.name)
        assert g.sha(models/man.name)==c['manifest_sha256'];files[man.name]=c['manifest_sha256']
        src=wide_stage.DEST/case/'cache/vulkan';cache=DEST/case/'cache/vulkan'
        image=json.loads((wide.REPORT/f'gpu-{case}-nia1080-v1.json').read_text());stress=json.loads((wide.REPORT/f'gpu-{case}-stress1080-v1.json').read_text())
        assert image['status']==stress['status']=='completed' and image['cache_warm_unchanged']
        if not resume:cache.mkdir(parents=True)
        keys={}
        for n,v in image['cache_after'].items():
            assert g.sha(src/n)==v['sha256']
            if not resume:shutil.copy2(src/n,cache/n)
            assert g.sha(cache/n)==v['sha256'];keys[n]=v['sha256']
        assert set(x.name for x in cache.iterdir())==set(keys)
        contracts[case]={'cache_sha256':keys,'image_cache_receipt_sha256':g.sha(wide.REPORT/f'gpu-{case}-nia1080-v1.json')}
        for scene in ('stress1080','nia1080'):
            if not resume:(DEST/case/scene).mkdir()
            assert not list((DEST/case/scene).iterdir())
            pr=REPORT/f'cpu-{case}-{scene}-v1.json';r=json.loads(pr.read_text());assert r['fields_vs_whole']['finite_and_mask_in_unit']
            proxy[case+'/'+scene]={'sha256':g.sha(pr),'admitted_rgb55_proxy':r['admitted_rgb55_proxy']}
    fixtures={'stress1080':pre['fixtures']['stress1080'],'nia1080':nia};assert all(g.sha(p['file'])==p['sha256'] for p in fixtures.values())
    db=json.loads((g.BUILD/'compile_commands.json').read_text());commands={}
    with tempfile.TemporaryDirectory(prefix='kirari-rife-motion-stage-',dir='/dev/shm') as tmp:
        d=Path(tmp);source=(HERE/'stage_probe.inc').read_text();helpers=source[source.index('namespace kirari::gpu::vk::test {'):source.index('TEST_CASE("Diagnostic étage')]
        inc=d/'motion_helpers.inc';inc.write_text(source[:source.index('namespace kirari::gpu::vk {')]+helpers+'} // namespace kirari::gpu::vk::test\n')
        wrapper=d/'motion.cpp';wrapper.write_text(f'#include "{g.BASE/"tests/unit/vk_backend/rife_fused_chain_test.cpp"}"\n#include "{inc}"\n#include "{HERE/"mixed_motion_probe.inc"}"\n')
        objects={}
        for name,src in [('rife_fused_chain_test.cpp',wrapper),('rife_fused_test.cpp',g.BASE/'tests/unit/vk_backend/rife_fused_test.cpp')]:
            spec=next(e for e in db if e['file'].endswith('/'+name) and '/vk_backend/' in e['file']);obj=d/(name+'.o');raw=shlex.split(spec['command']);args=[raw[0],'-I'+str(overlay),'-I'+str(d),'-I'+str(g.BASE/'tests/unit/vk_backend')];i=1
            while i<len(raw):
                a=raw[i];i+=1
                if a=='-o':i+=1;continue
                if a=='-c' or a==spec['file']:continue
                args.append(a.replace(str(g.UP/'src/src'),str(g.BASE/'src')).replace(str(g.UP/'src/tests/support'),str(g.BASE/'tests/support')))
            args+=['-O1','-Werror','-c',str(src),'-o',str(obj)];subprocess.run(args,check=True,cwd=spec['directory'],timeout=120);commands[name]=args;objects[name]=obj
        line=subprocess.check_output(['ninja','-C',str(g.BUILD),'-t','commands','kirari_vk_backend_tests'],text=True).splitlines()[-1];link=shlex.split(line);assert link[:2]==[':','&&'] and link[-2:]==['&&',':'];link=link[2:-2]
        for n,o in objects.items():
            old='tests/unit/vk_backend/CMakeFiles/kirari_vk_backend_tests.dir/'+n+'.o';assert link.count(old)==1;link=[str(o) if a==old else a for a in link]
        stock='src/gpu/vulkan/backend/libkirari_vk_backend.a';assert link.count(stock)==1;link=[str(archive) if a==stock else a for a in link if not a.startswith('-Wl,--dependency-file=')];link[link.index('-o')+1]=str(BIN)
        subprocess.run(link,check=True,cwd=g.BUILD,timeout=120);commands['link']=link
    rec={'scope':'actual motion private strict, exact unchanged image artifacts and source Motion manifests, 1x and geometry-only nearest 2x endpoints, no GPU',
        'binary':str(BIN),'binary_sha256':g.sha(BIN),'private_module_sha256':build['module']['sha256'],'private_archive_sha256':g.sha(archive),
        'models_sha256':files,'contracts':contracts,'cpu_proxies':proxy,'fixture_sha256':{k:v['sha256'] for k,v in fixtures.items()},
        'probe_source_sha256':g.sha(HERE/'mixed_motion_probe.inc'),'commands':commands,'gpu_accessed':False,
        'scope_stop':'owner explicitly permits one real strict 4.25 stress after red CPU 2x proxy; same threshold55 unaltered'}
    rec['scratch_initial_bytes']=sum(p.stat().st_size for p in DEST.rglob('*') if p.is_file());assert rec['scratch_initial_bytes']<128*1024**2
    RESULT.write_text(json.dumps(rec,indent=2)+'\n');print('CPU motion stage PASS',rec['binary_sha256'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--resume-compile',action='store_true');a=p.parse_args();main(a.resume_compile)
