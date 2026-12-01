#!/usr/bin/env python3
"""CPU build of one B2-lift motion candidate probe, five exact strict pieces reused."""
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile

import grid_variant_build as g
import mixed_wide_cpu as wide
import mixed_wide_stage_build as stage
from mixed_reader_cache_audit import fnv
from mixed_wide_compare import inventory
import mixed_motion_b2_engine as eng

REPORT=eng.REPORT;DEST=g.UP/'rife-motion-b2-stage-v1';BIN=DEST/'motion-b2-stage-probe';RESULT=REPORT/'stage-build-v1.json'
BYTES_PER_CAPTURE=183244800;CAP=600*1024**2
CASE='425-1080'; SCENES=('stress1080','nia1080')


def main():
    assert not RESULT.exists() and not DEST.exists() and shutil.disk_usage(g.UP).free>CAP+512*1024**2
    build=json.loads(eng.RESULT.read_text());row=json.loads(eng.MODEL_REC.read_text());pre=json.loads(wide.RECEIPT.read_text());nia=json.loads(wide.NIA_RECEIPT.read_text())
    image=json.loads((wide.REPORT/f'gpu-{CASE}-nia1080-v1.json').read_text());assert image['status']=='completed' and image['cache_warm_unchanged']
    archive=eng.DEST/'compile/libkirari_vk_backend.a';assert g.sha(archive)==build['archive']['private_sha256']
    overlay=eng.ENGINE_REPORT/'overlay/src';assert g.sha(overlay/'gpu/vulkan/backend/rife_fused_engine.h')==build['sources']['rife_fused_engine.h']['overlay_sha256']
    c=pre['contracts'][CASE];assert g.sha(c['whole']['file'])==c['whole']['sha256']
    DEST.mkdir();models=DEST/'models';models.mkdir();files={}
    for i,p in enumerate(c['pieces']):
        for n,h in ((p['source_name'],p['source_sha256']),(p['run_name'],p['run_sha256'])):
            source=wide.DEST/'models'/n;assert g.sha(source)==h;target=models/n
            if not target.exists():shutil.copy2(source,target)
            assert g.sha(target)==h;files[n]=h
        if i==3:
            assert g.sha(row['run_path'])==row['run_sha256'];shutil.copy2(row['run_path'],models/row['run_name']);files[row['run_name']]=row['run_sha256']
    man=Path(c['manifest_source']);assert g.sha(man)==c['manifest_sha256'] and '\noutput motion\n' in man.read_text();shutil.copy2(man,models/man.name);files[man.name]=c['manifest_sha256']
    src=stage.DEST/CASE/'cache/vulkan';cache=DEST/CASE/'cache/vulkan';cache.mkdir(parents=True)
    old=[n for n in image['cache_after'] if n.startswith(Path(c['pieces'][3]['run_name']).stem+'-')];assert len(old)==1
    for n,v in image['cache_after'].items():
        assert g.sha(src/n)==v['sha256']
        if n!=old[0]:shutil.copy2(src/n,cache/n);assert g.sha(cache/n)==v['sha256']
    existing=inventory(cache);assert len(existing)==6
    device='10de:2782:NVIDIA:620.70.06:9b118180';model=Path(row['run_name']).stem
    key=fnv('|'.join((model,row['run_sha256'],'[1,28,272,480]','false',device,'12','10'))+'|strict');new=model+'-'+key+'.ajpvk'
    assert new not in existing and old[0] not in existing
    fixtures={'stress1080':pre['fixtures']['stress1080'],'nia1080':nia};assert all(g.sha(p['file'])==p['sha256'] for p in fixtures.values())
    for scene in SCENES:(DEST/CASE/scene).mkdir()
    proxy=wide.REPORT/'motion-private/cpu-425-1080-stress1080-b2-fp32-v1.json';assert json.loads(proxy.read_text())['admitted_rgb55_proxy']
    probe=g.replace((g.HERE/'mixed_motion_probe.inc').read_text(),'/dev/shm/kirari-rife-motion-stage-v1',str(DEST))
    probe=g.replace(probe,'rife-fused-vk-mixed-motion-v1:',eng.PREFIX).replace('.rife_motion_425_','.rife_motion_b2_425_')
    probe=probe[:probe.index('TEST_CASE("RIFE4.22 Lite motion strict stress1080"')]+'}  // namespace kirari::gpu::vk::test\n'
    probe_path=REPORT/'probe-v1.inc';probe_path.write_text(probe)
    db=json.loads((g.BUILD/'compile_commands.json').read_text());commands={}
    with tempfile.TemporaryDirectory(prefix='rife-motion-b2-compile-',dir=DEST) as tmp:
        d=Path(tmp);source=(g.HERE/'stage_probe.inc').read_text();helpers=source[source.index('namespace kirari::gpu::vk::test {'):source.index('TEST_CASE("Diagnostic étage')]
        inc=d/'motion_helpers.inc';inc.write_text(source[:source.index('namespace kirari::gpu::vk {')]+helpers+'} // namespace kirari::gpu::vk::test\n')
        wrapper=d/'motion.cpp';wrapper.write_text(f'#include "{g.BASE/"tests/unit/vk_backend/rife_fused_chain_test.cpp"}"\n#include "{inc}"\n#include "{probe_path}"\n')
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
            old_obj='tests/unit/vk_backend/CMakeFiles/kirari_vk_backend_tests.dir/'+n+'.o';assert link.count(old_obj)==1;link=[str(o) if a==old_obj else a for a in link]
        stock='src/gpu/vulkan/backend/libkirari_vk_backend.a';assert link.count(stock)==1;link=[str(archive) if a==stock else a for a in link if not a.startswith('-Wl,--dependency-file=')];link[link.index('-o')+1]=str(BIN)
        subprocess.run(link,check=True,cwd=g.BUILD,timeout=120);commands['link']=link
    rec={'scope':'one 425 1088x1920 strict motion B2 FP32 candidate; same E/B0/B1 FP32 and B3/B4 half, real flow/mask and physical 1x/2x gate55, no GPU',
         'binary':str(BIN),'binary_sha256':g.sha(BIN),'private_module_sha256':build['module']['sha256'],'private_archive_sha256':g.sha(archive),
         'models_sha256':files,'cache_initial':existing,'new_strict_b2_key':new,'excluded_old_half_key':old[0],'source_image_cache_receipt_sha256':g.sha(wide.REPORT/f'gpu-{CASE}-nia1080-v1.json'),
         'cpu_proxy_sha256':g.sha(proxy),'fixture_sha256':{k:v['sha256'] for k,v in fixtures.items()},'probe_source_sha256':g.sha(probe_path),'commands':commands,'gpu_accessed':False,
         'cap_bytes':CAP,'capture_bytes_per_case':BYTES_PER_CAPTURE,'timeout_s':{'cold':300,'warm':90}}
    rec['scratch_initial_bytes']=sum(p.stat().st_size for p in DEST.rglob('*') if p.is_file());assert rec['scratch_initial_bytes']+2*BYTES_PER_CAPTURE+64*1024**2<CAP
    RESULT.write_text(json.dumps(rec,indent=2)+'\n');print('CPU motion B2 stage PASS',rec['binary_sha256'],new)


if __name__=='__main__':main()
