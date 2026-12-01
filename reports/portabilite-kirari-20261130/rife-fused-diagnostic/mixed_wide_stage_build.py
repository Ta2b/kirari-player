#!/usr/bin/env python3
"""CPU compile/relink exact extended private engine into isolated wide qualification harness."""
import json
import argparse
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile

import grid_variant_build as g
import mixed_wide_cpu as wide
import mixed_wide_engine as eng
import mixed_engine_build as eb

HERE=g.HERE;REPORT=wide.REPORT;DEST=Path('/dev/shm/kirari-rife-wide-stage-v1');BIN=DEST/'wide-stage-probe';RESULT=REPORT/'stage-build-v1.json'


def main(resume=False):
    assert not RESULT.exists() and not BIN.exists() and shutil.disk_usage('/dev/shm').free>1024*1024**2
    assert DEST.exists()==resume
    build=json.loads(eng.RESULT.read_text());pre=json.loads(wide.RECEIPT.read_text());nia=json.loads(wide.NIA_RECEIPT.read_text())
    archive=eng.DEST/'compile/libkirari_vk_backend.a';assert g.sha(archive)==build['archive']['private_sha256']
    overlay=eng.REPORT/'overlay/src';assert g.sha(overlay/'gpu/vulkan/backend/rife_fused_engine.h')==build['sources']['rife_fused_engine.h']['overlay_sha256']
    fixtures=pre['fixtures']|{'nia1080':nia};cases={'425-1080':['stress1080','nia1080'],'422lite-1080':['stress1080','nia1080'],'422lite-360':['stress360']}
    checked={}
    for case,scenes in cases.items():
        c=pre['contracts'][case];assert g.sha(Path(c['whole']['file']))==c['whole']['sha256']
        for p in c['pieces']:
            assert g.sha(wide.DEST/'models'/p['source_name'])==p['source_sha256'] and g.sha(wide.DEST/'models'/p['run_name'])==p['run_sha256']
        for s in scenes:
            q=REPORT/f'oracle-{case}-{s}-v1.json';assert json.loads(q.read_text())['admitted_55db'];checked[f'{case}/{s}']=g.sha(q)
            assert g.sha(fixtures[s]['file'])==fixtures[s]['sha256']
    if not resume:DEST.mkdir()
    source=eb.DEST/'qualification/profil/.cache/kirari/engines/vulkan/autotune.tsv';sha=g.sha(source)
    for case,scenes in cases.items():
        cache=DEST/case/'cache/vulkan'
        if not resume:cache.mkdir(parents=True);shutil.copy2(source,cache/'autotune.tsv')
        assert {x.name for x in cache.iterdir()}=={'autotune.tsv'} and g.sha(cache/'autotune.tsv')==sha
        for s in scenes:
            if not resume:(DEST/case/s).mkdir()
            assert not list((DEST/case/s).iterdir())
    db=json.loads((g.BUILD/'compile_commands.json').read_text());commands={}
    with tempfile.TemporaryDirectory(prefix='kirari-rife-wide-stage-',dir='/dev/shm') as tmp:
        d=Path(tmp);source=(HERE/'stage_probe.inc').read_text();helpers=source[source.index('namespace kirari::gpu::vk::test {'):source.index('TEST_CASE("Diagnostic étage')]
        inc=d/'wide_helpers.inc';inc.write_text(source[:source.index('namespace kirari::gpu::vk {')]+helpers+'} // namespace kirari::gpu::vk::test\n')
        wrapper=d/'wide.cpp';wrapper.write_text(f'#include "{g.BASE/"tests/unit/vk_backend/rife_fused_chain_test.cpp"}"\n#include "{inc}"\n#include "{HERE/"mixed_wide_probe.inc"}"\n')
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
    rec={'scope':'actual extended private strict engine, CPU compilation only; cold distinct caches, 1080p synthetic+Nia, Lite360 stress','binary':str(BIN),'binary_sha256':g.sha(BIN),
        'private_module_sha256':build['module']['sha256'],'private_archive_sha256':g.sha(archive),'probe_source_sha256':g.sha(HERE/'mixed_wide_probe.inc'),
        'cpu_oracle_sha256':checked,'initial_autotune_sha256':sha,'cases':cases,'commands':commands,'gpu_accessed':False}
    RESULT.write_text(json.dumps(rec,indent=2)+'\n');print('CPU wide true-engine stage PASS',rec['binary_sha256'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--resume-compile',action='store_true');a=p.parse_args();main(a.resume_compile)
