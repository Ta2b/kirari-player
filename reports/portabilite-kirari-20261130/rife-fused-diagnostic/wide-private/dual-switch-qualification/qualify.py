#!/usr/bin/env python3
"""One backend/context, six historical qualified contracts, eight generations; CPU prepare/GPU opt-in."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent;WIDE=HERE.parent;RIFE=WIDE.parent;REPORT=RIFE.parent;ROOT=REPORT.parents[1]
UP=ROOT/'build/chantier-nvidia/upgrade-11.5-20261130';BASE=UP/'rc115-stack-only-candidate';BUILD=UP/'build'
DUAL=WIDE/'dual-engine-private';DEST=UP/'rife-dual-switch-qualification-v1';BIN=DEST/'dual-switch-probe';PRE=HERE/'preflight-v1.json'
OLDI=Path('/dev/shm/kirari-rife-wide-stage-v1');OLDC=Path('/dev/shm/kirari-rife-wide-cpu-v1');OLDM=UP/'rife-motion-b2-stage-v1'
MODULE=UP/'rife-dual-engine-private-v1/kirari_backend_vulkan.so';ARCHIVE=MODULE.parent/'compile/libkirari_vk_backend.a'
CASE=('425-1080','422lite-1080');SCENE=('stress1080','nia1080')


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(path):return json.loads(Path(path).read_text())
def dump(path,value):
    with Path(path).open('x') as out:json.dump(value,out,indent=2,allow_nan=False);out.write('\n')
def need(condition,reason):
    if not condition:raise RuntimeError(reason)
def entry(path,digest):
    p=Path(path);need(sha(p)==digest,'SHA '+str(p));return {'path':str(p),'sha256':digest,'bytes':p.stat().st_size}
def copy_checked(source,dest,digest):
    entry(source,digest)
    if not dest.exists():shutil.copyfile(source,dest)
    entry(dest,digest)
def inventory(cache):
    return {p.name:{'sha256':sha(p),'bytes':p.stat().st_size,'inode':p.stat().st_ino,'mtime_ns':p.stat().st_mtime_ns} for p in sorted(cache.iterdir()) if p.is_file() and (p.suffix=='.ajpvk' or p.name=='autotune.tsv')}


def identity():
    b=read(DUAL/'build-v1.json');a=read(DUAL/'key-audit-v1.json')
    need(not b['gpu_accessed'] and not a['gpu_accessed'] and a['build_sha256']==sha(DUAL/'build-v1.json'),'CPU module proof')
    need(sha(MODULE)==b['module']['sha256']=='6a27953da996e4afdaa40b065256c34e91e34a5103bf584f1855a83e2991cc23','module')
    need(sha(ARCHIVE)==b['archive']['private_sha256'] and len(b['shaders'])==6,'archive/blobs')
    for name,i in b['sources'].items():
        path=DUAL/'overlay/src/gpu/vulkan/backend'/name
        if path.is_file():need(sha(path)==i['overlay_sha256'],'dual overlay '+name)
    compute=BUILD/'src/gpu/vulkan/compute/libkirari_vk_compute.a'
    need(str(MODULE) in b['commands']['link'] and 'src/gpu/vulkan/compute/libkirari_vk_compute.a' in b['commands']['link'],'local catalogue link')
    return b,a,compute


def assets(a):
    prior=read(WIDE/'prepare-v1.json');nia=read(WIDE/'nia1080-fixture-v1.json');motion_stage=read(WIDE/'motion-b2-private/stage-build-v1.json')
    models=DEST/'models';models.mkdir(exist_ok=True);cache=DEST/'cache/vulkan';cache.mkdir(parents=True,exist_ok=True)
    model_files={};seeds={};proofs={};raw={}
    def mod(source,name,digest):
        copy_checked(source,models/name,digest);model_files[name]=digest
    for name,digest in motion_stage['models_sha256'].items():mod(OLDM/'models'/name,name,digest)
    for case in CASE:
        c=prior['contracts'][case];entry(c['whole']['file'],c['whole']['sha256'])
        for p in c['pieces']:
            for name,digest in ((p['source_name'],p['source_sha256']),(p['run_name'],p['run_sha256'])):mod(OLDC/'models'/name,name,digest)
        stem=Path(c['manifest_source']).name;image=OLDC/'models'/stem.replace('-motion.rifefused','-image.rifefused')
        source=Path(c['manifest_source']);entry(source,c['manifest_sha256']);need(source.read_text().replace('output motion\n','output image\n')==image.read_text(),'manifest image exact mode only')
        mod(image,image.name,sha(image))
        for scene in SCENE:
            path=WIDE/f'gpu-{case}-{scene}-v1.json';row=read(path)
            need(row['status']=='completed' and row['admitted_55db'] and row['crop_ring_byte_exact'],'historical image oracle')
            name=f'{case}/image/{scene}';proofs[name]=sha(path);raw[name]={k:entry(OLDI/case/scene/k,v) for k,v in row['raw_sha256'].items()}
        an=read(WIDE/f'gpu-{case}-nia1080-v1.json')['cache_after']
        for n,i in an.items():
            if n.endswith('.ajpvk'):
                path=OLDI/case/'cache/vulkan'/n;seeds[n]=entry(path,i['sha256'])
    for scene in SCENE:
        path=WIDE/'motion-b2-private'/f'gpu-425-1080-{scene}-v1.json';row=read(path)
        need(row['status']=='completed' and row['admitted_55db'] and row['ring1_exact'] and row['finish_teacher_gate55'],'historical motion oracle')
        name=f'425-1080/motion/{scene}';proofs[name]=sha(path);raw[name]={k:entry(OLDM/'425-1080'/scene/k,v) for k,v in row['raw_sha256'].items()}
    mc=read(WIDE/'motion-b2-private/gpu-425-1080-nia1080-v1.json')['cache_after']
    for n,i in mc.items():
        path=OLDM/'425-1080/cache/vulkan'/n
        if n in seeds:need(seeds[n]['sha256']==i['sha256'],'shared cache not exact')
        seeds[n]=entry(path,i['sha256'])
    for j,row in a['4251080_actual_cache_identity'].items():
        need(seeds[row['image_key']]['sha256']==row['image_sha256'] and seeds[row['motion_key']]['sha256']==row['motion_sha256'],'dual key proof')
        need(row['shared_exact']==(j!='3'),'mode B2 distinct only')
    need(len(seeds)==13 and len([n for n in seeds if n.endswith('.ajpvk')])==12,'seven 425 + five Lite, one motion autotune')
    for n,i in seeds.items():copy_checked(i['path'],cache/n,i['sha256'])
    need(set(inventory(cache))==set(seeds),'unexpected partial cache')
    fixtures={'stress1080':entry(prior['fixtures']['stress1080']['file'],prior['fixtures']['stress1080']['sha256']), 'nia1080':entry(nia['file'],nia['sha256'])}
    return {'models':model_files,'seed_sources':seeds,'cache_initial':inventory(cache),'fixtures':fixtures,'historical_proofs':proofs,'historical_raw':raw}


def compile_probe(resume=False):
    suffix='-v2' if resume else '';overlay=DUAL/'overlay/src';d=DEST/('compile'+suffix);d.mkdir();source=(RIFE/'stage_probe.inc').read_text()
    helper=source[source.index('namespace kirari::gpu::vk::test {'):source.index('TEST_CASE("Diagnostic étage')]
    inc=d/'stage_helpers.inc';inc.write_text(source[:source.index('namespace kirari::gpu::vk {')]+helper+'} // namespace kirari::gpu::vk::test\n')
    wrapper=d/'dual.cpp';wrapper.write_text(f'#include "{BASE}/tests/unit/vk_backend/rife_fused_chain_test.cpp"\n#include "{inc}"\n#include "{HERE}/dual_switch_probe.inc"\n')
    db=read(BUILD/'compile_commands.json');commands={};objs={};env=dict(os.environ,CUDA_VISIBLE_DEVICES='',TMPDIR=str(d))
    for n,src in (('rife_fused_chain_test.cpp',wrapper),('backend_rig.cpp',BASE/'tests/unit/vk_backend/backend_rig.cpp')):
        spec=next(x for x in db if x['file'].endswith('/'+n) and '/vk_backend/' in x['file']);obj=d/(n+'.o');raw=shlex.split(spec['command']);args=[raw[0],'-I'+str(overlay),'-I'+str(d),'-I'+str(BASE/'tests/unit/vk_backend')];i=1
        while i<len(raw):
            v=raw[i];i+=1
            if v=='-o':i+=1;continue
            if v=='-c' or v==spec['file']:continue
            if v.startswith('-DKIRARI_RIFE_MODEL_DIR='):v='-DKIRARI_RIFE_MODEL_DIR="'+str(UP/'cert-exact-stage/stage/models/rife')+'"'
            args.append(v.replace(str(UP/'src/src'),str(BASE/'src')).replace(str(UP/'src/tests/support'),str(BASE/'tests/support')))
        args+=['-DKIRARI_DUAL_SWITCH_ROOT="'+str(DEST)+'"','-DKIRARI_DUAL_MOTION_REFERENCE="'+str(OLDM)+'"','-O1','-Werror','-c',str(src),'-o',str(obj)]
        with (HERE/(n+'.compile'+suffix+'.log')).open('x') as log:subprocess.run(args,cwd=spec['directory'],env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120)
        commands[n]=args;objs[n]=obj
    raw=shlex.split(subprocess.check_output(['ninja','-C',str(BUILD),'-t','commands','kirari_vk_backend_tests'],text=True).splitlines()[-1]);need(raw[:2]==[':','&&'] and raw[-2:]==['&&',':'],'link form');link=raw[2:-2]
    mapping={'tests/unit/vk_backend/CMakeFiles/kirari_vk_backend_tests.dir/'+n+'.o':str(o) for n,o in objs.items()};mapping['src/gpu/vulkan/backend/libkirari_vk_backend.a']=str(ARCHIVE)
    need(all(link.count(n)==1 for n in mapping),'link closure');keep=set(mapping)|{'tests/unit/vk_backend/CMakeFiles/kirari_vk_backend_tests.dir/net_rig.cpp.o'}
    link=[mapping.get(v,v) for v in link if not v.startswith('-Wl,--dependency-file=') and (not v.startswith('tests/unit/vk_backend/CMakeFiles/') or v in keep)]
    link[link.index('-o')+1]=str(BIN)
    with (HERE/('link'+suffix+'.log')).open('x') as log:subprocess.run(link,cwd=BUILD,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120)
    commands['link']=link
    listing=subprocess.check_output([str(BIN),'--list-tests','[.rife_dual_switch_quality]'],text=True,timeout=10);need('Dual RIFE strict source and mode generations' in listing,'test list');(HERE/'test-list.log').write_text(listing)
    return {'binary_sha256':sha(BIN),'commands':commands,'probe_source_sha256':sha(HERE/'dual_switch_probe.inc')}


def prepare(resume=False):
    need(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not PRE.exists() and not BIN.exists() and shutil.disk_usage(UP).free>2*1024**3,'CPU preparation only/space')
    b,a,compute=identity()
    if resume:need(DEST.exists() and (DEST/'compile').exists() and 'rife_crop' in (HERE/'rife_fused_chain_test.cpp.compile.log').read_text(),'prior compiler-only missing include')
    else:need(not DEST.exists(),'destination exists');DEST.mkdir()
    payload=assets(a);payload.update(compile_probe(resume));payload.update(module_sha256=sha(MODULE),archive_sha256=sha(ARCHIVE),compute_sha256=sha(compute),build_sha256=sha(DUAL/'build-v1.json'),key_audit_sha256=sha(DUAL/'key-audit-v1.json'),gpu=False)
    dump(PRE,payload);print('CPU dual preflight PASS',payload['binary_sha256'])


def check():
    b,a,compute=identity();r=read(PRE);need(sha(BIN)==r['binary_sha256'] and sha(compute)==r['compute_sha256'],'binary/catalogue changed')
    need(inventory(DEST/'cache/vulkan')==r['cache_initial'],'cache already changed')
    for n,h in r['models'].items():entry(DEST/'models'/n,h)
    for v in r['fixtures'].values():entry(v['path'],v['sha256'])
    for group in r['historical_raw'].values():
        for v in group.values():entry(v['path'],v['sha256'])
    need(not (HERE/'quality-v1.json').exists() and not (HERE/'quality-v1.log').exists(),'no reroll')
    return r


def run():
    r=check();log=HERE/'quality-v1.log';telemetry=HERE/'quality-v1-telemetry';out=HERE/'quality-v1.json';result={'scope':'real local dual backend, same context, eight generations, old independently qualified bytes','preflight_sha256':sha(PRE),'gpu':True}
    tfix=REPORT/'slang-cubecl/tfix-glue/backend-private-corrected-v1';sys.path.insert(0,str(tfix));import qualify_reader as q
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as x,(ROOT/'build/chantier-nvidia/rtx.lock').open('rb') as y:
        for lock in (x,y):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        telemetry.mkdir();q.graphics_preflight(telemetry);q.snapshot(telemetry/'before.csv')
        try:
            env={k:v for k,v in os.environ.items() if not k.startswith('KIRARI_AB_') and k not in ('LD_PRELOAD','LD_AUDIT')}
            env.update(VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json',VK_DRIVER_FILES='/usr/share/vulkan/icd.d/nvidia_icd.json',KIRARI_AB_RIFE_VK_GRID_DUAL_PRIVATE='1',TMPDIR=str(DEST))
            with log.open('x') as stream:subprocess.run([str(BIN),'[.rife_dual_switch_quality]'],env=env,stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=180)
            text=log.read_text();m=re.search(r'All tests passed \((\d+) assertions in 1 test case\)',text)
            need(m and '734b8f770247bd1e82eb5a94bb031e31' in text and 'NVIDIA 620.70.06' in text,'GPU terminal identity')
            epochs=re.findall(r'^DUAL_EPOCH_PASS (\d+) (.+)$',text,re.M);need([int(i) for i,_ in epochs]==list(range(1,9)) and 'DUAL_CROSSED_KEYS_REFUSED image-motion / motion-image' in text,'epochs/cross guards')
            current=inventory(DEST/'cache/vulkan');need(current==r['cache_initial'],'warm plans/autotune changed')
            for n,h in r['models'].items():entry(DEST/'models'/n,h)
            result.update(status='completed',assertions=int(m[1]),epochs=epochs,cache_after=current,historical_raw_exact=True,all_generations=True)
        except Exception as err:result.update(status='stopped',reason=str(err))
        finally:q.snapshot(telemetry/'after.csv')
        if log.exists():result['log_sha256']=sha(log)
        dump(out,result);print(json.dumps({k:result.get(k) for k in ('status','assertions','epochs','reason')}));return 0 if result['status']=='completed' else 3


def perf_check():
    b,a,compute=identity();p=read(PRE);q=read(HERE/'quality-v1.json')
    need(q['status']=='completed' and q['historical_raw_exact'] and q['all_generations'] and len(q['epochs'])==8,'quality prerequisite')
    need(inventory(DEST/'cache/vulkan')==q['cache_after']==p['cache_initial'] and sha(compute)==p['compute_sha256'],'cache/catalogue changed')
    for n,h in p['models'].items():entry(DEST/'models'/n,h)
    n=p['fixtures']['nia1080'];entry(n['path'],n['sha256'])
    for route in ('image','motion'):
        for i in p['historical_raw'][f'425-1080/{route}/nia1080'].values():entry(i['path'],i['sha256'])
    return p,q


def prepare_perf():
    need(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not (HERE/'perf-preflight-v1.json').exists(),'CPU only')
    p,q=perf_check();d=DEST/'compile-perf';d.mkdir();binary=DEST/'dual-service-probe';obj=d/'dual-service.o';wrapper=d/'service.cpp'
    old=list(p['commands']['rife_fused_chain_test.cpp']);oldobj=old[old.index('-o')+1];oldsource=old[old.index('-c')+1];helper=Path(oldsource).parent/'stage_helpers.inc'
    wrapper.write_text(f'#include "{BASE}/tests/unit/vk_backend/rife_fused_chain_test.cpp"\n#include "{helper}"\n#include "{HERE}/dual_switch_probe.inc"\n#include "{HERE}/dual_service_probe.inc"\n')
    cmd=[str(wrapper) if a==oldsource else str(obj) if a==oldobj else a for a in old];env=dict(os.environ,CUDA_VISIBLE_DEVICES='',TMPDIR=str(d))
    with (HERE/'perf-compile.log').open('x') as out:subprocess.run(cmd,cwd=BUILD,env=env,stdout=out,stderr=subprocess.STDOUT,check=True,timeout=120)
    link=[str(obj) if a==oldobj else str(binary) if a==str(BIN) else a for a in p['commands']['link']]
    with (HERE/'perf-link.log').open('x') as out:subprocess.run(link,cwd=BUILD,env=env,stdout=out,stderr=subprocess.STDOUT,check=True,timeout=120)
    record={'gpu':False,'quality_sha256':sha(HERE/'quality-v1.json'),'module_sha256':sha(MODULE),'binary':str(binary),'binary_sha256':sha(binary),'compile':cmd,'link':link,
            'scope':'real 425 Nia, resident input+fresh full pair engine+1x ring completion service; not raw GPU timestamp, no host copies in timed interval','warmups_each':5,'blocks':['image','motion','motion','image','motion','image','image','motion'],'samples_per_block':7}
    dump(HERE/'perf-preflight-v1.json',record);print('CPU perf PASS',record['binary_sha256'])


def run_perf():
    p,q=perf_check();pre=read(HERE/'perf-preflight-v1.json');need(pre['quality_sha256']==sha(HERE/'quality-v1.json') and sha(pre['binary'])==pre['binary_sha256'],'perf identity')
    log=HERE/'perf-gpu-v1.log';out=HERE/'perf-gpu-v1.json';telemetry=HERE/'perf-gpu-v1-telemetry';need(not log.exists() and not out.exists(),'no reroll')
    tfix=REPORT/'slang-cubecl/tfix-glue/backend-private-corrected-v1';sys.path.insert(0,str(tfix));import qualify_reader as h
    result={'scope':pre['scope'],'preflight_sha256':sha(HERE/'perf-preflight-v1.json'),'gpu':True,'desktop_active':True}
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as x,(ROOT/'build/chantier-nvidia/rtx.lock').open('rb') as y:
        for lock in (x,y):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        telemetry.mkdir();h.graphics_preflight(telemetry);h.snapshot(telemetry/'before.csv')
        try:
            env={k:v for k,v in os.environ.items() if not k.startswith('KIRARI_AB_') and k not in ('LD_PRELOAD','LD_AUDIT')}
            env.update(VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json',VK_DRIVER_FILES='/usr/share/vulkan/icd.d/nvidia_icd.json',KIRARI_AB_RIFE_VK_GRID_DUAL_PRIVATE='1',TMPDIR=str(DEST))
            with log.open('x') as stream:subprocess.run([pre['binary'],'[.rife_dual_service_1x]'],env=env,stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=90)
            text=log.read_text();m=re.search(r'All tests passed \((\d+) assertions in 1 test case\)',text);need(m and 'DUAL_SERVICE_FINAL_RING_EXACT' in text and '734b8f770247bd1e82eb5a94bb031e31' in text,'perf quality terminal')
            rows=[(int(i),route,int(n),float(ms)) for i,route,n,ms in re.findall(r'^DUAL_SERVICE (\d+) (image|motion) (\d+) (\d+\.\d+)$',text,re.M)]
            need(len(rows)==56 and [(i,route,n) for i,route,n,_ in rows]==[(i,r,n) for i,r in enumerate(pre['blocks']) for n in range(7)],'perf rows/order')
            def quantile(v,p):
                v=sorted(v);x=(len(v)-1)*p;i=int(x);j=min(i+1,len(v)-1);return v[i]+(x-i)*(v[j]-v[i])
            summary={r:{'samples':len(vals),'p50_ms':quantile(vals,.5),'p95_ms':quantile(vals,.95),'p99_ms':quantile(vals,.99)} for r in ('image','motion') for vals in [[ms for _,route,_,ms in rows if route==r]]}
            need(inventory(DEST/'cache/vulkan')==q['cache_after'],'perf cache changed')
            result.update(status='completed',assertions=int(m[1]),samples=rows,summary=summary,ring_exact_before_after=True,cache_unchanged=True)
        except Exception as err:result.update(status='stopped',reason=str(err))
        finally:h.snapshot(telemetry/'after.csv')
        if log.exists():result['log_sha256']=sha(log)
        dump(out,result);print(json.dumps({k:result.get(k) for k in ('status','summary','reason')}));return 0 if result['status']=='completed' else 3


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepare',action='store_true');p.add_argument('--resume-compile',action='store_true');p.add_argument('--local-authorized',action='store_true');p.add_argument('--prepare-perf',action='store_true');p.add_argument('--local-perf-authorized',action='store_true');a=p.parse_args()
    if a.prepare:need(not a.local_authorized,'CPU preparation only');prepare(a.resume_compile)
    elif a.prepare_perf:need(not a.local_perf_authorized,'CPU only');prepare_perf()
    elif a.local_perf_authorized:sys.exit(run_perf())
    elif a.local_authorized:sys.exit(run())
    else:check();print('CPU dual preflight PASS, no GPU')
