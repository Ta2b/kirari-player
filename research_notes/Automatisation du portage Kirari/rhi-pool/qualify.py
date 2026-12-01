"""CPU preflight and reserved standalone RHI vs direct Vulkan pool, same actual SPIR-V."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tempfile

import numpy as np

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];BUILD=ROOT/'build/chantier-nvidia';WORK=BUILD/'portable-slang-rhi-20261130'
GLUE=ROOT/'reports/portabilite-kirari-20261130/slang-cubecl/tfix-glue'
sys.path.insert(0,str(GLUE));import fixture
sys.path.insert(0,str(GLUE/'backend-private-corrected-v1'));from qualify_reader import graphics_preflight,snapshot
CASES=((16,16),(22,18),(960,540))


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(ok,why):
    if not ok:raise RuntimeError(why)
def dump(path,obj):
    with Path(path).open('x') as f:json.dump(obj,f,indent=2);f.write('\n')
def record(p):return {'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)}


def shader_check(path,runtime_v13=False):
    subprocess.run(['spirv-val','--target-env','vulkan1.3' if runtime_v13 else 'vulkan1.2',str(path)],check=True,timeout=10)
    text=subprocess.check_output(['spirv-dis',str(path)],text=True)
    bindings=re.findall(r'OpDecorate %(\w+) Binding (\d+)',text);sets=dict(re.findall(r'OpDecorate %(\w+) DescriptorSet (\d+)',text))
    caps=set(re.findall(r'OpCapability (\w+)',text));wanted={'Shader','VulkanMemoryModel'} if runtime_v13 else {'Shader'}
    check(caps==wanted and len(bindings)==3 and {v for _,v in bindings}=={'0','1','2'} and
          all(sets.get(n)=='0' for n,_ in bindings) and re.search(r'OpEntryPoint GLCompute %\w+ "main"',text) and
          'PackHalf2x16' in text and 'UnpackHalf2x16' in text,'shader contract')
    return record(Path(path))


def preflight(create=False,runtime_v13=False):
    manifest=WORK/'pool-fixtures-v1';receipt=HERE/'preflight.json'
    if create:
        check(not manifest.exists() and not receipt.exists(),'fresh fixture preflight');manifest.mkdir()
        prior=GLUE/'host-ratio-prototype/gpu-quality-v1';proofs={}
        check(sha(GLUE/'fixture.py')=='3ef5a26346957714a9141cff48fd927ffd0f9f38648d1650edc8edc0ee34efe3','oracle source')
        for w,h in CASES:
            name=f'{w}x{h}-half';folder=manifest/name;folder.mkdir();shape,raw,packed,_=fixture.arrays(w,h,True)
            for fn,data in (('shape.u32',shape),('input.f16',raw),('packed.ref.f16',packed),('pool.ref.f16',packed[:3*w*h])):data.tofile(folder/fn)
            historical=json.loads((prior/name/'fixture.json').read_text())['sha256']
            check(all(sha(folder/fn)==digest for fn,digest in historical.items()),'fixture historique non identique')
            proofs[name]={fn:record(folder/fn) for fn in ('shape.u32','input.f16','packed.ref.f16','pool.ref.f16')}
        cpu=shader_check(WORK/'pool-cpu-v3.spv');rhi=record(WORK/'pool_rhi-v2');direct=record(WORK/'pool_direct');wheel=WORK/'preflight-receipt.json'
        check(json.loads(wheel.read_text())['gpu'] is False,'runtime RHI proof')
        contract={'gpu':False,'scope':'standalone Vulkan own RHI versus direct SPIR-V, not CUDA source translation, no Kirari queue adoption claim',
                  'runtime_proof_sha256':sha(wheel),'libs':{'libsgl':record(WORK/'wheel/slangpy/libsgl.so'),'slang':record(WORK/'wheel/slangpy/libslang-compiler.so.0.2026.12')},
                  'source':record(HERE/'pool.slang'),'rhi_source':record(HERE/'pool_rhi.cpp'),'direct_source':record(HERE/'pool_direct.cpp'),
                  'cpu_spv':cpu,'rhi':rhi,'direct':direct,'fixtures':proofs,'cases':[f'{w}x{h}-half' for w,h in CASES],
                  'benchmark_schedule':['direct','rhi','rhi','direct'],'samples_per_batch':32,'batches_per_arm':2,'scratch_budget_bytes':120*1024**2}
        dump(receipt,contract);return contract
    c=json.loads(receipt.read_text())
    for r in [c['source'],c['rhi_source'],c['direct_source'],c['cpu_spv'],c['rhi'],c['direct'],*c['libs'].values(),*[i for v in c['fixtures'].values() for i in v.values()]]:
        check(Path(r['path']).stat().st_size==r['bytes'] and sha(r['path'])==r['sha256'],'prévol artefact changé')
    check(c['runtime_proof_sha256']==sha(WORK/'preflight-receipt.json'),'runtime proof')
    shader_check(Path(c['cpu_spv']['path']))
    if runtime_v13:
        path=HERE/'continuation-v13.json';v=json.loads(path.read_text());first=HERE/'gpu-v1'
        check(not v['gpu'] and v['original_preflight_sha256']==sha(receipt) and
              v['first_result_sha256']==sha(first/'quality-rhi-16x16-half.raw-result.json') and v['first_log_sha256']==sha(first/'quality-rhi-16x16-half.log'),'first RHI proof')
        for r in [v['actual_runtime_spv'],v['direct'],v['first_result']['output'],*[p['overlay'] for p in v['headers'].values()]]:
            check(sha(r['path'])==r['sha256'],'continuation artifact')
        shader_check(Path(v['actual_runtime_spv']['path']),True)
        c['direct']=v['direct'];c['runtime_v13']=True;c['continuation_sha256']=sha(path);c['prior_rhi_first']=v['first_result'];c['actual_runtime_spv']=v['actual_runtime_spv']
    return c


def run(out,c):
    check(out.parent==HERE and not out.exists() and shutil.disk_usage(BUILD).free>1024**3,'sortie/espace privé')
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as a,(ROOT/'build/chantier-nvidia/rtx.lock').open('rb') as b:
        for lock in (a,b):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir();dump(out/'contract.json',c);graphics_preflight(out);snapshot(out/'gpu-before.csv')
        td=Path(tempfile.mkdtemp(dir=BUILD,prefix='kirari-rhi-pool.'));dump(out/'scratch.json',{'path':str(td)})
        env={k:v for k,v in os.environ.items() if not k.startswith('KIRARI_AB_') and k not in ('LD_PRELOAD','LD_AUDIT')}
        env.update(VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json',VK_DRIVER_FILES='/usr/share/vulkan/icd.d/nvidia_icd.json',
                   XDG_CACHE_HOME=str(td/'xdg'),__GL_SHADER_DISK_CACHE_PATH=str(td/'nv'))
        actual_spv=Path(c['actual_runtime_spv']['path']) if c.get('runtime_v13') else None;rows={}
        if actual_spv is not None:
            rows['quality-rhi-16x16-half']={**c['prior_rhi_first'],'queue_family':0,'queue_index':0,'reused_mechanical_v1_proof':True}
        def phase(label,which,case,mode):
            nonlocal actual_spv
            data=c['fixtures'][case];x=data['input.f16']['path'];shape=data['shape.u32']['path'];ref=data['pool.ref.f16']['path'];raw=td/(label+'.f16');spv=td/(label+'.spv')
            if which=='rhi':
                argv=[c['rhi']['path'],'run',c['source']['path'],x,shape,ref,str(raw),str(spv),mode]
                if actual_spv is not None:argv.append(str(actual_spv))
            else:
                check(actual_spv is not None,'source RHI SPIRV not yet emitted')
                argv=[c['direct']['path'],str(actual_spv),x,shape,ref,str(raw),mode]
            dump(out/(label+'.command.json'),argv);snapshot(out/(label+'.gpu-before.csv'))
            with (out/(label+'.log')).open('wb') as f:
                try:code=subprocess.run(argv,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=60).returncode
                except subprocess.TimeoutExpired:code=124;f.write(b'\nTIMEOUT\n')
            snapshot(out/(label+'.gpu-after.csv'));log=(out/(label+'.log')).read_text(errors='replace');row={'returncode':code,'case':case,'route':which,'mode':mode}
            if raw.exists():row['output']=record(raw)
            if spv.exists():row['spv']=record(spv)
            dump(out/(label+'.raw-result.json'),row)
            check(code==0 and row.get('output',{}).get('sha256')==data['pool.ref.f16']['sha256'] and 'QUALITY exact' in log,'pool bit-exact/route mismatch')
            if which=='rhi':
                shader_check(spv,bool(c.get('runtime_v13')))
                if actual_spv is None:actual_spv=spv
                else:check(sha(actual_spv)==sha(spv),'RHI runtime SPIRV changed')
            queue=re.findall(r'^queue\t(\d+)\t0$',log,re.M);check(queue and (len(queue)==1 if mode!='adopt' else len(queue)==2 and len(set(queue))==1),'queue identity')
            row['queue_family']=int(queue[0]);row['queue_index']=0
            if mode=='bench':
                rows_time={}
                for pass_id in (1,2):
                    samples=[float(v) for v in re.findall(rf'^gpu_us_{pass_id}\t(\S+)$',log,re.M)]
                    check(len(samples)==32 and all(v>0 for v in samples),'32 timestamp samples')
                    rows_time[str(pass_id)]={'gpu_p50_us':statistics.median(samples),'gpu_p95_us':sorted(samples)[30],'samples_us':samples}
                row['timing']=rows_time
                if which=='rhi':row['batch_service_us']=[float(v) for v in re.findall(r'^batch_service_us\t(\S+)$',log,re.M)]
            if mode=='adopt':check('ADOPT native device, queue0, and 3 buffers exact' in log and 'ADOPT exact dispatch; owner readback' in log,'adoption no-copy identity')
            row['scratch_bytes']=sum(p.stat().st_size for p in td.rglob('*') if p.is_file());check(row['scratch_bytes']<=c['scratch_budget_bytes'],'scratch >120MiB')
            dump(out/(label+'.result.json'),row);rows[label]=row;print(label,'PASS',row.get('timing',{}),flush=True)
        try:
            for name in c['cases']:
                if 'quality-rhi-'+name not in rows:phase('quality-rhi-'+name,'rhi',name,'quality')
                phase('quality-direct-'+name,'direct',name,'quality')
                check(rows['quality-rhi-'+name]['queue_family']==rows['quality-direct-'+name]['queue_family'],'different queue family, perf not comparable')
            for i,which in enumerate(c['benchmark_schedule'],1):phase(f'bench-{i}-{which}',which,'960x540-half','bench')
            # Optional queue0 adoption is exercised only after own/direct quality and timings are complete.
            phase('adopt-16x16','rhi','16x16-half','adopt')
            dump(out/'summary.json',{'complete':True,'actual_spv':record(actual_spv),'rows':rows,'scratch':str(td),'scope':c['scope']})
        finally:snapshot(out/'gpu-after.csv')


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--prepare',action='store_true');a.add_argument('--local-authorized',action='store_true');a.add_argument('--runtime-v13',action='store_true');a.add_argument('--out',type=Path);v=a.parse_args();c=preflight(v.prepare,v.runtime_v13)
    if v.local_authorized:check(v.out is not None and not v.prepare,'new run');run(v.out.resolve(),c)
    else:print('CPU PASS exact historical fixtures, real RHI binary and SPIRV contract, no GPU')
