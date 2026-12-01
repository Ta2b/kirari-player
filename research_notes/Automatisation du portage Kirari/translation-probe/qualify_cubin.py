"""CPU preflight, then exact SYCLomatic AOT CUDA cubin vs native CUDA under reservation.

No SYCL runtime on RTX (adapter absent); this tests device code, not API/runtime portability.
"""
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

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];BUILD=ROOT/'build/chantier-nvidia';WORK=BUILD/'portable-syclomatic-pool-20261130';CODE=WORK/'dpcpp-codegen-v1'
RHI=HERE.parent/'rhi-pool/preflight.json';DPCPP=BUILD/'portable-toolchains-v1/dpcpp'
sys.path.insert(0,str(ROOT/'reports/portabilite-kirari-20261130/slang-cubecl/tfix-glue/backend-private-corrected-v1'))
from qualify_reader import graphics_preflight,snapshot
SYCL_SYMBOL='_ZTSZ11launch_poolPKN4sycl3_V16detail9half_impl4halfEPS3_iiPNS0_5queueEEUlNS0_7nd_itemILi3EEEE_'
NATIVE_SYMBOL='_Z11pool_kernelPK6__halfPS_ii'


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(ok,why):
    if not ok:raise RuntimeError(why)
def dump(path,obj):
    with Path(path).open('x') as f:json.dump(obj,f,indent=2);f.write('\n')
def record(p):return {'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)}


def sass(path):
    text=subprocess.check_output(['/opt/cuda/bin/cuobjdump','-sass',str(path)],text=True,timeout=10)
    values=re.findall(r'/\*[0-9a-f]{4}\*/\s+([^/]+?)\s+/\* (0x[0-9a-f]+) \*/',text)
    return {'instructions':len(values),'sha256_normalized':hashlib.sha256(repr(values).encode()).hexdigest()}


def preflight():
    receipt=json.loads((WORK/'cuda129/receipt.json').read_text());source=WORK/'cuda129/translated/pool.dp.cpp';original=WORK/'cuda129/input/pool.cu'
    check(receipt['migration_exit']==0 and sha(source)==receipt['outputs']['translated/pool.dp.cpp'] and sha(original)==receipt['input_sha256'],'translated source changed')
    spir=CODE/'pool.spv';subprocess.run(['spirv-val','--target-env','spv1.4',str(spir)],check=True)
    dis=subprocess.check_output(['spirv-dis',str(spir)],text=True);check('OpMemoryModel Physical64 OpenCL' in dis and 'OpEntryPoint Kernel' in dis and 'launch_pool' in dis and 'FPRoundingMode RTE' in dis,'actual SPIR64 kernel')
    vulkan=subprocess.run(['spirv-val','--target-env','vulkan1.2',str(spir)],capture_output=True,text=True);check(vulkan.returncode!=0 and 'Capability Addresses' in vulkan.stderr,'unexpected shader environment')
    ptx=CODE/'sycl_pool_host-sycl-nvptx64-nvidia-cuda-sm_89-b9d611.s';text=ptx.read_text();entry=text.split('.weak .entry '+SYCL_SYMBOL+'(',1)[1].split(')',1)[0]
    check(re.findall(r'\.param\s+\.(u\d+)',entry)==['u64','u64','u32','u32'] and '.target sm_89' in text and
          text.count('cvt.rn.f16.f32')==3 and text.count('mul.rn.f32')==3 and text.count('add.rn.f32')==9 and
          '%ctaid.x' in text and '%ctaid.y' in text and '%tid.x' in text and '%tid.y' in text,'device code/ABI')
    # Actual DPCPP linker-produced image, not the separate ptxas reconstruction.
    fat=CODE/'sycl_pool_host.cpp-sycl-nvptx64-nvidia-cuda-sm_89-ad075a.fatbin';translated=CODE/'extracted/sycl_pool_host.cpp-sycl-nvptx64-nvidia-cuda-sm_89-ad075a.1.sm_89.cubin';native=CODE/'native-pool.cubin'
    check(sha(translated)=='28edc059f1fd0dfd60172a4213271ba644c7e2aa79df351ca2f2d1aaf458f939','extracted image identity')
    check(SYCL_SYMBOL in subprocess.check_output(['/opt/cuda/bin/cuobjdump','-ptx',str(fat)],text=True),'actual fatbin entry')
    resources={}
    for label,path,symbol in (('native',native,NATIVE_SYMBOL),('translated',translated,SYCL_SYMBOL)):
        r=subprocess.check_output(['/opt/cuda/bin/cuobjdump','-res-usage',str(path)],text=True)
        elf=subprocess.check_output(['/opt/cuda/bin/cuobjdump','-elf',str(path)],text=True).splitlines()[1]
        check(symbol in r and 'sm=89' in elf and 'REG:20 STACK:0 SHARED:0 LOCAL:0' in r,'resource/architecture proof')
        resources[label]={'cubin':record(path),'symbol':symbol,'resource_usage':r,'elf_header':elf,'sass':sass(path)}
    check(resources['translated']['sass']==sass(CODE/'translated-pool-ptxas.cubin'),'ptxas exact SASS reconstruction mismatch')
    for log in ('native-nvcc.log','ptxas-pool.log'):
        t=(CODE/log).read_text();check('0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads' in t and 'Used 20 registers' in t,'ptxas proof')
    fixtures=json.loads(RHI.read_text())['fixtures']
    for files in fixtures.values():
        for r in files.values():check(Path(r['path']).stat().st_size==r['bytes'] and sha(r['path'])==r['sha256'],'historical fixture changed')
    adapters=sorted(p.name for p in (DPCPP/'lib').glob('libur_adapter*.so*') if p.is_file() and not p.is_symlink())
    check(adapters and not any('cuda' in p.lower() for p in adapters),'CUDA adapter inventory changed')
    return {'gpu':False,'scope':'translated AOT CUDA cubin from DPCPP actual fatbin; native Driver API launch, not SYCL runtime or Vulkan',
            'source':record(source),'native_source':record(original),'host_wrapper':record(HERE/'sycl_pool_host.cpp'),'driver_source':record(HERE/'pool_cubin_driver.cpp'),
            'driver':record(CODE/'pool_cubin_driver'),'ptx':record(ptx),'fatbin':record(fat),'spir64':record(spir),'vulkan_rejection':vulkan.stderr,
            'sycl_executables':{'spir64':record(CODE/'pool-sycl-spir64'),'sm89':record(CODE/'pool-sycl-sm89')},'sycl_runtime_adapters':adapters,
            'abi':['src_ptr_u64','dst_ptr_u64','height_i32','width_i32'],'launch_block':[16,16,1],'resources':resources,
            'fixtures':fixtures,'source_fixture_sha256':sha(RHI),'benchmark_schedule':['native','translated','translated','native'],
            'samples_per_batch':32,'batches_per_arm':2,'scratch_budget_bytes':100*1024**2}


def run(out,c):
    check(out.parent==HERE and not out.exists() and shutil.disk_usage(BUILD).free>1024**3,'output/espace')
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as a,(ROOT/'build/chantier-nvidia/rtx.lock').open('rb') as b:
        for lock in (a,b):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir();dump(out/'contract.json',c);graphics_preflight(out);snapshot(out/'gpu-before.csv')
        td=Path(tempfile.mkdtemp(dir=BUILD,prefix='kirari-pool-sycl-cubin.'));dump(out/'scratch.json',{'path':str(td)})
        rows={}
        env={k:v for k,v in os.environ.items() if not k.startswith('KIRARI_AB_') and k not in ('LD_PRELOAD','LD_AUDIT')};env['CUDA_CACHE_DISABLE']='1'
        def phase(label,route,case,mode):
            proof=c['fixtures'][case];res=c['resources'][route];raw=td/(label+'.f16')
            argv=[c['driver']['path'],res['cubin']['path'],res['symbol'],proof['input.f16']['path'],proof['shape.u32']['path'],proof['pool.ref.f16']['path'],str(raw),mode]
            dump(out/(label+'.command.json'),argv);snapshot(out/(label+'.gpu-before.csv'))
            with (out/(label+'.log')).open('wb') as f:
                try:code=subprocess.run(argv,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=45).returncode
                except subprocess.TimeoutExpired:code=124;f.write(b'\nTIMEOUT\n')
            snapshot(out/(label+'.gpu-after.csv'));log=(out/(label+'.log')).read_text(errors='replace');row={'returncode':code,'case':case,'route':route,'mode':mode}
            if raw.exists():row['output']=record(raw)
            dump(out/(label+'.raw-result.json'),row)
            check(code==0 and row.get('output',{}).get('sha256')==proof['pool.ref.f16']['sha256'] and 'resources\t20\t0\t0\t89' in log and 'QUALITY exact' in log,'oracle/resource refused')
            if mode=='bench':
                row['timing']={}
                for pass_id in (1,2):
                    values=[float(v) for v in re.findall(rf'^gpu_us_{pass_id}\t(\S+)$',log,re.M)]
                    check(len(values)==32 and all(v>0 for v in values),'32 timestamps')
                    row['timing'][str(pass_id)]={'gpu_p50_us':statistics.median(values),'gpu_p95_us':sorted(values)[30],'samples_us':values}
            row['scratch_bytes']=sum(p.stat().st_size for p in td.rglob('*') if p.is_file());check(row['scratch_bytes']<=c['scratch_budget_bytes'],'scratch budget')
            dump(out/(label+'.result.json'),row);rows[label]=row;print(label,'PASS',[(k,v['gpu_p50_us']) for k,v in row.get('timing',{}).items()],flush=True)
        try:
            for case in ('16x16-half','22x18-half','960x540-half'):
                for route in ('native','translated'):phase('quality-'+route+'-'+case,route,case,'quality')
            for i,route in enumerate(c['benchmark_schedule'],1):phase(f'bench-{i}-{route}',route,'960x540-half','bench')
            dump(out/'summary.json',{'complete':True,'rows':rows,'scratch':str(td),'scope':c['scope']})
        finally:snapshot(out/'gpu-after.csv')


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--local-authorized',action='store_true');a.add_argument('--out',type=Path,required=True);v=a.parse_args();c=preflight()
    if v.local_authorized:run(v.out.resolve(),c)
    else:dump(v.out.resolve(),c);print('CPU PASS exact DPCPP cubin + native, SYCL/spir64 codegen, 4-param ABI, ptxas; no GPU')
