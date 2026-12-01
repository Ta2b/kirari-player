#!/usr/bin/env python3
"""Optional MLIR fixed 960x540 same-fixture control; CPU prepare, GPU explicit."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

import run_bda as b
import run_slang_control as s
HERE=b.HERE;ROOT=b.ROOT;REPORT=b.REPORT
MLIR=REPORT/'polygeist-probe/large-cpu-v1/binaries/pool_serializer_pool_ex_pool.spv'
MLIR_SHA='07f7a2eb5c07b90845c77f9c2a6b85c2bfa44cd162b561dfd6cd3db4dc31a4cf'
PRE=HERE/'mlir-control-preflight-v1.json';GEN={m:HERE/f'pool-{m}-storage16.generated.cpp' for m in ('mlir','native')};BIN={m:HERE/f'pool-{m}-storage16-vk' for m in GEN}


def features(src):
    # Native control and MLIR challenger get the exact same enabled device features.
    src=s.substitute(src,'VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};VkPhysicalDeviceFeatures2 f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,&v12};vkGetPhysicalDeviceFeatures2(g.physical,&f);',
        'VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};VkPhysicalDeviceVulkan11Features v11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,&v12};VkPhysicalDeviceFeatures2 f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,&v11};vkGetPhysicalDeviceFeatures2(g.physical,&f);require(v11.storageBuffer16BitAccess,"storage16 required for MLIR");')
    src=s.substitute(src,'f={VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,&v12};f.features.shaderInt64=VK_TRUE;f.features.shaderInt16=VK_TRUE;',
        'v11={VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,&v12};v11.storageBuffer16BitAccess=VK_TRUE;f={VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,&v11};f.features.shaderInt64=VK_TRUE;f.features.shaderInt16=VK_TRUE;')
    return src


def prepare():
    b.need(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not PRE.exists() and all(not p.exists() for p in [*GEN.values(),*BIN.values()]),'CPU preparation only')
    prior=b.check();control=b.read(s.PRE);b.rec(control['generated']['path'],control['generated']['sha256']);b.rec(MLIR,MLIR_SHA)
    q=REPORT/'polygeist-probe/gpu-pool-quality-20261130/summary.json';b.need(b.read(q)['all_pass'],'previous MLIR proof')
    subprocess.run(['spirv-val','--target-env','vulkan1.2',str(MLIR)],check=True,timeout=10)
    spv=subprocess.check_output(['spirv-dis',str(MLIR)],text=True,timeout=10)
    b.need('OpEntryPoint GLCompute %pool "pool"' in spv and 'OpExecutionMode %pool LocalSize 16 16 1' in spv and all(x in spv for x in ('%pool_arg_0 Binding 0','%pool_arg_1 Binding 1','%pool_arg_0 DescriptorSet 0','%pool_arg_1 DescriptorSet 0','OpCapability Float16','OpCapability StorageBuffer16BitAccess')) and 'Binding 2' not in spv,'fixed MLIR ABI')
    orig=(HERE/'pool_bda_vk.cpp').read_text();native=features(orig);src=features(s.GEN.read_text())
    src=s.substitute(src,'static constexpr std::string_view entry="main";','static constexpr std::string_view entry="pool";')
    src=s.substitute(src,'pool-slang --authorized-owner slang SPV FIXTURE RuntimeRef quality|bench','pool-mlir --authorized-owner mlir SPV FIXTURE RuntimeRef quality|bench')
    src=s.substitute(src,'std::string_view(argv[2])=="slang"','std::string_view(argv[2])=="mlir"')
    src=s.substitute(src,'((w==16&&h==16)||(w==22&&h==18)||(w==960&&h==540))','(w==960&&h==540)')
    src=s.substitute(src,'Buffer x(d),y(d),hs(d),hr(d),hx(d),shape_dev(d),shape_host(d);x.create(gpu,xbytes,false);y.create(gpu,ybytes,false);hs.create(gpu,xbytes,true);hr.create(gpu,ybytes,true);hx.create(gpu,xbytes,true);shape_dev.create(gpu,32,false);shape_host.create(gpu,32,true);',
        'Buffer x(d),y(d),hs(d),hr(d),hx(d);x.create(gpu,xbytes,false);y.create(gpu,ybytes,false);hs.create(gpu,xbytes,true);hr.create(gpu,ybytes,true);hx.create(gpu,xbytes,true);')
    src=s.substitute(src,'ck(vkMapMemory(d,shape_host.memory,0,32,0,&mapped));std::memcpy(mapped,shape.data(),32);vkUnmapMemory(d,shape_host.memory);','')
    src=s.substitute(src,'std::array<VkDescriptorSetLayoutBinding,3> bindings{{{0,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr},{1,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr},{2,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr}}}',
        'std::array<VkDescriptorSetLayoutBinding,2> bindings{{{0,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr},{1,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr}}}')
    src=s.substitute(src,'si_layout.bindingCount=3','si_layout.bindingCount=2')
    src=s.substitute(src,'VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,3}','VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,2}')
    src=s.substitute(src,'std::array<VkDescriptorBufferInfo,3> infos{{{x.buffer,guard,source.size()},{y.buffer,guard,oracle.size()},{shape_dev.buffer,0,32}}}',
        'std::array<VkDescriptorBufferInfo,2> infos{{{x.buffer,guard,8*elements},{y.buffer,guard,oracle.size()}}}')
    src=s.substitute(src,'std::array<VkWriteDescriptorSet,3> writes{};for(U i=0;i<3;++i)','std::array<VkWriteDescriptorSet,2> writes{};for(U i=0;i<2;++i)')
    src=s.substitute(src,'vkUpdateDescriptorSets(d,3,writes.data()','vkUpdateDescriptorSets(d,2,writes.data()')
    src=s.substitute(src,'const VkBufferCopy shape_copy{0,0,32};vkCmdCopyBuffer(c,shape_host.buffer,shape_dev.buffer,1,&shape_copy);','')
    src=s.substitute(src,'vkCmdDispatch(c,(static_cast<U>(elements/2)+127)/128,1,1);','vkCmdDispatch(c,(w+15)/16,(h+15)/16,1);')
    anchor='  VkQueryPool queries{};';loop=lambda t:t[t.index(anchor):t.index('  vkDestroyCommandPool')]
    b.need(loop(src)==loop(native)==loop(orig),'timing loops not identical')
    files={}
    for mode,text in (('mlir',src),('native',native)):
        GEN[mode].write_text('// CPU-only generated control, exact shader untouched.\n'+text)
        cmd=[str(GEN[mode]) if a==str(HERE/'pool_bda_vk.cpp') else str(BIN[mode]) if a==str(b.BIN) else a for a in prior['compile']]
        with (HERE/f'mlir-control-{mode}.compile.log').open('x') as out:subprocess.run(cmd,cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,check=True,timeout=90,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
        subprocess.check_output([str(BIN[mode]),'--help'],text=True,timeout=10);files[mode]={'generated':b.rec(GEN[mode]),'binary':b.rec(BIN[mode]),'compile':cmd}
    f=prior['fixtures'][b.CASES[-1]];n=8*f['elements'];prefix=Path(f['input']['path']).read_bytes()[:n];previous=b.read(REPORT/'polygeist-probe/fixtures/receipt.json')['real']
    proof={'gpu':False,'original_preflight_sha256':b.sha(b.PRE),'slang_control_sha256':b.sha(s.PRE),'prior_mlir_quality_sha256':b.sha(q),'mlir_shader':b.rec(MLIR,MLIR_SHA),'files':files,
           'fixture_prefix_bytes':n,'fixture_prefix_sha256':hashlib.sha256(prefix).hexdigest(),'previous_mlir_input_sha256':previous['input_sha256'],'same_previous_fixture':hashlib.sha256(prefix).hexdigest()==previous['input_sha256'],
           'same_timing_loop_exact':True,'same_device_features':'BDA+Int64+Int16+Float16+storageBuffer16BitAccess both arms','scope':'manual MLIR exact 960x540 SPIR-V, new common fixture prefix versus original native AdaptiveCpp raw JIT; quality required first'}
    b.dump(PRE,proof);print('CPU MLIR same-loop control PASS',files['mlir']['binary']['sha256'],files['native']['binary']['sha256'])


def run(phase):
    p=b.read(PRE);r=b.check();b.need(p['original_preflight_sha256']==b.sha(b.PRE),'preflight changed');b.rec(MLIR,MLIR_SHA)
    for mode,d in p['files'].items():
        for k in ('generated','binary'):b.rec(d[k]['path'],d[k]['sha256'])
    q=HERE/'mlir-control-quality-gpu-v1';out=q if phase=='quality' else HERE/'mlir-vs-native-bench-gpu-v1';b.need(not out.exists(),'no reroll')
    if phase=='bench':b.need(b.read(q/'summary.json')['complete'],'new fixture exact quality first')
    arms=('mlir','native') if phase=='quality' else ('mlir','native','native','mlir','native','mlir','mlir','native')
    sys.path.insert(0,str(REPORT/'slang-cubecl/tfix-glue/backend-private-corrected-v1'));import qualify_reader as h
    result={'scope':p['scope'],'phase':phase,'preflight_sha256':b.sha(PRE),'gpu':True,'desktop_active':True,'rows':[]};f=r['fixtures'][b.CASES[-1]]
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as a,(ROOT/'build/chantier-nvidia/rtx.lock').open('rb') as c:
        for lock in (a,c):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir();h.graphics_preflight(out)
        try:
            for j,mode in enumerate(arms):
                d=out/f'{j}-{mode}';d.mkdir();h.snapshot(d/'before.csv');shader=p['mlir_shader'] if mode=='mlir' else r['shaders']['native']['jit']
                argv=[str(BIN[mode]),'--authorized-owner',mode,shader['path'],f['folder'],f['runtime_ref']['native']['path'],'quality' if phase=='quality' else 'bench'];b.dump(d/'command.json',{'argv':argv,'shader_sha256':shader['sha256']})
                env={k:v for k,v in os.environ.items() if not k.startswith('KIRARI_AB_') and k not in ('LD_PRELOAD','LD_AUDIT')};env.update(VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json',VK_DRIVER_FILES='/usr/share/vulkan/icd.d/nvidia_icd.json')
                log=d/'run.log'
                try:
                    with log.open('x') as stream:subprocess.run(argv,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=35)
                finally:h.snapshot(d/'after.csv')
                text=log.read_text();b.need(f"PASS quality {f['elements']} codes exact x2, both boundaries + source unchanged, UUID RTX" in text,'quality guard marker')
                row={'mode':mode,'quality_pass':True,'codes':f['elements'],'log_sha256':b.sha(log)}
                if phase=='bench':
                    b.need('PASS post-service CPU/SYCL exact and guards' in text,'post guard')
                    for tag in ('SERVICE_US','GPU_US'):
                        vals=[float(v) for v in re.findall(r'^'+tag+r' ([0-9.eE+\-]+)$',text,re.M)];b.need(len(vals)==32 and all(math.isfinite(v) and v>0 for v in vals),'32 valid samples')
                        row[tag]={'samples':vals,'p50':b.quantile(vals,.5),'p95':b.quantile(vals,.95),'p99':b.quantile(vals,.99)}
                result['rows'].append(row);print(mode,'PASS',flush=True)
            result['complete']=True
        except Exception as e:result.update(complete=False,reason=str(e))
        if result['complete'] and phase=='bench':
            result['aggregate']={mode:{tag:{'p50':b.quantile(vals,.5),'p95':b.quantile(vals,.95),'p99':b.quantile(vals,.99)} for tag in ('SERVICE_US','GPU_US') for vals in [[v for row in result['rows'] if row['mode']==mode for v in row[tag]['samples']]]} for mode in GEN}
        b.dump(out/'summary.json',result);print(json.dumps({k:result.get(k) for k in ('complete','reason','aggregate')}));return 0 if result['complete'] else 3


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--prepare',action='store_true');a.add_argument('--local-authorized',choices=('quality','bench'));p=a.parse_args()
    if p.prepare:b.need(not p.local_authorized,'CPU preparation only');prepare()
    elif p.local_authorized:sys.exit(run(p.local_authorized))
    else:raise SystemExit('explicit action')
