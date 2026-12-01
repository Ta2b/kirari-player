#!/usr/bin/env python3
"""Slang descriptor control, same exact direct timing/check loop as native JIT BDA."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

import run_bda as b

HERE=b.HERE;ROOT=b.ROOT;REPORT=b.REPORT
SHADER=ROOT/'build/chantier-nvidia/portable-slang-rhi-20261130/pool-cpu-v3.spv'
SHADER_SHA='ccafc1fc16e0d4bc1c4cd8a17fe83135beaa3b40fc35ca10a13dda38aaab3119'
GEN=HERE/'pool_slang_direct.generated.cpp';BIN=HERE/'pool-slang-direct-vk';PRE=HERE/'slang-control-preflight-v1.json'


def substitute(s,old,new):
    b.need(s.count(old)==1,'source adapter anchor '+old[:80]);return s.replace(old,new)


def prepare():
    b.need(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not PRE.exists() and not BIN.exists() and not GEN.exists(),'CPU preflight only')
    prior=b.check();q=b.read(HERE/'bda-quality-gpu-v1/summary.json');perf=b.read(HERE/'bda-bench-gpu-v1/summary.json');b.need(q['complete'] and perf['complete'],'actual BDA qualified first')
    b.rec(SHADER,SHADER_SHA);subprocess.run(['spirv-val','--target-env','vulkan1.2',str(SHADER)],check=True,timeout=10)
    spv=subprocess.check_output(['spirv-dis',str(SHADER)],text=True,timeout=10)
    b.need('OpEntryPoint GLCompute %main "main"' in spv and 'OpExecutionMode %main LocalSize 128 1 1' in spv and all(x in spv for x in ('%src Binding 0','%dst Binding 1','%shape Binding 2','%src DescriptorSet 0','%dst DescriptorSet 0','%shape DescriptorSet 0')),'Slang exact descriptor contract')
    src=(HERE/'pool_bda_vk.cpp').read_text();s=src
    s=substitute(s,'static constexpr std::string_view entry="'+prior['shaders']['native']['entry']+'";','static constexpr std::string_view entry="main";')
    s=substitute(s,'pool-bda --authorized-owner emulated|native JIT FIXTURE RuntimeRef quality|bench','pool-slang --authorized-owner slang SPV FIXTURE RuntimeRef quality|bench')
    s=substitute(s,'const bool native=std::string_view(argv[2])=="native";require(native||std::string_view(argv[2])=="emulated","shader variant");','require(std::string_view(argv[2])=="slang","shader variant");const bool native=true; // identical enabled features to native-JIT device')
    # Keep one-line argument parsing syntactically unchanged after inserting comment.
    s=substitute(s,'// identical enabled features to native-JIT deviceconst bool bench','\n  const bool bench')
    s=substitute(s,'Buffer x(d),y(d),hs(d),hr(d),hx(d);const auto xa=addressable(gpu,x,xbytes),ya=addressable(gpu,y,ybytes);hs.create(gpu,xbytes,true);hr.create(gpu,ybytes,true);hx.create(gpu,xbytes,true);\n  const Push push{xa+guard,ya+guard,h,w};',
        'require(guard%gpu.props.limits.minStorageBufferOffsetAlignment==0,"descriptor guard alignment");\n  Buffer x(d),y(d),hs(d),hr(d),hx(d),shape_dev(d),shape_host(d);x.create(gpu,xbytes,false);y.create(gpu,ybytes,false);hs.create(gpu,xbytes,true);hr.create(gpu,ybytes,true);hx.create(gpu,xbytes,true);shape_dev.create(gpu,32,false);shape_host.create(gpu,32,true);')
    s=substitute(s,'std::memcpy(mapped,source_guarded.data(),xbytes);vkUnmapMemory(d,hs.memory);','std::memcpy(mapped,source_guarded.data(),xbytes);vkUnmapMemory(d,hs.memory);ck(vkMapMemory(d,shape_host.memory,0,32,0,&mapped));std::memcpy(mapped,shape.data(),32);vkUnmapMemory(d,shape_host.memory);')
    s=substitute(s,'VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(Push)};VkPipelineLayout layout{};VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};li.pushConstantRangeCount=1;li.pPushConstantRanges=&range;ck(vkCreatePipelineLayout(d,&li,nullptr,&layout));',
        '''const std::array<VkDescriptorSetLayoutBinding,3> bindings{{{0,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr},{1,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr},{2,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr}}};
  VkDescriptorSetLayout set_layout{};VkDescriptorSetLayoutCreateInfo si_layout{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};si_layout.bindingCount=3;si_layout.pBindings=bindings.data();ck(vkCreateDescriptorSetLayout(d,&si_layout,nullptr,&set_layout));
  VkDescriptorPool pool{};VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,3};VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};pi.maxSets=pi.poolSizeCount=1;pi.pPoolSizes=&ps;ck(vkCreateDescriptorPool(d,&pi,nullptr,&pool));
  VkDescriptorSet set{};VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};da.descriptorPool=pool;da.descriptorSetCount=1;da.pSetLayouts=&set_layout;ck(vkAllocateDescriptorSets(d,&da,&set));
  const std::array<VkDescriptorBufferInfo,3> infos{{{x.buffer,guard,source.size()},{y.buffer,guard,oracle.size()},{shape_dev.buffer,0,32}}};
  std::array<VkWriteDescriptorSet,3> writes{};for(U i=0;i<3;++i){writes[i]={VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};writes[i].dstSet=set;writes[i].dstBinding=i;writes[i].descriptorCount=1;writes[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;writes[i].pBufferInfo=&infos[i];}vkUpdateDescriptorSets(d,3,writes.data(),0,nullptr);
  VkPipelineLayout layout{};VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};li.setLayoutCount=1;li.pSetLayouts=&set_layout;ck(vkCreatePipelineLayout(d,&li,nullptr,&layout));''')
    s=substitute(s,'vkCmdCopyBuffer(c,hs.buffer,x.buffer,1,&info);barrier(', 'vkCmdCopyBuffer(c,hs.buffer,x.buffer,1,&info);const VkBufferCopy shape_copy{0,0,32};vkCmdCopyBuffer(c,shape_host.buffer,shape_dev.buffer,1,&shape_copy);barrier(')
    s=substitute(s,'vkCmdPushConstants(c,layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(Push),&push);vkCmdDispatch(c,(w+15)/16,(h+15)/16,1);',
        'vkCmdBindDescriptorSets(c,VK_PIPELINE_BIND_POINT_COMPUTE,layout,0,1,&set,0,nullptr);vkCmdDispatch(c,(static_cast<U>(elements/2)+127)/128,1,1);')
    s=substitute(s,'vkDestroyPipelineLayout(d,layout,nullptr);vkDestroyShaderModule','vkDestroyPipelineLayout(d,layout,nullptr);vkDestroyDescriptorPool(d,pool,nullptr);vkDestroyDescriptorSetLayout(d,set_layout,nullptr);vkDestroyShaderModule')
    # Exact same warmup, sample loops, timestamps, submit and post-guard text.
    anchor='  VkQueryPool queries{};';b.need(s[s.index(anchor):s.index('  vkDestroyCommandPool')]==src[src.index(anchor):src.index('  vkDestroyCommandPool')],'timing loop changed')
    GEN.write_text('// Generated CPU-only ABI adapter; exact original Slang SPIR-V, no source modification.\n'+s)
    cmd=prior['compile'].copy();cmd=[str(GEN) if x==str(HERE/'pool_bda_vk.cpp') else str(BIN) if x==str(b.BIN) else x for x in cmd]
    with (HERE/'slang-control-compile.log').open('x') as out:subprocess.run(cmd,cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,check=True,timeout=90,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
    help=subprocess.check_output([str(BIN),'--help'],text=True,timeout=10);b.need('pool-slang' in help,'CPU help')
    proof={'gpu':False,'original_preflight_sha256':b.sha(b.PRE),'bda_quality_sha256':b.sha(HERE/'bda-quality-gpu-v1/summary.json'),'bda_bench_sha256':b.sha(HERE/'bda-bench-gpu-v1/summary.json'),
           'shader':b.rec(SHADER,SHADER_SHA),'generated':b.rec(GEN),'binary':b.rec(BIN),'compile':cmd,'same_timing_loop_exact':True,'same_native_device_features':True,
           'scope':'exact existing Slang descriptor SPIR-V vs exact native AdaptiveCpp physical JIT, same service/GPU timestamp loop, same fixture and guards'}
    b.dump(PRE,proof);print('CPU Slang descriptor control PASS',proof['binary']['sha256'])


def run(phase):
    r=b.check();p=b.read(PRE)
    b.need(p['original_preflight_sha256']==b.sha(b.PRE),'BDA preflight changed')
    for k in ('shader','generated','binary'):b.rec(p[k]['path'],p[k]['sha256'])
    q=HERE/'slang-control-quality-gpu-v1';out=q if phase=='quality' else HERE/'slang-vs-native-bench-gpu-v1';b.need(not out.exists(),'no reroll')
    if phase=='bench':b.need(b.read(q/'summary.json')['complete'],'Slang control quality first')
    arms=[('slang',case) for case in b.CASES] if phase=='quality' else [(m,b.CASES[-1]) for m in ('slang','native','native','slang','native','slang','slang','native')]
    sys.path.insert(0,str(REPORT/'slang-cubecl/tfix-glue/backend-private-corrected-v1'));import qualify_reader as h
    result={'scope':p['scope'],'phase':phase,'preflight_sha256':b.sha(PRE),'gpu':True,'desktop_active':True,'rows':[]}
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as a,(ROOT/'build/chantier-nvidia/rtx.lock').open('rb') as c:
        for lock in (a,c):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir();h.graphics_preflight(out)
        try:
            for j,(mode,case) in enumerate(arms):
                f=r['fixtures'][case];d=out/f'{j}-{mode}-{case}';d.mkdir();h.snapshot(d/'before.csv')
                binary=BIN if mode=='slang' else b.BIN;shader=p['shader'] if mode=='slang' else r['shaders']['native']['jit']
                argv=[str(binary),'--authorized-owner',mode,shader['path'],f['folder'],f['runtime_ref']['native']['path'],'quality' if phase=='quality' else 'bench'];b.dump(d/'command.json',{'argv':argv,'shader_sha256':shader['sha256']})
                env={k:v for k,v in os.environ.items() if not k.startswith('KIRARI_AB_') and k not in ('LD_PRELOAD','LD_AUDIT')};env.update(VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json',VK_DRIVER_FILES='/usr/share/vulkan/icd.d/nvidia_icd.json')
                log=d/'run.log'
                try:
                    with log.open('x') as stream:subprocess.run(argv,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=35)
                finally:h.snapshot(d/'after.csv')
                text=log.read_text();b.need(f"PASS quality {f['elements']} codes exact x2, both boundaries + source unchanged, UUID RTX" in text,'quality guard marker')
                row={'mode':mode,'case':case,'quality_pass':True,'codes':f['elements'],'log_sha256':b.sha(log)}
                if phase=='bench':
                    b.need('PASS post-service CPU/SYCL exact and guards' in text,'post guard')
                    for tag in ('SERVICE_US','GPU_US'):
                        vals=[float(v) for v in re.findall(r'^'+tag+r' ([0-9.eE+\-]+)$',text,re.M)];b.need(len(vals)==32 and all(math.isfinite(v) and v>0 for v in vals),'32 valid samples')
                        row[tag]={'samples':vals,'p50':b.quantile(vals,.5),'p95':b.quantile(vals,.95),'p99':b.quantile(vals,.99)}
                result['rows'].append(row);print(mode,case,'PASS',flush=True)
            result['complete']=True
        except Exception as e:result.update(complete=False,reason=str(e))
        if result['complete'] and phase=='bench':
            result['aggregate']={mode:{tag:{'p50':b.quantile(vals,.5),'p95':b.quantile(vals,.95),'p99':b.quantile(vals,.99)} for tag in ('SERVICE_US','GPU_US') for vals in [[v for row in result['rows'] if row['mode']==mode for v in row[tag]['samples']]]} for mode in ('slang','native')}
        b.dump(out/'summary.json',result);print(json.dumps({k:result.get(k) for k in ('complete','reason','aggregate')}));return 0 if result['complete'] else 3


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--prepare',action='store_true');a.add_argument('--local-authorized',choices=('quality','bench'));p=a.parse_args()
    if p.prepare:b.need(not p.local_authorized,'CPU preparation only');prepare()
    elif p.local_authorized:sys.exit(run(p.local_authorized))
    else:raise SystemExit('use --prepare or explicit reserved --local-authorized')
