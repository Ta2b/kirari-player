#!/usr/bin/env python3
"""CPU introspection of a raw AdaptiveCpp .jit/SPIR-V file (no Vulkan runtime).

Extract clspv NonSemantic reflection including physical pointer records omitted
by clspv-reflection CSV. Fail closed on reflection not handled by the pinned
AdaptiveCpp runtime. Does not infer SYCL closure argument mapping or permit launch.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import struct
import subprocess


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def need(ok,message):
    if not ok:raise RuntimeError(message)


def inspect(source):
    raw=Path(source).read_bytes();need(len(raw)>=20 and len(raw)%4==0,'bad SPIR-V size')
    magic,version,generator,bound,reserved=struct.unpack_from('<5I',raw)
    need(magic==0x07230203 and reserved==0,'not raw little-endian SPIR-V')
    subprocess.run(['spirv-val','--target-env','vulkan1.2',str(source)],check=True,timeout=15)
    text=subprocess.check_output(['spirv-dis','--raw-id',str(source)],text=True,timeout=15)
    strings={};constants={};imports={};infos={};kernels={};entries={};caps=[];extensions=[];memory=None;spec_ids=[];reflect=[];executions=[]
    for line in text.splitlines():
        line=line.strip()
        if not line or line.startswith(';'):continue
        t=shlex.split(line,posix=True);result=None
        if len(t)>=3 and t[1]=='=':result=t[0];t=t[2:]
        op,*a=t
        if op=='OpString':strings[result]=a[0]
        elif op=='OpConstant':
            try:constants[result]=int(a[1],0)
            except ValueError:pass # not a reflection integer
        elif op=='OpExtInstImport':imports[result]=a[0]
        elif op=='OpEntryPoint':entries[a[1]]={'name':a[2],'model':a[0]}
        elif op=='OpCapability':caps.append(a[0])
        elif op=='OpExtension':extensions.append(a[0])
        elif op=='OpMemoryModel':memory=a
        elif op=='OpDecorate' and len(a)==3 and a[1]=='SpecId':spec_ids.append(int(a[2]))
        elif op in ('OpExecutionMode','OpExecutionModeId'):executions.append([op,*a])
        elif op=='OpExtInst':reflect.append((result,a))
    clspv=[k for k,v in imports.items() if v.startswith('NonSemantic.ClspvReflection.')];need(len(clspv)==1,'missing/ambiguous clspv reflection')
    r=[(res,a[2],a[3:]) for res,a in reflect if a[1]==clspv[0]]
    for res,kind,a in r:
        if kind=='ArgumentInfo':infos[res]={'name':strings[a[0]],'raw_operands':a}
        elif kind=='Kernel':
            fn,name=a[:2];need(fn in entries and entries[fn]['model']=='GLCompute' and entries[fn]['name']==strings[name],'entrypoint mismatch')
            kernels[res]={'entry':strings[name],'entry_id':fn,'declared_args':constants[a[2]],'args':[],'required_local_size':None}
    need(kernels,'no reflected kernels')
    workgroup_spec=None;subgroup_spec=None;ignored=[]
    for res,kind,a in r:
        if kind in ('Kernel','ArgumentInfo'):continue
        if kind in ('ArgumentPointerPushConstant','ArgumentPodPushConstant'):
            kernel,ordinal,offset,size,*rest=a
            row={'ordinal':constants[ordinal],'storage':'push','offset':constants[offset],'size':constants[size],'pointer':kind=='ArgumentPointerPushConstant'}
        elif kind in ('ArgumentPointerUniform','ArgumentPodUniform'):
            kernel,ordinal,setid,binding,offset,size,*rest=a
            row={'ordinal':constants[ordinal],'storage':'ubo','descriptor_set':constants[setid],'binding':constants[binding],'offset':constants[offset],'size':constants[size],'pointer':kind=='ArgumentPointerUniform'}
        elif kind=='PropertyRequiredWorkgroupSize':
            kernel,*dims=a; kernels[kernel]['required_local_size']=[constants[x] for x in dims];continue
        elif kind=='SpecConstantWorkgroupSize':
            need(workgroup_spec is None,'multiple workgroup spec triples');workgroup_spec=[constants[x] for x in a];continue
        elif kind=='SpecConstantSubgroupMaxSize':
            need(subgroup_spec is None,'multiple subgroup spec IDs');subgroup_spec=constants[a[0]];continue
        elif kind=='WorkgroupVariableSize':ignored.append({'kind':kind,'operands':a});continue
        else:raise RuntimeError('unsupported NonSemantic.ClspvReflection record: '+kind)
        need(kernel in kernels and row['size']>0 and row['offset']>=0,'argument contract')
        if row['pointer']:need(row['size']==8 and row['offset']%8==0,'expected 64-bit aligned physical pointer')
        row['name']=infos.get(rest[0],{}).get('name') if rest else None
        kernels[kernel]['args'].append(row)
    need(memory==['PhysicalStorageBuffer64','GLSL450'] and 'PhysicalStorageBufferAddresses' in caps,'not physical buffer ABI')
    need(workgroup_spec is None or len(workgroup_spec)==3 and set(workgroup_spec)<=set(spec_ids),'workgroup spec IDs absent')
    need(subgroup_spec is None or subgroup_spec in spec_ids,'subgroup spec ID absent')
    for k in kernels.values():
        k['args'].sort(key=lambda x:x['ordinal']);need(len({a['ordinal'] for a in k['args']})==len(k['args']),'duplicate ordinal')
        p=[a for a in k['args'] if a['storage']=='push'];ends=[(a['offset'],a['offset']+a['size']) for a in p]
        ends.sort();need(all(ends[i-1][1]<=ends[i][0] for i in range(1,len(ends))),'overlapping push ranges')
        k['push_bytes']=(max([b for _,b in ends],default=0)+3)&~3
        k['ubos']=[{'set':s,'binding':b,'min_bytes':max(a['offset']+a['size'] for a in k['args'] if a['storage']=='ubo' and a['descriptor_set']==s and a['binding']==b)} for s,b in sorted({(a['descriptor_set'],a['binding']) for a in k['args'] if a['storage']=='ubo'})]
    return {'scope':'CPU extraction of actual SPIR-V reflection; no SYCL closure map or launch authorization','file':str(source),'sha256':sha(source),'bytes':len(raw),'spirv_version':f'{(version>>16)&255}.{(version>>8)&255}',
            'generator':generator,'id_bound':bound,'capabilities':caps,'extensions':extensions,'memory_model':memory,'reflection_import':imports[clspv[0]],
            'workgroup_spec_ids':workgroup_spec,'subgroup_max_size_spec_id':subgroup_spec,'all_spec_ids':sorted(spec_ids),'execution_modes':executions,
            'kernels':list(kernels.values()),'ignored_local_memory_records':ignored,'spirv_val_vulkan12':True}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('--json',type=Path);p.add_argument('--strip-output',type=Path);a=p.parse_args()
    r=inspect(a.source)
    if a.strip_output:
        need(not a.strip_output.exists(),'strip destination exists')
        subprocess.run(['spirv-opt','--strip-nonsemantic',str(a.source),'-o',str(a.strip_output)],check=True,timeout=15)
        subprocess.run(['spirv-val','--target-env','vulkan1.2',str(a.strip_output)],check=True,timeout=15)
        r['stripped']={'path':str(a.strip_output),'sha256':sha(a.strip_output),'spirv_val_vulkan12':True,'scope':'driver alternative only, reflected original kept'}
    if a.json:
        with a.json.open('x') as out:json.dump(r,out,indent=2);out.write('\n')
    print(json.dumps(r,indent=2))
