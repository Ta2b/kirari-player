#!/usr/bin/env python3
"""One fixed external shader, real HWC C64 weights/input/oracle, synchronous VM service."""

import hashlib
import json
import math
from pathlib import Path
import sys
import time
import uuid

import numpy as np

from prepare import HERE, ACT, STOCK, ORACLE, sha

UUID='734b8f77-0247-bd1e-82eb-5a94bb031e31'
SHAPE=(540,960,64)

def require(ok,why):
    if not ok:raise RuntimeError(why)


def main():
    require(len(sys.argv)==3 and sys.argv[1]=='--authorized-owner','explicit GPU reservation required')
    reps=int(sys.argv[2]);require(reps in (0,32),'quality or 32 service samples')
    receipt=json.loads((HERE/'cpu-v2/receipt.json').read_text());module_path=HERE/'cpu-v2/c64.vmfb'
    require(sha(module_path)==receipt['vmfb_sha256'] and module_path.read_bytes().count((HERE/'cpu-v2/halo.spv').read_bytes())==1,'exact VMFB/shader')
    for path in (ACT,STOCK/'w1.bin',STOCK/'b1.bin',ORACLE):
        require(sha(path)==receipt['fixtures'][str(path)],f'fixture {path.name}')
    sys.path.insert(0,str(HERE/'cpu-v1/tool'));import iree.runtime as rt
    instance=rt.VmInstance();module=rt.VmModule.mmap(instance,str(module_path));fn=module.lookup_function('c64')
    require(module.function_names==['c64','__init'] and 'sync func @c64' in repr(fn) and '(0rrr_r)' in repr(fn),'sync ABI exact')
    driver=rt.get_driver('vulkan')
    infos=driver.query_available_devices()
    matches=[]
    for info in infos:
        try:path_uuid=str(uuid.UUID(str(info['path']).removeprefix('vulkan://').lower().removeprefix('gpu-')))
        except ValueError:continue
        if path_uuid==UUID:matches.append(info)
    require(len(matches)==1 and 'NVIDIA GeForce RTX 4070 Ti' in str(matches[0]['name']),'exact physical RTX UUID')
    device=driver.create_device(matches[0],params={})
    ctx=rt.VmContext(instance,modules=(rt.create_hal_module(instance,device),module))
    inputs=[(np.fromfile(ACT,dtype='<f2').reshape(SHAPE),rt.HalElementType.FLOAT_16),
            (np.fromfile(STOCK/'w1.bin',dtype='<f2'),rt.HalElementType.FLOAT_16),
            (np.fromfile(STOCK/'b1.bin',dtype='<f4'),rt.HalElementType.FLOAT_32)]
    def resident(v,shape,dtype):
        require(list(v.shape)==list(shape) and v.element_type==dtype,'HAL shape/dtype')
        size=2 if dtype==rt.HalElementType.FLOAT_16 else 4
        require(v.byte_length==math.prod(shape)*size,'HAL bytes')
        require(v.get_buffer().memory_type() & int(rt.MemoryType.DEVICE_LOCAL),'not device-local')
    buffers=[]
    for a,dtype in inputs:
        v=device.allocator.allocate_buffer_copy(memory_type=rt.MemoryType.DEVICE_LOCAL,
              allowed_usage=rt.BufferUsage.DEFAULT,device=device,buffer=a,element_type=dtype)
        resident(v,a.shape,dtype);buffers.append(v)
    oracle=np.memmap(ORACLE,mode='r',dtype='<u2',shape=SHAPE)
    def one(timed=False):
        args=rt.VmVariantList(3)
        for b in buffers:args.push_ref(b.ref)
        result=rt.VmVariantList(1)
        t0=time.perf_counter_ns() if timed else None
        ctx.invoke(fn,args,result)  # synchronous exported function, completion before return
        elapsed=(time.perf_counter_ns()-t0)/1e3 if timed else None
        require(len(result)==1,'one output')
        out=result.get_as_object(0,rt.HalBufferView);resident(out,SHAPE,rt.HalElementType.FLOAT_16)
        return out,elapsed
    def verify(out):
        a=rt.DeviceArray(device,out,implicit_host_transfer=False).to_host()
        require(a.dtype==np.dtype('<f2') and a.shape==SHAPE and np.isfinite(a).all(),'shape/readback finite')
        n=int(np.count_nonzero(a.view('<u2')!=oracle))
        require(n==0,f'output {n}/33177600 codes differ')
        d=hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast('B')).hexdigest()
        require(d==receipt['fixtures'][str(ORACLE)],'output hash')
        return d
    for _ in range(2):
        out,_=one();d=verify(out);del out
    print('PASS quality 33177600 codes exact x2, UUID RTX',d,flush=True)
    if reps:
        start=time.monotonic()
        while time.monotonic()-start<1.0:
            out,_=one();del out
        for _ in range(reps):
            out,elapsed=one(True);del out
            print('SERVICE_US',elapsed,flush=True)
        out,_=one();verify(out);print('PASS post-service exact',flush=True)

if __name__=='__main__':main()
