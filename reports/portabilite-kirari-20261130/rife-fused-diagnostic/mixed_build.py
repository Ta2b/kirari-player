#!/usr/bin/env python3
"""Compile one mixed-prefix RIFE diagnostic and stage exact CPU-promoted graphs. Never launches GPU."""
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import struct
import subprocess
import tempfile

import numpy as np
import onnx
from onnx import numpy_helper

import stage_oracle as s
import grid_variant_build as g

HERE=g.HERE
DEST=Path('/dev/shm/kirari-rife-mixed-prefix-v1')
BIN=DEST/'rife-mixed-probe'
RESULT=HERE/'mixed-build-v1.json'
PREVIOUS=HERE/'grid-next-build-v1.json'
STOCK=Path('/dev/shm/kirari-rife-stage-grid-next-v1/stress/cache/vulkan')
STEM='rife_v4.25-fusion3-384x640-de0fb71ae50fe082-'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    assert not DEST.exists() and not RESULT.exists()
    assert shutil.disk_usage('/dev/shm').free>512*1024**2
    early=json.loads((HERE/'stress-precision-early-v1.json').read_text())
    assert early['ablation']['CPU_fp32_encode_first_2_blocks_fp32_remaining_half']['image']['db_unit']>=55.
    prior=json.loads(PREVIOUS.read_text());cap=json.loads((HERE/'rife425-calibration-stage-gpu.json').read_text())
    assert {n:sha(STOCK/n) for n in prior['piece_artifact_sha256']}==prior['piece_artifact_sha256']
    assert sha(STOCK/'autotune.tsv')==prior['autotune_sha256']
    assert all(sha(p)==digest for p,digest in cap['source_sha256'].items())
    rec={'scope':'private direct Vulkan chain, six pieces and explicit heterogeneous buffers, no runtime/ABI production change or GPU',
         'source_receipt_sha256':sha(PREVIOUS),'precision_prefix':['encode','bloc0','bloc1'],'models':{},'shaders':{},'commands':{},'cache_initial':{}}
    DEST.mkdir();models=DEST/'models';models.mkdir()
    for scene in ('stress','anime','calibration'):(DEST/scene).mkdir()
    for i,name in enumerate(('encode','bloc0','bloc1','bloc2','bloc3','bloc4')):
        source=s.PARTS/(STEM+name+'.onnx');assert sha(source)==cap['source_sha256'][str(source)]
        target=models/(STEM+name+('.fp32.onnx' if i<3 else '.onnx'))
        if i<3:
            original=onnx.load(source);lift=s.promote(original)
            shape=[(1,4,384,640),(1,52,24,40),(1,52,24,40)][i]
            s.shape_output(lift,shape)
            assert not any(t.data_type==onnx.TensorProto.FLOAT16 for t in lift.graph.initializer)
            values=0
            for before,after in zip(original.graph.initializer,lift.graph.initializer,strict=True):
                assert before.name==after.name
                a,b=numpy_helper.to_array(before),numpy_helper.to_array(after)
                assert np.array_equal(a.astype(b.dtype),b)
                if before.data_type==onnx.TensorProto.FLOAT16:
                    assert after.data_type==onnx.TensorProto.FLOAT and b.dtype==np.float32
                    values+=a.size
            onnx.checker.check_model(lift);onnx.save(lift,target)
            rec['models'][name]={'sha256':sha(target),'source_sha256':sha(source),'file':str(target),
                                 'precision':'fp32','exact_promoted_fp16_initializer_elements':values,
                                 'input_type':lift.graph.input[0].type.tensor_type.elem_type,'output_type':lift.graph.output[0].type.tensor_type.elem_type}
            assert rec['models'][name]['input_type']==rec['models'][name]['output_type']==onnx.TensorProto.FLOAT
        else:
            shutil.copy2(source,target);assert sha(target)==sha(source)
            rec['models'][name]={'sha256':sha(target),'source_sha256':sha(source),'file':str(target),'precision':'fp16'}
    cache=DEST/'cache/vulkan';cache.mkdir(parents=True)
    for name,digest in prior['piece_artifact_sha256'].items():
        if any(f'-bloc{k}-' in name for k in (2,3,4)):
            shutil.copy2(STOCK/name,cache/name);assert sha(cache/name)==digest;rec['cache_initial'][name]=digest
    assert len(rec['cache_initial'])==3
    shutil.copy2(STOCK/'autotune.tsv',cache/'autotune.tsv');rec['autotune_initial_sha256']=sha(cache/'autotune.tsv')
    db=json.loads((g.BUILD/'compile_commands.json').read_text());spec=next(e for e in db if e['file'].endswith('/rife_fused_chain_test.cpp'))
    with tempfile.TemporaryDirectory(prefix='rife-mixed-compile-',dir='/dev/shm') as tmp:
        d=Path(tmp);gl=d/'glsl';gl.mkdir();common=(g.GLSL/'rife_fused.glsl').read_text()
        common=g.replace(common,'float mix4(',g.FORMULA+'float mix4(')
        common=g.replace(common,'  return unpackHalf2x16(packHalf2x16(vec2(v, 0.0))).x;',
                         '#ifdef MIXED_EARLY\n  return v;\n#else\n  return unpackHalf2x16(packHalf2x16(vec2(v, 0.0))).x;\n#endif')
        (gl/'rife_fused.glsl').write_text(common)
        entry=(g.GLSL/'rife_fused_entry.comp').read_text()
        entry=g.replace(entry,'buffer Encode { KIRARI_TENSOR v[]; }','buffer Encode { float v[]; }')
        entry=g.replace(entry,'buffer X { KIRARI_TENSOR v[]; }','buffer X { float v[]; }')
        entry=g.replace(entry,'= KIRARI_TENSOR(v);','= v;')
        glue=(g.GLSL/'rife_fused_glue.comp').read_text()
        glue=g.replace(glue,'FusedTap tap = pixel_tap(px, py, fl[2u * n], fl[2u * n + 1u], pc.width, pc.height);',g.GLUE_CALL)
        glue=g.replace(glue,'buffer Encode { KIRARI_TENSOR v[]; }','buffer Encode { float v[]; }')
        for n in (0,1):glue=g.replace(glue,f'buffer Y{n} {{ KIRARI_TENSOR v[]; }}',f'buffer Y{n} {{ float v[]; }}')
        early_glue=glue
        for n in (2,3):early_glue=g.replace(early_glue,f'buffer Y{n} {{ KIRARI_TENSOR v[]; }}',f'buffer Y{n} {{ float v[]; }}')
        early_glue=g.replace(early_glue,'buffer X { KIRARI_TENSOR v[]; }','buffer X { float v[]; }')
        early_glue=g.replace(early_glue,'= KIRARI_TENSOR(acc[c] * norm);','= acc[c] * norm;')
        finish=g.replace((g.GLSL/'rife_fused_finish.comp').read_text(),'FusedTap tap = pixel_tap(x, y, fl[2u * n], fl[2u * n + 1u], pc.width, pc.height);',g.GLUE_CALL)
        cast='''#version 450
#extension GL_EXT_shader_16bit_storage : require
layout(local_size_x=256) in;
layout(std430,binding=0) readonly buffer Input { float16_t v[]; } a;
layout(std430,binding=1) writeonly buffer Output { float v[]; } b;
layout(push_constant) uniform Push { uint n; } pc;
void main(){uint i=gl_GlobalInvocationID.x;if(i<pc.n)b.v[i]=float(a.v[i]);}
'''
        # Finish uses the exact original normalized common bytes, not changed conditional definitions.
        finish_include=gl/'finish-inc';finish_include.mkdir()
        (finish_include/'rife_fused.glsl').write_text(g.replace((g.GLSL/'rife_fused.glsl').read_text(),'float mix4(',g.FORMULA+'float mix4('))
        words=[]
        for name,content in [('cast',cast),('entry',entry),('early',early_glue),('late',glue),('finish',finish)]:
            folder=finish_include if name=='finish' else gl;source=folder/(name+'.comp');source.write_text(content);spv=d/(name+'.spv')
            cmd=['/usr/bin/glslc','--target-env=vulkan1.2','-Werror','-O','-I',str(folder),'-I',str(g.GLSL),'-I',str(g.BUILD/'src/kernels/glsl'),'-DKIRARI_TENSOR_F16']
            if name=='early':cmd+=['-DMIXED_EARLY']
            cmd+=['-o',str(spv),str(source)];subprocess.run(cmd,check=True);subprocess.run(['spirv-val','--target-env','vulkan1.2',str(spv)],check=True)
            blob=spv.read_bytes();assert len(blob)%4==0;values=struct.unpack('<'+'I'*(len(blob)//4),blob)
            words.append('inline constexpr std::uint32_t '+name+'[]={'+','.join(hex(v)+'u' for v in values)+'};')
            dis=subprocess.check_output(['spirv-dis',str(spv)],text=True)
            rec['shaders'][name]={'source_sha256':sha(source),'spirv_sha256':sha(spv),'words':len(values),'no_contraction':dis.count('NoContraction')}
            rec['commands'][name]=cmd
        assert rec['shaders']['finish']['spirv_sha256']==prior['shader']['finish']['spirv_sha256']
        (d/'mixed_spirv.h').write_text('#pragma once\n#include <cstdint>\nnamespace mixed_spirv {\n'+'\n'.join(words)+'\n}\n')
        probe=(HERE/'stage_probe.inc').read_text();helpers=probe[probe.index('namespace kirari::gpu::vk::test {'):probe.index('TEST_CASE("Diagnostic étage')]
        helper=d/'mixed_helpers.inc';helper.write_text(probe[:probe.index('namespace kirari::gpu::vk {')]+helpers+'} // namespace kirari::gpu::vk::test\n')
        wrapper=d/'mixed.cpp';wrapper.write_text(f'#include "{g.BASE/"tests/unit/vk_backend/rife_fused_chain_test.cpp"}"\n#include "{helper}"\n#include "{HERE/"mixed_probe.inc"}"\n')
        for rel in ('src/gpu/vulkan/backend/rife_fused_engine.cpp','src/gpu/vulkan/backend/net_build.cpp','src/gpu/vulkan/compute/queue.cpp','src/gpu/vulkan/compute/memory.cpp','tests/unit/vk_backend/backend_rig.cpp','tests/unit/vk_backend/rife_fused_chain_test.cpp'):
            assert (g.UP/'src'/rel).read_bytes()==(g.BASE/rel).read_bytes(),rel
        obj=d/'mixed.o';raw=shlex.split(spec['command']);args=[raw[0],'-I'+str(d),'-I'+str(g.BASE/'tests/unit/vk_backend')];i=1
        while i<len(raw):
            a=raw[i];i+=1
            if a=='-o':i+=1;continue
            if a=='-c' or a==spec['file']:continue
            args.append(a.replace(str(g.UP/'src/src'),str(g.BASE/'src')).replace(str(g.UP/'src/tests/support'),str(g.BASE/'tests/support')))
        args+=['-O1','-c',str(wrapper),'-o',str(obj)];subprocess.run(args,check=True,cwd=spec['directory']);rec['commands']['compile']=args
        line=subprocess.check_output(['ninja','-C',str(g.BUILD),'-t','commands','kirari_vk_backend_tests'],text=True).splitlines()[-1]
        link=shlex.split(line);assert link[:2]==[':','&&'] and link[-2:]==['&&',':'];link=link[2:-2]
        old='tests/unit/vk_backend/CMakeFiles/kirari_vk_backend_tests.dir/rife_fused_chain_test.cpp.o';assert link.count(old)==1
        link=[str(obj) if x==old else x for x in link if not x.startswith('-Wl,--dependency-file=')];link[link.index('-o')+1]=str(BIN)
        subprocess.run(link,check=True,cwd=g.BUILD);rec['commands']['link']=link
    rec['binary']=str(BIN);rec['binary_sha256']=sha(BIN);rec['scratch_bytes']=sum(p.stat().st_size for p in DEST.rglob('*') if p.is_file())
    assert rec['scratch_bytes']<=128*1024**2
    for scene in ('stress','anime','calibration'):
        p=s.DUMPS/('rife_v4.25-'+scene+('-public-input.f32' if scene=='stress' else '-input.f32'))
        rec.setdefault('inputs',{})[scene]={'path':str(p),'sha256':sha(p)}
    RESULT.write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n');print('CPU mixed build PASS',rec['binary_sha256'])


if __name__=='__main__':main()
