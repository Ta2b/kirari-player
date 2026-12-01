#!/usr/bin/env python3
"""CPU-only exact one-piece precision extension, RIFE4.25 1088x1920 motion only."""
import copy
import json
import struct
import subprocess
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
import grid_variant_build as g
import mixed_engine_build as eb
import mixed_wide_cpu as wide
import mixed_motion_engine as motion
import stage_oracle as s

REPORT=wide.REPORT/'motion-b2-private'; DEST=g.UP/'rife-motion-b2-engine-private-v1'
ENGINE_REPORT=REPORT/'engine-private'; RESULT=ENGINE_REPORT/'build-v1.json'
MODELS=g.UP/'rife-motion-b2-models-v1'; MODEL_REC=REPORT/'piece-b2-v1.json'
PREFIX='rife-fused-vk-mixed-motion-b2-v1:'
base_regenerate=eb.regenerate


def lift():
    c=json.loads(wide.RECEIPT.read_text())['contracts']['425-1080'];row=c['pieces'][3]
    original=wide.DEST/'models'/row['source_name'];assert g.sha(original)==row['source_sha256']
    model=onnx.load(original);fp32=s.promote(copy.deepcopy(model));s.shape_output(fp32,(1,52,136,240));onnx.checker.check_model(fp32)
    n=0
    for a,b in zip(model.graph.initializer,fp32.graph.initializer,strict=True):
        x,y=numpy_helper.to_array(a),numpy_helper.to_array(b);assert a.name==b.name and np.array_equal(x.astype(y.dtype),y)
        if a.data_type==onnx.TensorProto.FLOAT16:assert b.data_type==onnx.TensorProto.FLOAT;n+=x.size
    assert n>0 and all(x.type.tensor_type.elem_type==onnx.TensorProto.FLOAT for x in (*fp32.graph.input,*fp32.graph.output))
    MODELS.mkdir();run=MODELS/(original.stem+'.fp32.onnx');onnx.save(fp32,run)
    model_rec={'source':str(original),'source_sha256':row['source_sha256'],'run_name':run.name,'run_sha256':g.sha(run),'run_path':str(run),'precision':'fp32','exact_promoted_initializers':n,'output_shape':[1,52,136,240], 'gpu_accessed':False}
    MODEL_REC.write_text(json.dumps(model_rec,indent=2)+'\n')


def overlay(dest):
    out=motion.overlay(dest);r=g.replace;model=json.loads(MODEL_REC.read_text())
    engine=(out/'rife_fused_engine.cpp').read_text()
    engine=r(engine,'return k < 2 ? 4U : 2U;','return k < 3 ? 4U : 2U;')
    engine=r(engine,'''  const bool shape=(key.height==384 && key.width==640) || (key.height==1088 && key.width==1920);
  return shape && (key.plan==kPlan425 || key.plan==kPlan422) && (!key.motion || key.height==1088) && key.warp==kernels::RifeWarp::Bilinear;''',
             '''  return key.height==1088 && key.width==1920 && key.plan==kPlan425 && key.motion && key.warp==kernels::RifeWarp::Bilinear;''')
    engine=r(engine,'k<2?ir::DataType::F32:ir::DataType::F16','k<3?ir::DataType::F32:ir::DataType::F16')
    engine=r(engine,'static_cast<std::size_t>(k==1?0:s);  // k1 quatre bindings F32 ; k>=2 types fixes, absents non lus',
             'static_cast<std::size_t>(k<=2?std::min(s,k-1):s);  // k1/k2: quatre bindings F32; absents aliasent le dernier produit')
    engine=r(engine,'const bool early=k==1;','const bool early=k<=2;')
    assert engine.count('rife-fused-vk-mixed-motion-v1:')==2
    engine=engine.replace('rife-fused-vk-mixed-motion-v1:',PREFIX).replace('"rife_mixed_','"rife_motion_b2_')
    # kPlan422 remains in compile-time layout assertions, not a runtime accepted key.
    (out/'rife_fused_engine.cpp').write_text(engine)
    loader=(out/'vulkan_rife_fused.cpp').read_text()
    # Modify only the one source/model contract row. Avoid replacing the same SHA in source attestation.
    lines=loader.splitlines(keepends=True);rows=[i for i,line in enumerate(lines) if '.height=1088,.width=1920' in line and '.blocks=5' in line]
    assert len(rows)==1;index=rows[0];left,right=lines[index].split('.run_sha=',1)
    lines[index]=left+'.run_sha='+r(right,model['source_sha256'],model['run_sha256']);loader=''.join(lines)
    loader=r(loader,'for(const auto& c:kContracts)if(c.height==h && c.width==w && c.plan==plan)return &c;',
             'if(h!=1088 || w!=1920 || plan.blocks!=5)return nullptr;\n  for(const auto& c:kContracts)if(c.height==h && c.width==w && c.plan==plan)return &c;')
    loader=r(loader,'if(i<3)path=','if(i<4)path=');loader=r(loader,'.precision=i<3?TensorType::F32:TensorType::F16','.precision=i<4?TensorType::F32:TensorType::F16')
    loader=r(loader,'(m.output!=prepare::RifeFusedOutput::Image && (m.output!=prepare::RifeFusedOutput::Motion || m.height!=1088))','m.output!=prepare::RifeFusedOutput::Motion')
    loader=r(loader,'if(!contract || (key->motion && key->height!=1088) || key->warp!=kernels::RifeWarp::Bilinear)','if(!contract || !key->motion || key->warp!=kernels::RifeWarp::Bilinear)')
    loader=r(loader,'RIFE_VK_MIXED_MOTION_PRIVATE_V1','RIFE_VK_MIXED_MOTION_B2_PRIVATE_V1');(out/'vulkan_rife_fused.cpp').write_text(loader)
    entry=(out/'entry.cpp').read_text();entry=r(entry,'KIRARI_AB_RIFE_VK_GRID_MOTION_PRIVATE','KIRARI_AB_RIFE_VK_GRID_MOTION_B2_PRIVATE');(out/'entry.cpp').write_text(entry)
    return out


def regenerate(d,prior):
    hashes=base_regenerate(d,prior);gl=d/'glsl';source=gl/'late.comp';stock_hash=hashes['late']
    modified=g.replace(source.read_text(),'buffer Y2 { KIRARI_TENSOR v[]; }','buffer Y2 { float v[]; }');source.write_text(modified)
    spv=d/'late.spv';cmd=['/usr/bin/glslc','--target-env=vulkan1.2','-Werror','-O','-I',str(gl),'-I',str(g.GLSL),'-I',str(g.BUILD/'src/kernels/glsl'),'-DKIRARI_TENSOR_F16','-o',str(spv),str(source)]
    subprocess.run(cmd,check=True);subprocess.run(['spirv-val','--target-env','vulkan1.2',str(spv)],check=True)
    blob=spv.read_bytes();word=struct.unpack('<'+'I'*(len(blob)//4),blob)
    header=d/'mixed_spirv.h';text=header.read_text();line=next(x for x in text.splitlines() if x.startswith('inline constexpr std::uint32_t late[]='))
    header.write_text(g.replace(text,line,'inline constexpr std::uint32_t late[]={'+','.join(hex(v)+'u' for v in word)+'};'))
    hashes['late']=g.sha(spv);assert hashes['late']!=stock_hash
    (ENGINE_REPORT/'shader-delta-v1.json').write_text(json.dumps({'change':'late Y2 SSBO F16 -> F32; early SPIR-V reused for B2, q identity; no other shader change','prior_late_sha256':stock_hash,'candidate_late_sha256':hashes['late'],'candidate_source_sha256':g.sha(source),'command':cmd},indent=2)+'\n')
    return hashes


def main():
    prev=json.loads((wide.REPORT/'motion-private/gpu-425-1080-stress1080-v2.json').read_text());assert prev['status']=='red-unchanged-gate'
    proxy=json.loads((wide.REPORT/'motion-private/cpu-425-1080-stress1080-b2-fp32-v1.json').read_text());assert proxy['admitted_rgb55_proxy']
    if REPORT.exists():
        # A purely mechanical first attempt stopped during overlay construction (prefix occurs twice).
        assert MODEL_REC.is_file() and not RESULT.exists() and (ENGINE_REPORT/'overlay').is_dir() and not list(DEST.iterdir())
        partial=REPORT/'failed-prefix-overlay-v1';assert not partial.exists();ENGINE_REPORT.rename(partial);DEST.rmdir()
        row=json.loads(MODEL_REC.read_text());assert g.sha(row['source'])==row['source_sha256'] and g.sha(row['run_path'])==row['run_sha256']
    else:
        assert not MODELS.exists() and not DEST.exists();REPORT.mkdir();lift()
    eb.REPORT=ENGINE_REPORT;eb.RESULT=RESULT;eb.DEST=DEST;eb.overlay=overlay;eb.regenerate=regenerate
    eb.MODULE_SCOPE='exact 4.25 1088x1920 motion only E/B0/B1/B2 real FP32, B3/B4 unchanged F16, no GPU/production'
    eb.MODULE_MARKER=b'RIFE_VK_MIXED_MOTION_B2_PRIVATE_V1';eb.main()


if __name__=='__main__':main()
