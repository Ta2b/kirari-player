#!/usr/bin/env python3
"""CPU-only local dual image/motion source switching. No overlap with public catalogue convergence."""
import json
import shutil
import struct
from pathlib import Path

import grid_variant_build as g
import mixed_engine_build as eb
import mixed_motion_engine as motion
import mixed_motion_b2_engine as b2
import mixed_wide_cpu as wide

REPORT=wide.REPORT/'dual-engine-private';DEST=g.UP/'rife-dual-engine-private-v1';RESULT=REPORT/'build-v1.json'
PREFIX='rife-fused-vk-mixed-dual-v1:'
base_regenerate=eb.regenerate


def overlay(dest):
    out=motion.overlay(dest);r=g.replace;model=json.loads(b2.MODEL_REC.read_text());e=(out/'rife_fused_engine.cpp').read_text()
    e=r(e,'constexpr std::size_t block_bytes(int k) { return k < 2 ? 4U : 2U; }','constexpr std::size_t block_bytes(int k,bool motion) { return (k<2 || (motion && k==2)) ? 4U : 2U; }')
    e=r(e,'return shape && (key.plan==kPlan425 || key.plan==kPlan422) && (!key.motion || key.height==1088) && key.warp==kernels::RifeWarp::Bilinear;',
        'return shape && (key.plan==kPlan425 || key.plan==kPlan422) && (!key.motion || (key.height==1088 && key.width==1920 && key.plan==kPlan425)) && key.warp==kernels::RifeWarp::Bilinear;')
    e=r(e,'mixed_layout(const kernels::RifeFusedPlan& plan,int h,int w,std::size_t& rgb32)','mixed_layout(const kernels::RifeFusedPlan& plan,int h,int w,std::size_t& rgb32,bool motion)')
    e=r(e,'layout_contract(const kernels::RifeFusedPlan& plan,int h,int w)','layout_contract(const kernels::RifeFusedPlan& plan,int h,int w,bool motion)')
    e=r(e,'mixed_layout(plan,h,w,rgb)','mixed_layout(plan,h,w,rgb,motion)')
    # Four compile-time uses in the pure layout, then one live layout and private execution paths.
    start=e.index('constexpr kernels::RifeFusedLayout mixed_layout');end=e.index('static_assert(layout_contract(');segment=e[start:end];assert segment.count('block_bytes(k)')==4
    e=e[:start]+segment.replace('block_bytes(k)','block_bytes(k,motion)')+e[end:]
    for plan,h,w in (('kPlan425',384,640),('kPlan422',384,640),('kPlan425',1088,1920),('kPlan422',1088,1920)):
        e=r(e,f'static_assert(layout_contract({plan},{h},{w}));',f'static_assert(layout_contract({plan},{h},{w},false));')
    e=r(e,'static_assert(layout_contract(kPlan422,1088,1920,false));','static_assert(layout_contract(kPlan422,1088,1920,false));\nstatic_assert(layout_contract(kPlan425,1088,1920,true));')
    e=r(e,'mixed_layout(key.plan,h,w,engine->rgb32_offset_)','mixed_layout(key.plan,h,w,engine->rgb32_offset_,key.motion)')
    e=r(e,'k<2?ir::DataType::F32:ir::DataType::F16','block_bytes(k,key.motion)==4U?ir::DataType::F32:ir::DataType::F16')
    assert e.count('rife-fused-vk-mixed-motion-v1:')==2;e=e.replace('rife-fused-vk-mixed-motion-v1:',PREFIX)
    e=r(e,'''Done record_rife_fused_glue(PipelineCache& pipelines, Recorder& recorder, const kernels::RifeFusedPlan& plan,
                            int height, int width, int k, const BufferView& input, const BufferView& encode,
                            const BufferView& xk, std::span<const BufferView> y) {''',
        '''static Done record_dual_glue(PipelineCache& pipelines, Recorder& recorder, const kernels::RifeFusedPlan& plan,
                            int height, int width, int k, const BufferView& input, const BufferView& encode,
                            const BufferView& xk, std::span<const BufferView> y,bool motion) {''')
    e=r(e,'  std::array<BufferView, 7> buffers{input, encode, xk};','  const bool early=k==1 || (motion && k==2);\n  std::array<BufferView, 7> buffers{input, encode, xk};')
    e=r(e,'static_cast<std::size_t>(k==1?0:s);  // k1 quatre bindings F32 ; k>=2 types fixes, absents non lus',
        'static_cast<std::size_t>(early?std::min(s,k-1):s);  // bindings F32 precoces, absents aliasent le dernier produit')
    e=r(e,'''  const bool early=k==1;
  return grid_private_run(pipelines, recorder, early?"rife_mixed_glue_early":"rife_mixed_glue_late",
                     early?std::span<const std::uint32_t>(mixed_spirv::early):std::span<const std::uint32_t>(mixed_spirv::late), {}, buffers,''',
        '''  const auto name=early?"rife_mixed_glue_early":motion?"rife_mixed_glue_late_b2":"rife_mixed_glue_late";
  const auto shader=early?std::span<const std::uint32_t>(mixed_spirv::early):
      motion?std::span<const std::uint32_t>(mixed_spirv::late_b2):std::span<const std::uint32_t>(mixed_spirv::late);
  return grid_private_run(pipelines, recorder, name, shader, {}, buffers,''')
    # Keep the existing private free helper for callers/tests (image contract). The instance uses the mode.
    marker='Done record_rife_fused_finish(PipelineCache& pipelines, Recorder& recorder,'
    e=r(e,marker,'''Done record_rife_fused_glue(PipelineCache& pipelines, Recorder& recorder,const kernels::RifeFusedPlan& plan,
                            int height,int width,int k,const BufferView& input,const BufferView& encode,
                            const BufferView& xk,std::span<const BufferView> y) {
  return record_dual_glue(pipelines,recorder,plan,height,width,k,input,encode,xk,y,false);
}

'''+marker)
    e=r(e,'block_bytes(s)));','block_bytes(s,motion_)));')
    e=r(e,'if (auto ok = record_rife_fused_glue(','if (auto ok = record_dual_glue(')
    e=r(e,'block_bytes(k)), y);','block_bytes(k,motion_)), y,motion_);')
    assert e.count('block_bytes(k))')==2;e=e.replace('block_bytes(k))','block_bytes(k,motion_))')
    (out/'rife_fused_engine.cpp').write_text(e)
    l=(out/'vulkan_rife_fused.cpp').read_text()
    l=r(l,'const MixedContract& c,const std::filesystem::path& folder,std::size_t i) {','const MixedContract& c,const std::filesystem::path& folder,std::size_t i,bool motion) {')
    l=r(l,'if(i<3)path=','const bool fp32=i<3 || (motion && i==3);\n  if(fp32)path=')
    l=r(l,'if(!digest || *digest!=c.run_sha[i])','const std::string_view expected=motion && i==3 ? std::string_view("'+model['run_sha256']+'") : c.run_sha[i];\n  if(!digest || *digest!=expected)')
    l=r(l,'.precision=i<3?TensorType::F32:TensorType::F16','.precision=fp32?TensorType::F32:TensorType::F16')
    l=r(l,'(m.output!=prepare::RifeFusedOutput::Image && (m.output!=prepare::RifeFusedOutput::Motion || m.height!=1088))',
        '(m.output!=prepare::RifeFusedOutput::Image && (m.output!=prepare::RifeFusedOutput::Motion || m.height!=1088 || m.width!=1920 || m.plan.blocks!=5))')
    l=r(l,'mixed_spec(*contract,folder,i)','mixed_spec(*contract,folder,i,manifest->output==prepare::RifeFusedOutput::Motion)')
    l=r(l,'(key->motion && key->height!=1088)','(key->motion && (key->height!=1088 || key->width!=1920 || key->plan.blocks!=5))')
    l=r(l,'mixed_spec(*contract,artifact.path.parent_path(),i)','mixed_spec(*contract,artifact.path.parent_path(),i,key->motion)')
    l=r(l,'RIFE_VK_MIXED_MOTION_PRIVATE_V1','RIFE_VK_MIXED_DUAL_PRIVATE_V1');(out/'vulkan_rife_fused.cpp').write_text(l)
    ent=(out/'entry.cpp').read_text();ent=r(ent,'KIRARI_AB_RIFE_VK_GRID_MOTION_PRIVATE','KIRARI_AB_RIFE_VK_GRID_DUAL_PRIVATE');(out/'entry.cpp').write_text(ent)
    return out


def regenerate(d,prior):
    hashes=base_regenerate(d,prior);receipt=json.loads(b2.RESULT.read_text());source=b2.DEST/'compile/late.spv'
    assert g.sha(source)==receipt['shaders']['late'] and receipt['shaders']['late']!=hashes['late']
    spv=d/'late_b2.spv';shutil.copy2(source,spv);blob=spv.read_bytes();word=struct.unpack('<'+'I'*(len(blob)//4),blob)
    header=d/'mixed_spirv.h';text=header.read_text();line='inline constexpr std::uint32_t late_b2[]={'+','.join(hex(v)+'u' for v in word)+'};'
    header.write_text(g.replace(text,'\n}\n','\n'+line+'\n}\n'));hashes['late_b2']=g.sha(spv)
    return hashes


def main():
    for case,scene in (('425-1080','stress1080'),('425-1080','nia1080'),('422lite-1080','stress1080'),('422lite-1080','nia1080'),('422lite-360','stress360')):
        assert json.loads((wide.REPORT/f'gpu-{case}-{scene}-v1.json').read_text())['status']=='completed'
    for scene in ('stress1080','nia1080'):assert json.loads((b2.REPORT/f'gpu-425-1080-{scene}-v1.json').read_text())['status']=='completed'
    assert b2.RESULT.is_file() and not RESULT.exists();REPORT.mkdir(exist_ok=True)
    eb.REPORT=REPORT;eb.RESULT=RESULT;eb.DEST=DEST;eb.overlay=overlay;eb.regenerate=regenerate
    eb.MODULE_SCOPE='dual local exact image E/B0/B1 FP32 and only 4251080 motion E/B0/B1/B2 FP32, distinct composite key and mode-specific shader/scratch, no GPU/production'
    eb.MODULE_MARKER=b'RIFE_VK_MIXED_DUAL_PRIVATE_V1';eb.main()


if __name__=='__main__':main()
