#!/usr/bin/env python3
"""CPU-only motion extension of wide private engine, exact 1088x1920 motion contracts."""
import json
from pathlib import Path

import grid_variant_build as g
import mixed_engine_build as eb
import mixed_wide_engine as wide_engine
import mixed_motion_cpu as cpu

REPORT=cpu.REPORT/'engine-private';DEST=Path('/dev/shm/kirari-rife-engine-motion-private-v1');RESULT=REPORT/'build-v1.json'


def overlay(dest):
    out=wide_engine.extended(dest);r=g.replace
    engine=(out/'rife_fused_engine.cpp').read_text()
    engine=r(engine,'return shape && (key.plan==kPlan425 || key.plan==kPlan422) && !key.motion && key.warp==kernels::RifeWarp::Bilinear;',
             'return shape && (key.plan==kPlan425 || key.plan==kPlan422) && (!key.motion || key.height==1088) && key.warp==kernels::RifeWarp::Bilinear;')
    engine=engine.replace('rife-fused-vk-mixed-wide-v1:','rife-fused-vk-mixed-motion-v1:')
    # Only last 4 X and 20 Y channels are needed to verify the existing finish shader. No new allocation or
    # ABI field; these are views of the same retained scratch. Exposed only in this private module/class.
    engine=r(engine,'RifeFusedEngine::~RifeFusedEngine() = default;', '''RifeFusedEngine::~RifeFusedEngine() = default;

std::array<Tensor,2> RifeFusedEngine::diagnostic_motion_tail() const {
  const int last=plan_.blocks-1;const auto i=static_cast<std::size_t>(last);
  const std::int64_t plane=std::int64_t{height_}*width_;
  const auto x=scratch(layout_.x[i]+static_cast<std::size_t>(24*plane)*2U,4*plane);
  const auto y=scratch(layout_.y[i],20*plane/4);
  return {Tensor{.type=TensorType::F16,.shape={.dims={1,4,height_,width_}},.handle=detail::handle_bits(x.buffer),.offset=x.offset},
          Tensor{.type=TensorType::F16,.shape={.dims={1,20,height_/2,width_/2}},.handle=detail::handle_bits(y.buffer),.offset=y.offset}};
}''')
    (out/'rife_fused_engine.cpp').write_text(engine)
    header=(out/'rife_fused_engine.h').read_text();header=r(header,'  std::uint64_t encodes() const { return encodes_; }',
            '  std::uint64_t encodes() const { return encodes_; }\n  std::array<Tensor,2> diagnostic_motion_tail() const;');(out/'rife_fused_engine.h').write_text(header)
    loader=(out/'vulkan_rife_fused.cpp').read_text()
    loader=r(loader,'if(!c || m.output!=prepare::RifeFusedOutput::Image || m.pieces.size()!=static_cast<std::size_t>(c->plan.blocks)+1U)return nullptr;',
             '''if(!c || (m.output!=prepare::RifeFusedOutput::Image && (m.output!=prepare::RifeFusedOutput::Motion || m.height!=1088)) ||
     m.pieces.size()!=static_cast<std::size_t>(c->plan.blocks)+1U)return nullptr;''')
    loader=r(loader,'if(!contract || key->motion || key->warp!=kernels::RifeWarp::Bilinear)',
             'if(!contract || (key->motion && key->height!=1088) || key->warp!=kernels::RifeWarp::Bilinear)')
    loader=r(loader,'RIFE_VK_MIXED_WIDE_PRIVATE_V1','RIFE_VK_MIXED_MOTION_PRIVATE_V1');(out/'vulkan_rife_fused.cpp').write_text(loader)
    entry=(out/'entry.cpp').read_text();entry=r(entry,'KIRARI_AB_RIFE_VK_GRID_WIDE_PRIVATE','KIRARI_AB_RIFE_VK_GRID_MOTION_PRIVATE');(out/'entry.cpp').write_text(entry)
    return out


def main():
    # Distinct CPU proxy receipts must exist. Owner authorizes one real strict candidate even though the
    # 4.25 stress 2x proxy was red (actual strict arithmetic differed from proxy on image); never lower gate.
    for case in ('425-1080','422lite-1080'):
        for scene in ('nia1080','stress1080'):
            rec=json.loads((cpu.REPORT/f'cpu-{case}-{scene}-v1.json').read_text())
            assert rec['case']==case and rec['fixture']==scene and rec['fields_vs_whole']['finite_and_mask_in_unit'],(case,scene)
    eb.REPORT=REPORT;eb.RESULT=RESULT;eb.DEST=DEST;eb.overlay=overlay
    eb.MODULE_SCOPE='motion private strict mixed, exact 1088x1920 RIFE4.25/4.22 Lite, image and motion guards, no GPU/production'
    eb.MODULE_MARKER=b'RIFE_VK_MIXED_MOTION_PRIVATE_V1';eb.main()


if __name__=='__main__':main()
