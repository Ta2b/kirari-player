#!/usr/bin/env python3
"""Generate the small RC11 private mixed-engine overlay, never touching production."""
import json
from pathlib import Path

import grid_variant_build as g

HERE=g.HERE
BACKEND=Path('gpu/vulkan/backend')


def overlay(dest):
    base=g.BASE/'src'/BACKEND
    out=dest/BACKEND;out.mkdir(parents=True)
    r=g.replace
    header=(base/'rife_fused_engine.h').read_text()
    header=r(header,'  std::expected<std::unique_ptr<Recording>, Refusal> record_entry(const BufferView& input);',
             '  std::expected<std::unique_ptr<Recording>, Refusal> record_cast(const BufferView& input);\n  std::expected<std::unique_ptr<Recording>, Refusal> record_entry(const BufferView& input);')
    header=r(header,'  BufferView scratch(std::size_t offset, std::int64_t elements) const;',
             '  BufferView scratch(std::size_t offset, std::int64_t elements, std::size_t bytes = 2) const;')
    header=r(header,'                   const std::optional<BufferView>& encoded_from);',
             '                   const std::optional<BufferView>& encoded_from, Recording& cast);')
    header=r(header,'  kernels::RifeFusedLayout layout_;','  kernels::RifeFusedLayout layout_;\n  std::size_t rgb32_offset_ = 0;')
    (out/'rife_fused_engine.h').write_text(header)
    engine=(base/'rife_fused_engine.cpp').read_text()
    engine=r(engine,'#include "gpu/vulkan/backend/rife_fused_engine.h"','#include "gpu/vulkan/backend/rife_fused_engine.h"\n#include "mixed_spirv.h"')
    engine=engine.replace('rife-fused-vk:','rife-fused-vk-mixed-v1:')
    engine=r(engine,'constexpr VkDeviceSize kHalf = 2;', '''constexpr VkDeviceSize kHalf = 2;
constexpr std::size_t block_bytes(int k) { return k < 2 ? 4U : 2U; }
constexpr kernels::RifeFusedPlan kPrivatePlan{.blocks=5,.reduce={8,8,4,2,1}};

bool private_key(const RifeFusedKey& key) {
  return key.height==384 && key.width==640 && key.plan==kPrivatePlan &&
         !key.motion && key.warp==kernels::RifeWarp::Bilinear;
}

constexpr kernels::RifeFusedLayout mixed_layout(std::size_t& rgb32) {
  constexpr int h=384,w=640;
  kernels::RifeFusedLayout layout;
  std::size_t at=0;
  const auto take=[&at](std::int64_t n,std::size_t bytes) {
    const auto begin=at; at+=kernels::fused_align(static_cast<std::size_t>(n)*bytes);return begin;
  };
  rgb32=take(6LL*h*w,4);
  layout.encode=take(8LL*h*w,4);
  for(int k=0;k<5;++k) {
    const auto i=static_cast<std::size_t>(k);
    layout.x[i]=take(kernels::rife_fused_x(kPrivatePlan,k,h,w).elements(),block_bytes(k));
    layout.y[i]=take(kernels::rife_fused_y(kPrivatePlan,k,h,w).elements(),block_bytes(k));
  }
  layout.bytes=at; return layout;
}

constexpr bool layout_contract() {
  std::size_t rgb=0;const auto l=mixed_layout(rgb);
  if(rgb!=0 || l.encode<6U*384U*640U*4U || l.x[0]<l.encode+8U*384U*640U*4U)return false;
  for(int k=0;k<5;++k){
    const auto i=static_cast<std::size_t>(k),next=k==4?l.bytes:l.x[i+1];
    if(l.x[i]%256 || l.y[i]%256 || l.y[i]<l.x[i]+static_cast<std::size_t>(kernels::rife_fused_x(kPrivatePlan,k,384,640).elements())*block_bytes(k) ||
       next<l.y[i]+static_cast<std::size_t>(kernels::rife_fused_y(kPrivatePlan,k,384,640).elements())*block_bytes(k))return false;
  }
  return true;
}
static_assert(layout_contract());''')
    engine=r(engine,'  if (!kernels::rife_fused_size_valid(key.plan, key.height, key.width))\n    return refuse(RefusalCode::ShapeInvalid,',
             '  if (!private_key(key))\n    return refuse(RefusalCode::ShapeInvalid,')
    engine=r(engine,'  // Chaque morceau : une entrée et une sortie FP16 de la forme du découpage.',
             '  // Prototype privé : E/B0/B1 réellement F32, autres pièces F16, contrat externe half.')
    engine=r(engine,'                         const ir::Dims& out) -> std::expected<void, Refusal> {',
             '                         const ir::Dims& out, ir::DataType precision) -> std::expected<void, Refusal> {')
    engine=r(engine,'    if (x.type != ir::DataType::F16 || y.type != ir::DataType::F16 || x.dims != in || y.dims != out) {',
             '    if (x.type != precision || y.type != precision || x.dims != in || y.dims != out) {')
    engine=r(engine,'    return {};\n  };\n  // Une image à la fois', '''    if (precision==ir::DataType::F32) {
      for (const auto& t:g.tensors) if(t.type==ir::DataType::F16)
        return refuse(RefusalCode::InputMismatch,"prototype RIFE : graphe prefixe non F32");
      for (const auto& d:piece.net().program().dispatches)
        if(d.shader.contains("f16") || d.shader.contains("tf32") || d.shader.contains("fp8"))
          return refuse(RefusalCode::InputMismatch,"prototype RIFE : dispatch prefixe non F32");
    }
    return {};
  };
  // Une image à la fois''')
    engine=r(engine,'{1, kFusedEncodePlanes / 2, h, w}); !ok)','{1, kFusedEncodePlanes / 2, h, w},ir::DataType::F32); !ok)')
    engine=r(engine,'{1, x.channels, x.height, x.width}, {1, y.channels, y.height, y.width});',
             '{1, x.channels, x.height, x.width}, {1, y.channels, y.height, y.width},\n                         k<2?ir::DataType::F32:ir::DataType::F16);')
    engine=r(engine,'  engine->layout_ = kernels::rife_fused_layout(key.plan, h, w);',
             '  engine->layout_ = mixed_layout(engine->rgb32_offset_);')
    engine=r(engine,'BufferView RifeFusedEngine::scratch(std::size_t offset, std::int64_t elements) const {',
             'BufferView RifeFusedEngine::scratch(std::size_t offset, std::int64_t elements,std::size_t bytes) const {')
    engine=r(engine,'.size = static_cast<VkDeviceSize>(elements) * kHalf};','.size = static_cast<VkDeviceSize>(elements) * bytes};')
    engine=r(engine,'Done record_rife_fused_entry(',g.PRIVATE_RUN+'Done record_rife_fused_entry(')
    engine=r(engine,'return detail::run(pipelines, recorder, "rife_fused_entry", Precision::F16, {}, buffers, {},',
             'return grid_private_run(pipelines, recorder, "rife_mixed_entry", mixed_spirv::entry, {}, buffers,')
    engine=r(engine,'y.size() < static_cast<std::size_t>(k)','y.size() != 4U')
    engine=r(engine,'static_cast<std::size_t>(std::min(s, k - 1));  // absente : liée à la dernière, non lue',
             'static_cast<std::size_t>(k==1?0:s);  // k1 quatre bindings F32 ; k>=2 types fixes, absents non lus')
    engine=r(engine,'return detail::run(pipelines, recorder, "rife_fused_glue", Precision::F16, {}, buffers, {},',
             '''const bool early=k==1;
  return grid_private_run(pipelines, recorder, early?"rife_mixed_glue_early":"rife_mixed_glue_late",
                     early?std::span<const std::uint32_t>(mixed_spirv::early):std::span<const std::uint32_t>(mixed_spirv::late), {}, buffers,''')
    engine=r(engine,'return detail::run(pipelines, recorder, "rife_fused_finish", Precision::F16, constants, buffers, {},',
             'return grid_private_run(pipelines, recorder, "rife_mixed_finish", mixed_spirv::finish, constants, buffers,')
    engine=r(engine,'scratch(layout_.encode, half_planes);','scratch(layout_.encode, half_planes,4);')
    engine=r(engine,'scratch(layout_.encode + static_cast<std::size_t>(first.size), half_planes);',
             'scratch(layout_.encode + static_cast<std::size_t>(first.size), half_planes,4);')
    engine=r(engine,'const std::optional<BufferView>& encoded_from) {','const std::optional<BufferView>& encoded_from, Recording& cast) {')
    engine=r(engine,'  const auto image = [&](int first_plane) {\n    return BufferView{.buffer = input.buffer,\n                      .offset = input.offset + static_cast<VkDeviceSize>(first_plane * plane) * kHalf,\n                      .size = static_cast<VkDeviceSize>(3 * plane) * kHalf};\n  };',
             '''  if (auto ok=queue.submit(cast); !ok) return ok;
  const auto image = [&](int first_plane) {
    return scratch(rgb32_offset_ + static_cast<std::size_t>(first_plane*plane)*4U,3*plane,4);
  };''')
    engine=r(engine,'scratch(layout_.encode, (kFusedEncodePlanes / 2) * plane);',
             'scratch(layout_.encode, (kFusedEncodePlanes / 2) * plane,4);')
    engine=r(engine,'scratch(layout_.encode + static_cast<std::size_t>(encode_a.size), (kFusedEncodePlanes / 2) * plane);',
             'scratch(layout_.encode + static_cast<std::size_t>(encode_a.size), (kFusedEncodePlanes / 2) * plane,4);')
    engine=r(engine,'std::expected<std::unique_ptr<Recording>, Refusal> RifeFusedEngine::record_entry(',
             '''std::expected<std::unique_ptr<Recording>, Refusal> RifeFusedEngine::record_cast(const BufferView& input) {
  auto recorder=Recorder::begin(context_,memory_);if(!recorder)return std::unexpected(recorder.error());
  const auto n=u32(6*height_*width_);
  const std::array buffers{input,scratch(rgb32_offset_,n,4)};
  if(auto ok=grid_private_run(pipelines_,*recorder,"rife_mixed_cast",mixed_spirv::cast,{},buffers,
                              detail::bytes_of(n),{(n+255U)/256U,1,1}); !ok)return std::unexpected(ok.error());
  return recorder->finish();
}

std::expected<std::unique_ptr<Recording>, Refusal> RifeFusedEngine::record_entry(''')
    assert engine.count('scratch(layout_.encode, kFusedEncodePlanes * plane)')==2
    engine=engine.replace('scratch(layout_.encode, kFusedEncodePlanes * plane)','scratch(layout_.encode, kFusedEncodePlanes * plane,4)')
    engine=r(engine,'scratch(layout_.x[0], kernels::rife_fused_x(plan_, 0, height_, width_).elements()));',
             'scratch(layout_.x[0], kernels::rife_fused_x(plan_, 0, height_, width_).elements(),4));')
    engine=r(engine,'  y.reserve(static_cast<std::size_t>(k));\n  for (int s = 0; s < k; ++s)\n    y.push_back(scratch(layout_.y[static_cast<std::size_t>(s)],\n                        kernels::rife_fused_y(plan_, s, height_, width_).elements()));',
             '''  y.reserve(4U);
  for (int s=0; s<4; ++s)
    y.push_back(scratch(layout_.y[static_cast<std::size_t>(s)],
                        kernels::rife_fused_y(plan_,s,height_,width_).elements(),block_bytes(s)));''')
    engine=r(engine,'scratch(layout_.x[i], kernels::rife_fused_x(plan_, k, height_, width_).elements()), y);',
             'scratch(layout_.x[i], kernels::rife_fused_x(plan_, k, height_, width_).elements(),block_bytes(k)), y);')
    engine=r(engine,'  glue->io = io;\n  auto entry',
             '  glue->io = io;\n  auto cast=record_cast(input);if(!cast)return std::unexpected(cast.error());\n  glue->steps.push_back(std::move(*cast));\n  auto entry')
    engine=r(engine,'encode_pair(queue, *input, hint, encoded_from);','encode_pair(queue, *input, hint, encoded_from,*(*glue)->steps[0]);')
    engine=r(engine,'queue.submit(*(*glue)->steps[i]);','queue.submit(*(*glue)->steps[i+1]);')
    engine=r(engine,'scratch(layout_.x[i], x.elements()),\n                          scratch(layout_.y[i], y.elements()));',
             'scratch(layout_.x[i], x.elements(),block_bytes(k)),\n                          scratch(layout_.y[i], y.elements(),block_bytes(k)));')
    (out/'rife_fused_engine.cpp').write_text(engine)
    # Les deux TU consommatrices de la classe privée recompilées ensemble, contrat public inchangé.
    (out/'vulkan_backend.cpp').write_text((base/'vulkan_backend.cpp').read_text())
    loader=(base/'vulkan_rife_fused.cpp').read_text()
    rec=json.loads((HERE/'mixed-build-v1.json').read_text())
    names=[Path(rec['models'][n]['file']).name.removesuffix('.fp32.onnx')+'.onnx' if i<3 else Path(rec['models'][n]['file']).name
           for i,n in enumerate(('encode','bloc0','bloc1','bloc2','bloc3','bloc4'))]
    data=[rec['models'][n] for n in ('encode','bloc0','bloc1','bloc2','bloc3','bloc4')]
    arr=lambda values:'{'+','.join('"'+v+'"' for v in values)+'}'
    loader=r(loader,'namespace {}  // namespace',f'''namespace {{
constexpr kernels::RifeFusedPlan kMixedPlan{{.blocks=5,.reduce={{8,8,4,2,1}}}};
constexpr std::array<std::string_view,6> kNames{arr(names)};
constexpr std::array<std::string_view,6> kSourceSha{arr([d['source_sha256'] for d in data])};
constexpr std::array<std::string_view,6> kRunSha{arr([d['sha256'] for d in data])};

std::expected<ModelSpec,Refusal> mixed_spec(const std::filesystem::path& folder,std::size_t i) {{
  if(i>=kNames.size()) return refuse(RefusalCode::InputMismatch,"prototype RIFE : morceau inconnu");
  const auto original=folder/core::path_from_utf8(kNames[i]);
  auto source=prepare::sha256_file(original);
  if(!source || *source!=kSourceSha[i])return refuse(RefusalCode::GraphInvalid,"prototype RIFE : source SHA differente");
  auto path=original;
  if(i<3)path=folder/core::path_from_utf8(core::to_utf8(original.stem())+".fp32.onnx");
  auto digest=prepare::sha256_file(path);
  if(!digest || *digest!=kRunSha[i])return refuse(RefusalCode::GraphInvalid,"prototype RIFE : lift precis non atteste");
  return ModelSpec{{.id=core::to_utf8(path.stem()),.onnx_path=path,.sha256=*digest,
                    .precision=i<3?TensorType::F32:TensorType::F16}};
}}

Shape mixed_shape(std::size_t i) {{
  if(i==0)return Shape{{.dims={{1,3,384,640}}}};
  const auto x=kernels::rife_fused_x(kMixedPlan,static_cast<int>(i)-1,384,640);
  return Shape{{.dims={{1,x.channels,x.height,x.width}}}};
}}

bool mixed_manifest(const prepare::RifeFusedManifest& m) {{
  if(m.height!=384 || m.width!=640 || m.plan!=kMixedPlan || m.output!=prepare::RifeFusedOutput::Image || m.pieces.size()!=kNames.size())return false;
  for(std::size_t i=0;i<kNames.size();++i)if(m.pieces[i]!=kNames[i])return false;
  return true;
}}
}}  // namespace''')
    loader=r(loader,'  const int h = manifest->height;',
             '  if(!mixed_manifest(*manifest))return refuse(RefusalCode::FeatureUnavailable,"prototype RIFE : seul 4.25 384x640 image bilineaire");\n  const int h = manifest->height;')
    start=loader.index('    const std::filesystem::path onnx =');end=loader.index('    Progress part{',start)
    loader=loader[:start]+'''    auto piece=mixed_spec(folder,i);
    if(!piece)return std::unexpected(piece.error());
    const Shape input=mixed_shape(i);
'''+loader[end:]
    loader=r(loader,'auto built = build(piece,','auto built = build(*piece,')
    loader=r(loader,'  std::vector<std::unique_ptr<VulkanEngine>> pieces;\n  for (const std::string& path : key->artifacts) {',
             '''  if(key->height!=384 || key->width!=640 || key->plan!=kMixedPlan || key->motion || key->warp!=kernels::RifeWarp::Bilinear)
    return refuse(RefusalCode::FeatureUnavailable,"prototype RIFE : cle mixte hors contrat");
  std::vector<std::unique_ptr<VulkanEngine>> pieces;
  for(std::size_t i=0;i<key->artifacts.size();++i) {
    const auto& path=key->artifacts[i];
    auto spec=mixed_spec(artifact.path.parent_path(),i);if(!spec)return std::unexpected(spec.error());
    const auto shape=mixed_shape(i);
    if(core::path_from_utf8(path)!=artifact_path(*spec,ShapeSet{.min=shape,.opt=shape,.max=shape}))
      return refuse(RefusalCode::GraphInvalid,"prototype RIFE : cle de piece mixte differente");''')
    loader=r(loader,'"RIFE fusionné chargé : {}×{}, {} blocs, sortie {}",','"RIFE fusionné chargé : {}×{}, {} blocs, sortie {} [RIFE_VK_MIXED_PRIVATE_V1]",')
    (out/'vulkan_rife_fused.cpp').write_text(loader)
    entry=(base/'entry.cpp').read_text()
    entry=r(entry,'#include "gpu/vulkan/backend/entry_points.h"','#include "gpu/vulkan/backend/entry_points.h"\n#include <cstdlib>\n#include <string_view>')
    entry=r(entry,'  return {};','''  const char* opt=std::getenv("KIRARI_AB_RIFE_VK_GRID_PRIVATE");  // env: banc privé
  kirari::gpu::vk::BackendOptions options;
  options.rife_fused_for_tests=opt!=nullptr && std::string_view(opt)=="1";
  return options;''')
    (out/'entry.cpp').write_text(entry)
    return out
