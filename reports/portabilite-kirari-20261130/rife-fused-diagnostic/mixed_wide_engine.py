#!/usr/bin/env python3
"""Separate private extended RIFE module; CPU-only, exact four shape/model contracts."""
import json
from pathlib import Path

import grid_variant_build as g
import mixed_engine_build as eb
import mixed_engine_sources as base
import mixed_wide_cpu as wide

HERE=g.HERE;REPORT=wide.REPORT/'engine-private';DEST=Path('/dev/shm/kirari-rife-engine-wide-private-v1');RESULT=REPORT/'build-v1.json'


def contracts():
    rec=json.loads((HERE/'mixed-build-v1.json').read_text());models=rec['models']
    keys=('encode','bloc0','bloc1','bloc2','bloc3','bloc4');pieces=[]
    for i,k in enumerate(keys):
        row=models[k];n=Path(row['file']).name
        pieces.append({'source_name':n.removesuffix('.fp32.onnx')+'.onnx' if i<3 else n,
                       'source_sha256':row['source_sha256'],'run_name':n,'run_sha256':row['sha256']})
    out={'425-360':{'model':'rife_v4.25','height':384,'width':640,'reduce':[8,8,4,2,1],'pieces':pieces}}
    out.update(json.loads(wide.RECEIPT.read_text())['contracts']);return out


def extended(dest):
    out=base.overlay(dest);r=g.replace;allc=contracts()
    engine=(out/'rife_fused_engine.cpp').read_text();start=engine.index('constexpr kernels::RifeFusedPlan kPrivatePlan');end=engine.index('static_assert(layout_contract());')+len('static_assert(layout_contract());')
    engine=engine[:start]+'''constexpr kernels::RifeFusedPlan kPlan425{.blocks=5,.reduce={8,8,4,2,1}};
constexpr kernels::RifeFusedPlan kPlan422{.blocks=4,.reduce={8,4,2,1}};

bool private_key(const RifeFusedKey& key) {
  const bool shape=(key.height==384 && key.width==640) || (key.height==1088 && key.width==1920);
  return shape && (key.plan==kPlan425 || key.plan==kPlan422) && !key.motion && key.warp==kernels::RifeWarp::Bilinear;
}

constexpr kernels::RifeFusedLayout mixed_layout(const kernels::RifeFusedPlan& plan,int h,int w,std::size_t& rgb32) {
  kernels::RifeFusedLayout layout;
  std::size_t at=0;
  const auto take=[&at](std::int64_t n,std::size_t bytes) {
    const auto begin=at; at+=kernels::fused_align(static_cast<std::size_t>(n)*bytes);return begin;
  };
  rgb32=take(6LL*h*w,4);
  layout.encode=take(8LL*h*w,4);
  for(int k=0;k<plan.blocks;++k) {
    const auto i=static_cast<std::size_t>(k);
    layout.x[i]=take(kernels::rife_fused_x(plan,k,h,w).elements(),block_bytes(k));
    layout.y[i]=take(kernels::rife_fused_y(plan,k,h,w).elements(),block_bytes(k));
  }
  layout.bytes=at; return layout;
}

constexpr bool layout_contract(const kernels::RifeFusedPlan& plan,int h,int w) {
  std::size_t rgb=0;const auto l=mixed_layout(plan,h,w,rgb);
  const auto plane=static_cast<std::size_t>(h)*static_cast<std::size_t>(w);
  if(rgb!=0 || l.encode<6U*plane*4U || l.x[0]<l.encode+8U*plane*4U || (6U*plane+255U)/256U>65535U)return false;
  for(int k=0;k<plan.blocks;++k){
    const auto i=static_cast<std::size_t>(k),next=k==plan.blocks-1?l.bytes:l.x[i+1];
    if(l.x[i]%256 || l.y[i]%256 || l.y[i]<l.x[i]+static_cast<std::size_t>(kernels::rife_fused_x(plan,k,h,w).elements())*block_bytes(k) ||
       next<l.y[i]+static_cast<std::size_t>(kernels::rife_fused_y(plan,k,h,w).elements())*block_bytes(k))return false;
  }
  return true;
}
static_assert(layout_contract(kPlan425,384,640));
static_assert(layout_contract(kPlan422,384,640));
static_assert(layout_contract(kPlan425,1088,1920));
static_assert(layout_contract(kPlan422,1088,1920));'''+engine[end:]
    engine=r(engine,'mixed_layout(engine->rgb32_offset_)','mixed_layout(key.plan,h,w,engine->rgb32_offset_)')
    engine=engine.replace('rife-fused-vk-mixed-v1:','rife-fused-vk-mixed-wide-v1:')
    (out/'rife_fused_engine.cpp').write_text(engine)
    loader=(out/'vulkan_rife_fused.cpp').read_text();start=loader.index('namespace {');end=loader.index('}  // namespace',start)+len('}  // namespace')
    def arr(values):return '{'+','.join('"'+v+'"' for v in values)+'}'
    rows=[]
    for name,c in allc.items():
        p=c['pieces'];reduce=','.join(map(str,c['reduce']))
        rows.append('  MixedContract{.height='+str(c['height'])+',.width='+str(c['width'])+',.plan={.blocks='+str(len(c['reduce']))+',.reduce={'+reduce+'}},'
                    +'.names='+arr([x['source_name'] for x in p])+',.source_sha='+arr([x['source_sha256'] for x in p])+',.run_sha='+arr([x['run_sha256'] for x in p])+'}')
    helper='''namespace {
struct MixedContract {
  int height,width;
  kernels::RifeFusedPlan plan;
  std::array<std::string_view,6> names,source_sha,run_sha;
};
constexpr std::array<MixedContract,'''+str(len(rows))+'''> kContracts{
'''+',\n'.join(rows)+'''
};
const MixedContract* mixed_contract(int h,int w,const kernels::RifeFusedPlan& plan){
  for(const auto& c:kContracts)if(c.height==h && c.width==w && c.plan==plan)return &c;
  return nullptr;
}

std::expected<ModelSpec,Refusal> mixed_spec(const MixedContract& c,const std::filesystem::path& folder,std::size_t i) {
  if(i>=static_cast<std::size_t>(c.plan.blocks)+1U)return refuse(RefusalCode::InputMismatch,"prototype RIFE : morceau inconnu");
  const auto original=folder/core::path_from_utf8(c.names[i]);
  auto source=prepare::sha256_file(original);
  if(!source || *source!=c.source_sha[i])return refuse(RefusalCode::GraphInvalid,"prototype RIFE : source SHA differente");
  auto path=original;
  if(i<3)path=folder/core::path_from_utf8(core::to_utf8(original.stem())+".fp32.onnx");
  auto digest=prepare::sha256_file(path);
  if(!digest || *digest!=c.run_sha[i])return refuse(RefusalCode::GraphInvalid,"prototype RIFE : lift precis non atteste");
  return ModelSpec{.id=core::to_utf8(path.stem()),.onnx_path=path,.sha256=*digest,.precision=i<3?TensorType::F32:TensorType::F16};
}

Shape mixed_shape(const MixedContract& c,std::size_t i){
  if(i==0)return Shape{.dims={1,3,c.height,c.width}};
  const auto x=kernels::rife_fused_x(c.plan,static_cast<int>(i)-1,c.height,c.width);
  return Shape{.dims={1,x.channels,x.height,x.width}};
}

const MixedContract* mixed_manifest(const prepare::RifeFusedManifest& m){
  const auto* c=mixed_contract(m.height,m.width,m.plan);
  if(!c || m.output!=prepare::RifeFusedOutput::Image || m.pieces.size()!=static_cast<std::size_t>(c->plan.blocks)+1U)return nullptr;
  for(std::size_t i=0;i<m.pieces.size();++i)if(m.pieces[i]!=c->names[i])return nullptr;
  return c;
}
}  // namespace'''
    loader=loader[:start]+helper+loader[end:]
    loader=r(loader,'  if(!mixed_manifest(*manifest))return refuse(RefusalCode::FeatureUnavailable,"prototype RIFE : seul 4.25 384x640 image bilineaire");',
             '  const auto* contract=mixed_manifest(*manifest);\n  if(!contract)return refuse(RefusalCode::FeatureUnavailable,"prototype RIFE wide : modele/forme/grille hors contrat");')
    loader=r(loader,'mixed_spec(folder,i)','mixed_spec(*contract,folder,i)')
    loader=r(loader,'if(key->height!=384 || key->width!=640 || key->plan!=kMixedPlan || key->motion || key->warp!=kernels::RifeWarp::Bilinear)',
             'const auto* contract=mixed_contract(key->height,key->width,key->plan);\n  if(!contract || key->motion || key->warp!=kernels::RifeWarp::Bilinear)')
    loader=r(loader,'mixed_spec(artifact.path.parent_path(),i)','mixed_spec(*contract,artifact.path.parent_path(),i)')
    assert loader.count('mixed_shape(i)')==2;loader=loader.replace('mixed_shape(i)','mixed_shape(*contract,i)')
    loader=r(loader,'RIFE_VK_MIXED_PRIVATE_V1','RIFE_VK_MIXED_WIDE_PRIVATE_V1')
    (out/'vulkan_rife_fused.cpp').write_text(loader)
    entry=(out/'entry.cpp').read_text();entry=r(entry,'KIRARI_AB_RIFE_VK_GRID_PRIVATE','KIRARI_AB_RIFE_VK_GRID_WIDE_PRIVATE');(out/'entry.cpp').write_text(entry)
    return out


def main():
    # CPU feasibility precondition for each new supported contract. No shape or model is qualified GPU by this.
    requirements=(('425-1080','nia1080'),('422lite-1080','nia1080'),('422lite-360','stress360'))
    for case,fixture in requirements:
        assert json.loads((wide.REPORT/f'oracle-{case}-{fixture}-v1.json').read_text())['admitted_55db'],case
    eb.REPORT=REPORT;eb.RESULT=RESULT;eb.DEST=DEST;eb.overlay=extended
    eb.MODULE_SCOPE='separate wide private RIFE4.25 and RIFE4.22 Lite only, 384x640 and 1088x1920, fixed shape/model SHAs, reader stock/no GPU'
    eb.MODULE_MARKER=b'RIFE_VK_MIXED_WIDE_PRIVATE_V1';eb.main()


if __name__=='__main__':main()
