// Banc local dual, mêmes données exactes et consommateurs que wide image / B2 motion.
#include "gpu/vulkan/compute/image.h"
#include "gpu/vulkan/compute/sync.h"
#include "kernels/ref/color.h"
#include "kernels/ref/rife.h"
#include <iostream>

namespace kirari::gpu::vk::test {
namespace {
constexpr int dh=1088,dw=1920,dsource=1080,dtop=4;
constexpr std::size_t dplane=static_cast<std::size_t>(dh)*dw,dsrc=static_cast<std::size_t>(dsource)*dw;
const fs::path dual_root=KIRARI_DUAL_SWITCH_ROOT;
const fs::path old_image="/dev/shm/kirari-rife-wide-stage-v1";
const fs::path old_motion=KIRARI_DUAL_MOTION_REFERENCE;
const fs::path fixture_root="/dev/shm/kirari-rife-wide-cpu-v1/fixtures";

void exact_bytes(const fs::path& path,std::span<const std::byte> bytes){
  INFO(path.string());const auto expected=stage_file(path,bytes.size());
  if(!std::equal(expected.begin(),expected.end(),bytes.begin(),bytes.end())){
    stage_save(dual_root/"first-mismatch.bin",bytes);FAIL("sortie dual différente du reçu oracle antérieur");
  }
}
std::vector<std::byte> endpoints(const std::vector<std::byte>& input,int base){
  std::vector<std::byte> out(3U*dsrc*2U);
  for(std::size_t c=0;c<3;++c){const auto from=(static_cast<std::size_t>(base)+c)*dplane*2U+static_cast<std::size_t>(dtop*dw)*2U;
    std::copy_n(input.data()+from,dsrc*2U,out.data()+c*dsrc*2U);}
  return out;
}
std::vector<std::byte> dual_nearest2(const std::vector<std::byte>& src){
  std::vector<std::byte> out(3U*dsrc*8U);
  const auto row=static_cast<std::size_t>(dw)*2U;const auto target_plane=dsrc*4U;
  for(std::size_t c=0;c<3;++c)for(std::size_t y=0;y<static_cast<std::size_t>(dsource);++y)for(std::size_t x=0;x<static_cast<std::size_t>(dw);++x){
    const auto old=(c*dsrc+y*static_cast<std::size_t>(dw)+x)*2U;
    const auto n=(c*target_plane+2U*y*row+2U*x)*2U;
    std::copy_n(src.data()+old,2,out.data()+n);std::copy_n(src.data()+old,2,out.data()+n+2U);
    std::copy_n(src.data()+old,2,out.data()+n+row*2U);std::copy_n(src.data()+old,2,out.data()+n+row*2U+2U);
  }
  return out;
}
struct DualSlot {
  StorageImage image;TimelineSemaphore sem;RingSlotDesc desc;
  std::vector<std::uint16_t> bytes;
};
struct DualRings {
  std::vector<std::unique_ptr<DualSlot>> slots;
  DualSlot* previous=nullptr;
  DualSlot& add(VulkanBackend& backend,int w,int h,std::uint32_t generation,std::uint32_t index){
    auto image=require_value(StorageImage::create(backend.context(),backend.memory(),static_cast<std::uint32_t>(w),static_cast<std::uint32_t>(h)));
    auto sem=require_value(TimelineSemaphore::create(backend.context(),0));
    RingSlotDesc desc{.index=index,.generation=generation,.width=w,.height=h,.image=detail::to_bits(image.image()),.semaphore=detail::to_bits(sem.handle())};
    slots.push_back(std::make_unique<DualSlot>(DualSlot{std::move(image),std::move(sem),desc,{}}));
    return *slots.back();
  }
  const std::vector<std::uint16_t>& completed(VulkanBackend& backend,DualSlot& slot){
    REQUIRE(backend.context().wait_on_host(slot.sem.at(1)));
    REQUIRE(require_value(slot.sem.value())==1);
    slot.bytes=require_value(read_rgba16(backend.context(),backend.memory(),slot.image));
    return slot.bytes;
  }
  void release_primary(VulkanBackend& backend,DualSlot& slot,const Tensor& rgb){
    // Same index, distinct generation/handles; old semaphore was released by
    // its consumer. Refusal must precede submission, preserving old bytes.
    if(previous){
      REQUIRE(previous->desc.generation+1U==slot.desc.generation);
      REQUIRE(previous->desc.image!=slot.desc.image);REQUIRE(previous->desc.semaphore!=slot.desc.semaphore);
      REQUIRE(require_value(previous->sem.value())==2);
      auto refused=backend.kernels()->write_ring(rgb,previous->desc,{.wait_value=2,.signal_value=3});
      REQUIRE_FALSE(refused);REQUIRE(refused.error().code==RefusalCode::FieldOutOfRange);
      REQUIRE(refused.error().detail.find("génération")!=std::string::npos);
      REQUIRE(require_value(previous->sem.value())==2);
      REQUIRE(static_cast<bool>(require_value(read_rgba16(backend.context(),backend.memory(),previous->image))==previous->bytes));
    }
    REQUIRE(slot.sem.signal(2));previous=&slot;
  }
};

Artifact dual_artifact(VulkanBackend& backend,const std::string& model,prepare::RifeFusedOutput output){
  const fs::path whole=fs::path(KIRARI_RIFE_MODEL_DIR)/(model+".onnx");REQUIRE(fs::is_regular_file(whole));
  const auto manifest=prepare::derive_rife_fused(whole,dual_root/"models",dh,dw,output);REQUIRE(manifest);
  const Shape input_shape{.dims={1,11,dh,dw}};Progress progress;
  auto artifact=backend.build(spec_of(*manifest),fixed(input_shape),progress);if(!artifact)FAIL(artifact.error().detail);
  REQUIRE(artifact->cache_key.starts_with("rife-fused-vk-mixed-dual-v1:"));
  return std::move(*artifact);
}
std::unique_ptr<Engine> dual_load(VulkanBackend& backend,const Artifact& a,bool motion){
  auto loaded=backend.load(a);if(!loaded)FAIL(loaded.error().detail);
  auto* p=dynamic_cast<RifeFusedEngine*>(loaded->get());REQUIRE(p);REQUIRE(p->motion()==motion);REQUIRE(p->encodes()==0);
  REQUIRE(p->output_names().size()==(motion?2U:1U));
  if(motion){REQUIRE(p->output_names()[0]=="flow");REQUIRE(p->output_names()[1]=="mask");}
  return std::move(*loaded);
}
void crossed_keys(VulkanBackend& backend,const Artifact& image,const Artifact& motion){
  const auto i=rife_fused_artifact_key_parse(image.cache_key),m=rife_fused_artifact_key_parse(motion.cache_key);
  REQUIRE(i);REQUIRE(m);REQUIRE_FALSE(i->motion);REQUIRE(m->motion);REQUIRE(i->artifacts.size()==6);REQUIRE(m->artifacts.size()==6);
  for(std::size_t j=0;j<6;++j)REQUIRE((i->artifacts[j]==m->artifacts[j])==(j!=3));
  for(bool motion_mode:{false,true}){
    auto key=motion_mode?*m:*i;key.artifacts[3]=motion_mode?i->artifacts[3]:m->artifacts[3];
    auto crossed=motion_mode?motion:image;crossed.cache_key=rife_fused_artifact_key(key);
    auto load=backend.load(crossed);REQUIRE_FALSE(load);REQUIRE(load.error().code==RefusalCode::GraphInvalid);
    REQUIRE(load.error().detail.find("cle de piece mixte differente")!=std::string::npos);
  }
  std::cout<<"DUAL_CROSSED_KEYS_REFUSED image-motion / motion-image\n";
}

void image_epoch(VulkanBackend& backend,RifeFusedEngine& fused,DualRings& rings,const std::string& model_case,const std::string& scene,std::uint32_t gen){
  REQUIRE_FALSE(fused.motion());const auto encodes=fused.encodes();const auto reference=old_image/model_case/scene;
  const auto expected=stage_file(fixture_root/(scene+".f16"),11U*dplane*2U);
  auto a=rgb_tensor(backend,dw,dsource,TensorType::F16),b=rgb_tensor(backend,dw,dsource,TensorType::F16);
  const Shape shape{.dims={1,11,dh,dw}};auto input=require_value(backend.alloc_tensor(TensorType::F16,shape));auto output=rgb_tensor(backend,dw,dh,TensorType::F16);
  auto middle=rgb_tensor(backend,dw,dsource,TensorType::F16);
  stage_upload(backend,a->tensor(),endpoints(expected,0));stage_upload(backend,b->tensor(),endpoints(expected,3));
  REQUIRE(backend.kernels()->rife_input(a->tensor(),b->tensor(),.5F,input->tensor()));
  const auto actual_input=stage_readback(backend,input->tensor());REQUIRE(static_cast<bool>(actual_input==expected));exact_bytes(reference/"input.f16",actual_input);
  stage_upload(backend,output->tensor(),std::vector<std::byte>(3U*dplane*2U,std::byte{0xC3}));
  auto& slot=rings.add(backend,dw,dsource,gen,0);
  const std::array ins{input->tensor()};std::array outs{output->tensor()};
  REQUIRE(backend.enqueue(fused,ins,outs));REQUIRE(backend.kernels()->rife_crop(output->tensor(),middle->tensor()));
  REQUIRE(backend.kernels()->write_ring(middle->tensor(),slot.desc,{.wait_value=0,.signal_value=1}));
  const auto& ring=rings.completed(backend,slot);const auto actual=stage_readback(backend,output->tensor());const auto crop=stage_readback(backend,middle->tensor());
  exact_bytes(reference/"output.f16",actual);exact_bytes(reference/"crop.f16",crop);exact_bytes(reference/"ring.rgba16",std::as_bytes(std::span(ring)));
  REQUIRE(static_cast<bool>(stage_readback(backend,input->tensor())==actual_input));REQUIRE(fused.encodes()==encodes+2);
  const auto expect_crop=kernels::ref::rife_crop(rgb_from(actual,dw,dh,TensorType::F16),kernels::rife_window(dw,dsource,dw,dh));REQUIRE(expect_crop);
  REQUIRE(static_cast<bool>(crop==rgb_bytes(*expect_crop,TensorType::F16)));const auto expect_ring=kernels::ref::to_rgba16(*expect_crop);REQUIRE(expect_ring);REQUIRE(static_cast<bool>(ring==*expect_ring));
  rings.release_primary(backend,slot,middle->tensor());
  std::cout<<"DUAL_EPOCH_PASS "<<gen<<" "<<model_case<<" image "<<scene<<" encodes="<<fused.encodes()<<"\n";
}

void motion_epoch(VulkanBackend& backend,RifeFusedEngine& fused,DualRings& rings,const std::string& scene,std::uint32_t gen){
  REQUIRE(fused.motion());const auto encodes=fused.encodes();const auto reference=old_motion/"425-1080"/scene;
  const auto expected=stage_file(fixture_root/(scene+".f16"),11U*dplane*2U);
  auto a=rgb_tensor(backend,dw,dsource,TensorType::F16),b=rgb_tensor(backend,dw,dsource,TensorType::F16);
  auto a2=rgb_tensor(backend,2*dw,2*dsource,TensorType::F16),b2=rgb_tensor(backend,2*dw,2*dsource,TensorType::F16);
  const Shape shape{.dims={1,11,dh,dw}};auto input=require_value(backend.alloc_tensor(TensorType::F16,shape));
  auto flow=rgb_tensor(backend,dw,dh,TensorType::F16,4),mask=rgb_tensor(backend,dw,dh,TensorType::F16,1);
  auto rgb1=rgb_tensor(backend,dw,dsource,TensorType::F16),rgb2=rgb_tensor(backend,2*dw,2*dsource,TensorType::F16);
  const auto aa=endpoints(expected,0),bb=endpoints(expected,3);stage_upload(backend,a->tensor(),aa);stage_upload(backend,b->tensor(),bb);
  stage_upload(backend,a2->tensor(),dual_nearest2(aa));stage_upload(backend,b2->tensor(),dual_nearest2(bb));
  REQUIRE(backend.kernels()->rife_input(a->tensor(),b->tensor(),.5F,input->tensor()));const auto actual_input=stage_readback(backend,input->tensor());
  REQUIRE(static_cast<bool>(actual_input==expected));exact_bytes(reference/"input.f16",actual_input);
  const Motion motion{.flow=flow->tensor(),.mask=mask->tensor(),.area={.x=0,.y=dtop,.width=dw,.height=dsource},.warp=kernels::RifeWarp::Bilinear,.pan_lock=false,.at_instant=true};
  auto& slot=rings.add(backend,dw,dsource,gen,0);
  const std::array ins{input->tensor()};std::array outs{flow->tensor(),mask->tensor()};
  REQUIRE(backend.enqueue(fused,ins,outs));REQUIRE(backend.kernels()->warp_blend(a->tensor(),b->tensor(),motion,.5F,rgb1->tensor()));
  REQUIRE(backend.kernels()->warp_blend(a2->tensor(),b2->tensor(),motion,.5F,rgb2->tensor()));
  REQUIRE(backend.kernels()->write_ring(rgb1->tensor(),slot.desc,{.wait_value=0,.signal_value=1}));const auto& ring=rings.completed(backend,slot);
  const auto w1=stage_readback(backend,rgb1->tensor()),w2=stage_readback(backend,rgb2->tensor());const auto tail=fused.diagnostic_motion_tail();
  exact_bytes(reference/"tail-x.f16",stage_readback(backend,tail[0]));exact_bytes(reference/"tail-y.f16",stage_readback(backend,tail[1]));
  exact_bytes(reference/"flow.f16",stage_readback(backend,flow->tensor()));exact_bytes(reference/"mask.f16",stage_readback(backend,mask->tensor()));
  exact_bytes(reference/"warp1.f16",w1);exact_bytes(reference/"warp2.f16",w2);exact_bytes(reference/"ring1.rgba16",std::as_bytes(std::span(ring)));
  REQUIRE(static_cast<bool>(stage_readback(backend,input->tensor())==actual_input));REQUIRE(fused.encodes()==encodes+2);
  const auto r1=kernels::ref::to_rgba16(rgb_from(w1,dw,dsource,TensorType::F16));REQUIRE(r1);REQUIRE(static_cast<bool>(ring==*r1));
  rings.release_primary(backend,slot,rgb1->tensor());
  // Physical direct-ring consumer at both scales, same real flow/mask; 2x
  // endpoints use the already-qualified nearest geometry, not an SPAN claim.
  for(int scale:{1,2}){
    const int w=dw*scale,h=dsource*scale;auto& direct=rings.add(backend,w,h,gen,static_cast<std::uint32_t>(scale));
    REQUIRE(backend.kernels()->warp_blend_ring(scale==1?a->tensor():a2->tensor(),scale==1?b->tensor():b2->tensor(),motion,.5F,{.slot=&direct.desc,.sync={.wait_value=0,.signal_value=1}}));
    const auto& bytes=rings.completed(backend,direct);const auto want=kernels::ref::to_rgba16(rgb_from(scale==1?w1:w2,w,h,TensorType::F16));REQUIRE(want);REQUIRE(static_cast<bool>(bytes==*want));REQUIRE(direct.sem.signal(2));
  }
  std::cout<<"DUAL_EPOCH_PASS "<<gen<<" 425-1080 motion "<<scene<<" encodes="<<fused.encodes()<<" direct1+2 exact\n";
}
} // namespace

TEST_CASE("Dual RIFE strict source and mode generations", "[.rife_dual_switch_quality]"){
  auto backend=make_backend(dual_root/"cache",{.strict_precision=true,.rife_fused_for_tests=true});REQUIRE(backend->capabilities().rife_fused);REQUIRE(backend->capabilities().ring_targets);
  const auto ia=dual_artifact(*backend,"rife_v4.25",prepare::RifeFusedOutput::Image);
  const auto ma=dual_artifact(*backend,"rife_v4.25",prepare::RifeFusedOutput::Motion);
  const auto lite=dual_artifact(*backend,"rife_v4.22_lite",prepare::RifeFusedOutput::Image);
  crossed_keys(*backend,ia,ma);DualRings rings;
  {
    auto e=dual_load(*backend,ia,false);auto& f=dynamic_cast<RifeFusedEngine&>(*e);
    image_epoch(*backend,f,rings,"425-1080","stress1080",1);image_epoch(*backend,f,rings,"425-1080","nia1080",2);
    f.next_times_only();(void)f.next_warm(); // abandon old-engine hint at mode switch
  }
  {
    auto e=dual_load(*backend,ma,true);auto& f=dynamic_cast<RifeFusedEngine&>(*e);
    motion_epoch(*backend,f,rings,"stress1080",3);motion_epoch(*backend,f,rings,"nia1080",4);
    f.next_pair_follows();(void)f.next_warm();
  }
  {
    auto e=dual_load(*backend,ia,false);auto& f=dynamic_cast<RifeFusedEngine&>(*e);image_epoch(*backend,f,rings,"425-1080","stress1080",5);
  }
  {
    auto e=dual_load(*backend,lite,false);auto& f=dynamic_cast<RifeFusedEngine&>(*e);
    image_epoch(*backend,f,rings,"422lite-1080","stress1080",6);image_epoch(*backend,f,rings,"422lite-1080","nia1080",7);
  }
  {
    auto e=dual_load(*backend,ia,false);auto& f=dynamic_cast<RifeFusedEngine&>(*e);image_epoch(*backend,f,rings,"425-1080","nia1080",8);
  }
}
} // namespace kirari::gpu::vk::test
