#include <chrono>
#include <fstream>
#include "gpu/vulkan/backend/net_build.h"
#include "gpu/vulkan/backend/net_gate.h"
#define KIRARI_SPAN_RETUNE_LOCAL "/home/ta2b/Documents/Ultimate-Anime-VideoPlayer/build/chantier-nvidia/upgrade-11.5-20261130/rife-motion-b2-span-v1/profile/profil/.cache/kirari/engines/vulkan/2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16-b29b2451673ccf33.ajpvk"
#define KIRARI_SPAN_RETUNE_CANDIDATE "/home/ta2b/Documents/Ultimate-Anime-VideoPlayer/build/chantier-nvidia/upgrade-11.5-20261130/span-full-acc32-retune4x8-local-v1/candidate-full-acc32-tile4x8-local.ajpvk"
#define KIRARI_SPAN_BASE_QUALITY "/home/ta2b/Documents/Ultimate-Anime-VideoPlayer/build/chantier-nvidia/upgrade-11.5-20261130/rife-motion-b2-span-v1/captures/span-fixed.f16"
#include <iostream>
#define KIRARI_PRIVATE_B2_STAGE "/home/ta2b/Documents/Ultimate-Anime-VideoPlayer/build/chantier-nvidia/upgrade-11.5-20261130/rife-motion-b2-stage-v1"
#define KIRARI_PRIVATE_SPAN_MOTION "/home/ta2b/Documents/Ultimate-Anime-VideoPlayer/build/chantier-nvidia/upgrade-11.5-20261130/span-full-acc32-retune4x8-local-v1"
#define KIRARI_PRIVATE_SPAN_MODEL "/home/ta2b/Documents/Ultimate-Anime-VideoPlayer/build/chantier-nvidia/upgrade-11.5-20261130/cert-exact-stage/stage/models/onnx/2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx"
#define KIRARI_PRIVATE_SPAN_FIXTURE "/home/ta2b/Documents/Ultimate-Anime-VideoPlayer/build/chantier-nvidia/lot0-span-release-abba/input.f16"
// Actual private strict motion engine (+ stock Vulkan warp_blend). 2x nearest endpoints test geometry only.
#include "gpu/vulkan/compute/image.h"
#include "gpu/vulkan/compute/sync.h"
#include "kernels/ref/color.h"

namespace kirari::gpu::vk::test {
namespace {
constexpr int mh=1088,mw=1920,msh=1080,mtop=4;
constexpr std::size_t mplane=static_cast<std::size_t>(mh)*mw;
constexpr std::size_t msource=static_cast<std::size_t>(msh)*mw;

std::vector<std::byte> motion_rgb(const std::vector<std::byte>& src,int base){
  std::vector<std::byte> out(3U*msource*2U);
  for(std::size_t c=0;c<3;++c){const auto from=(static_cast<std::size_t>(base)+c)*mplane*2U+static_cast<std::size_t>(mtop*mw)*2U;
    std::copy_n(src.data()+from,msource*2U,out.data()+c*msource*2U);}
  return out;
}

// Réel SPAN entier stock local, puis warp 2× avec champs B2 Nia déjà gelés et qualifiés.
void span_motion_case(){
  const fs::path root=KIRARI_PRIVATE_SPAN_MOTION;
  const fs::path nia=fs::path(KIRARI_PRIVATE_B2_STAGE)/"425-1080/nia1080";
  const auto padded=stage_file(nia/"input.f16",11U*mplane*2U);
  const auto a_bytes=motion_rgb(padded,0),b_bytes=motion_rgb(padded,3);
  const auto fixed_bytes=stage_file(KIRARI_PRIVATE_SPAN_FIXTURE,3U*msource*2U);
  auto backend=require_value(VulkanBackend::create(BackendInit{.cache_dir=root/"quality-cache",
    .log=[](BackendLogLevel,std::string_view message){std::cout<<message<<'\n';}},BackendOptions{.autotune=false,.strict_precision=true}));
  REQUIRE(backend->capabilities().ring_targets);
  const fs::path plan=KIRARI_SPAN_RETUNE_CANDIDATE;
  auto data=require_value(net::deserialize(require_value(net::read_file(plan))));
  REQUIRE(net::verify_artifact(data,backend->profile()));
  auto pipes=require_value(PipelineCache::create(backend->context()));
  auto gate=require_value(net::gate_network(backend->context(),backend->memory(),*pipes,data.graph,data.choices,backend->profile().target,{},true));
  std::cout<<"strict gate floor="<<gate.floor_db<<" candidate="<<gate.db<<" fallback="<<gate.fallback<<" against_float="<<gate.against_float<<'\n';
  REQUIRE(gate.against_float);REQUIRE(gate.fallback.empty());REQUIRE(gate.choices==data.choices);
  Artifact artifact{.cache_key="private-full-coopmat-tile-retune-v1",.path=plan};
  auto loaded=backend->load(artifact);if(!loaded)FAIL(loaded.error().detail);
  auto input=rgb_tensor(*backend,mw,msh,TensorType::F16);
  auto fixed_out=rgb_tensor(*backend,2*mw,2*msh,TensorType::F16);
  auto a=rgb_tensor(*backend,2*mw,2*msh,TensorType::F16),b=rgb_tensor(*backend,2*mw,2*msh,TensorType::F16);
  const auto span=[&](const std::vector<std::byte>& bytes,const Tensor& out,const std::string& file){
    stage_upload(*backend,input->tensor(),bytes);REQUIRE(static_cast<bool>(stage_readback(*backend,input->tensor())==bytes));
    const std::array ins{input->tensor()};std::array outs{out};REQUIRE(backend->enqueue(**loaded,ins,outs));
    const auto result=stage_readback(*backend,out);REQUIRE(static_cast<bool>(read_tensor(*backend,out,result.size())==result));
    stage_save(root/"captures"/file,result);REQUIRE(static_cast<bool>(stage_readback(*backend,input->tensor())==bytes));
  };
  span(fixed_bytes,fixed_out->tensor(),"span-fixed.f16");span(a_bytes,a->tensor(),"span-A.f16");span(b_bytes,b->tensor(),"span-C.f16");
  auto flow=require_value(backend->alloc_tensor(TensorType::F16,{.dims={1,4,mh,mw}}));
  auto mask=require_value(backend->alloc_tensor(TensorType::F16,{.dims={1,1,mh,mw}}));
  const auto flow_bytes=stage_file(nia/"flow.f16",4U*mplane*2U),mask_bytes=stage_file(nia/"mask.f16",mplane*2U);
  stage_upload(*backend,flow->tensor(),flow_bytes);stage_upload(*backend,mask->tensor(),mask_bytes);
  REQUIRE(static_cast<bool>(stage_readback(*backend,flow->tensor())==flow_bytes));
  REQUIRE(static_cast<bool>(stage_readback(*backend,mask->tensor())==mask_bytes));
  const Motion motion{.flow=flow->tensor(),.mask=mask->tensor(),.area={.x=0,.y=mtop,.width=mw,.height=msh},
                      .warp=kernels::RifeWarp::Bilinear,.pan_lock=false,.at_instant=true};
  auto output=rgb_tensor(*backend,2*mw,2*msh,TensorType::F16);
  auto image=require_value(StorageImage::create(backend->context(),backend->memory(),2U*mw,2U*msh));
  auto sem=require_value(TimelineSemaphore::create(backend->context(),0));
  const RingSlotDesc slot{.index=0,.generation=1,.width=2*mw,.height=2*msh,.image=detail::to_bits(image.image()),.semaphore=detail::to_bits(sem.handle())};
  REQUIRE(backend->kernels()->warp_blend(a->tensor(),b->tensor(),motion,.5F,output->tensor()));
  REQUIRE(backend->kernels()->warp_blend_ring(a->tensor(),b->tensor(),motion,.5F,{.slot=&slot,.sync={.wait_value=0,.signal_value=1}}));
  REQUIRE(backend->context().wait_on_host(sem.at(1)));
  const auto rgb=stage_readback(*backend,output->tensor());const auto ring=require_value(read_rgba16(backend->context(),backend->memory(),image));
  const auto teacher=kernels::ref::to_rgba16(rgb_from(rgb,2*mw,2*msh,TensorType::F16));REQUIRE(teacher);REQUIRE(static_cast<bool>(ring==*teacher));
  stage_save(root/"captures/warp-span.f16",rgb);stage_save(root/"captures/ring-span.rgba16",std::as_bytes(std::span(ring)));
}
void span_retune_service(const std::string& cell,bool candidate){
  const fs::path root=KIRARI_PRIVATE_SPAN_MOTION;
  const fs::path plan=candidate?KIRARI_SPAN_RETUNE_CANDIDATE:KIRARI_SPAN_RETUNE_LOCAL;
  const fs::path folder=root/"service"/cell;REQUIRE(fs::is_directory(folder));
  auto backend=make_backend(folder/"cache",{.autotune=false,.strict_precision=true});
  auto artifact_data=require_value(net::deserialize(require_value(net::read_file(plan))));
  REQUIRE(net::verify_artifact(artifact_data,backend->profile()));
  Artifact artifact{.cache_key="private-full-coopmat-tile-retune-v1",.path=plan};
  auto loaded=backend->load(artifact);if(!loaded)FAIL(loaded.error().detail);
  auto a=rgb_tensor(*backend,mw,msh,TensorType::F16),b=rgb_tensor(*backend,2*mw,2*msh,TensorType::F16);
  const auto src=stage_file(KIRARI_PRIVATE_SPAN_FIXTURE,3U*msource*2U);
  const auto expected=stage_file(candidate?root/"captures/span-fixed.f16":fs::path(KIRARI_SPAN_BASE_QUALITY),12U*msource*2U);
  stage_upload(*backend,a->tensor(),src);
  const std::array ins{a->tensor()};std::array outs{b->tensor()};
  const auto dispatch=[&]{REQUIRE(backend->enqueue(**loaded,ins,outs));REQUIRE(backend->queue().flush());REQUIRE(backend->context().wait_on_host(backend->queue().last()));};
  dispatch();REQUIRE(static_cast<bool>(stage_readback(*backend,b->tensor())==expected));
  for(int i=0;i<3;++i)dispatch();
  const auto csv=folder/"times.csv";REQUIRE_FALSE(fs::exists(csv));std::ofstream f(csv);f<<"sample,service_ms\n";
  for(int i=0;i<10;++i){const auto start=std::chrono::steady_clock::now();dispatch();f<<i<<','<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()<<'\n';}
  REQUIRE(static_cast<bool>(f));REQUIRE(static_cast<bool>(stage_readback(*backend,b->tensor())==expected));REQUIRE(static_cast<bool>(stage_readback(*backend,a->tensor())==src));
}
} // namespace
TEST_CASE("SPAN full tile retune quality", "[.span_retune_quality]"){span_motion_case();}
TEST_CASE("SPAN full tile retune service A1", "[.span_retune_service_a1]"){span_retune_service("a1",false);}
TEST_CASE("SPAN full tile retune service B1", "[.span_retune_service_b1]"){span_retune_service("b1",true);}
TEST_CASE("SPAN full tile retune service B2", "[.span_retune_service_b2]"){span_retune_service("b2",true);}
TEST_CASE("SPAN full tile retune service A2", "[.span_retune_service_a2]"){span_retune_service("a2",false);}
} // namespace kirari::gpu::vk::test
