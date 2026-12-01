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

std::vector<std::byte> nearest2(const std::vector<std::byte>& src){
  std::vector<std::byte> out(3U*msource*8U);
  const auto row=static_cast<std::size_t>(mw)*2U;const auto target_plane=msource*4U;
  for(std::size_t c=0;c<3;++c)for(std::size_t y=0;y<static_cast<std::size_t>(msh);++y)for(std::size_t x=0;x<static_cast<std::size_t>(mw);++x){
    const auto old=(c*msource+y*static_cast<std::size_t>(mw)+x)*2U;
    const auto n=(c*target_plane+2U*y*row+2U*x)*2U;
    std::copy_n(src.data()+old,2,out.data()+n);std::copy_n(src.data()+old,2,out.data()+n+2U);
    std::copy_n(src.data()+old,2,out.data()+n+row*2U);std::copy_n(src.data()+old,2,out.data()+n+row*2U+2U);
  }
  return out;
}

void motion_case(const std::string& contract,const std::string& model,const std::string& scene){
  const fs::path root="/home/ta2b/Documents/Ultimate-Anime-VideoPlayer/build/chantier-nvidia/upgrade-11.5-20261130/rife-motion-b2-stage-v1";
  const fs::path models=root/"models";
  const fs::path workspace = "/home/ta2b/Documents/Ultimate-Anime-VideoPlayer/reports/portabilite-kirari-20261130/graph-recipe-probe/rife-mlir/probe";
  const auto dest = workspace / "quality" / scene;
  REQUIRE(fs::is_empty(dest));
  const auto expected = stage_file(root / contract / scene / "input.f16", 11U * mplane * 2U);
  auto backend = make_backend(workspace / "cache", {.strict_precision=true, .rife_fused_for_tests=true});
  REQUIRE(backend->capabilities().rife_fused);
  const fs::path whole=fs::path(KIRARI_RIFE_MODEL_DIR)/(model+".onnx");REQUIRE(fs::is_regular_file(whole));
  const auto manifest=prepare::derive_rife_fused(whole,models,mh,mw,prepare::RifeFusedOutput::Motion);REQUIRE(manifest);
  const Shape input_shape{.dims={1,11,mh,mw}};Progress progress;
  auto artifact=backend->build(spec_of(*manifest),fixed(input_shape),progress);if(!artifact)FAIL(artifact.error().detail);
  REQUIRE(artifact->cache_key.starts_with("rife-fused-vk-mixed-motion-b2-v1:"));
  auto loaded=backend->load(*artifact);if(!loaded)FAIL(loaded.error().detail);
  auto* fused=dynamic_cast<RifeFusedEngine*>(loaded->get());REQUIRE(fused);REQUIRE(fused->motion());
  REQUIRE(fused->output_names().size()==2);CHECK(fused->output_names()[0]=="flow");CHECK(fused->output_names()[1]=="mask");
  auto a=rgb_tensor(*backend,mw,msh,TensorType::F16),b=rgb_tensor(*backend,mw,msh,TensorType::F16);
  auto a2=rgb_tensor(*backend,2*mw,2*msh,TensorType::F16),b2=rgb_tensor(*backend,2*mw,2*msh,TensorType::F16);
  auto input=require_value(backend->alloc_tensor(TensorType::F16,input_shape));
  auto flow=require_value(backend->alloc_tensor(TensorType::F16,{.dims={1,4,mh,mw}}));
  auto mask=require_value(backend->alloc_tensor(TensorType::F16,{.dims={1,1,mh,mw}}));
  auto rgb1=rgb_tensor(*backend,mw,msh,TensorType::F16),rgb2=rgb_tensor(*backend,2*mw,2*msh,TensorType::F16);
  const auto aa=motion_rgb(expected,0),bb=motion_rgb(expected,3);stage_upload(*backend,a->tensor(),aa);stage_upload(*backend,b->tensor(),bb);
  {
    const auto big=nearest2(aa);stage_upload(*backend,a2->tensor(),big);REQUIRE(static_cast<bool>(stage_readback(*backend,a2->tensor())==big));
  }
  {
    const auto big=nearest2(bb);stage_upload(*backend,b2->tensor(),big);REQUIRE(static_cast<bool>(stage_readback(*backend,b2->tensor())==big));
  }
  REQUIRE(backend->kernels()->rife_input(a->tensor(),b->tensor(),.5F,input->tensor()));
  const auto actual_input=stage_readback(*backend,input->tensor());REQUIRE(static_cast<bool>(actual_input==expected));
  REQUIRE(static_cast<bool>(read_tensor(*backend,input->tensor(),expected.size())==actual_input));
  stage_save(dest/"input.f16",actual_input);
  const std::array inputs{input->tensor()};std::array outputs{flow->tensor(),mask->tensor()};
  const Motion motion{.flow=flow->tensor(),.mask=mask->tensor(),.area={.x=0,.y=mtop,.width=mw,.height=msh},
                      .warp=kernels::RifeWarp::Bilinear,.pan_lock=false,.at_instant=true};
  auto image=require_value(StorageImage::create(backend->context(),backend->memory(),mw,msh));
  auto sem=require_value(TimelineSemaphore::create(backend->context(),0));
  const RingSlotDesc slot{.index=0,.generation=1,.width=mw,.height=msh,.image=detail::to_bits(image.image()),.semaphore=detail::to_bits(sem.handle())};
  REQUIRE(backend->enqueue(*fused,inputs,outputs));
  const auto* mlir = fused->diagnostic_replay();
  REQUIRE(mlir != nullptr);
  CHECK(mlir->dispatches() == 126);
  CHECK(mlir->barriers() > 0);
  CHECK_FALSE(mlir->unknown_access());
  REQUIRE(backend->kernels()->warp_blend(a->tensor(),b->tensor(),motion,.5F,rgb1->tensor()));
  REQUIRE(backend->kernels()->warp_blend(a2->tensor(),b2->tensor(),motion,.5F,rgb2->tensor()));
  REQUIRE(backend->kernels()->write_ring(rgb1->tensor(),slot,{.wait_value=0,.signal_value=1}));
  REQUIRE(backend->context().wait_on_host(sem.at(1)));
  // One actual engine call, same flow/mask drive both consumers, no host wait between them.
  const auto ring=require_value(read_rgba16(backend->context(),backend->memory(),image));
  const auto w1=stage_readback(*backend,rgb1->tensor());const auto w2=stage_readback(*backend,rgb2->tensor());
  const auto ref_ring=kernels::ref::to_rgba16(rgb_from(w1,mw,msh,TensorType::F16));REQUIRE(ref_ring);REQUIRE(static_cast<bool>(ring==*ref_ring));
  REQUIRE(static_cast<bool>(stage_readback(*backend,input->tensor())==actual_input));CHECK(fused->encodes()==2);
  const auto tail=fused->diagnostic_motion_tail();
  stage_save(dest/"tail-x.f16",stage_readback(*backend,tail[0]));stage_save(dest/"tail-y.f16",stage_readback(*backend,tail[1]));
  stage_save(dest/"flow.f16",stage_readback(*backend,flow->tensor()));stage_save(dest/"mask.f16",stage_readback(*backend,mask->tensor()));
  stage_save(dest/"warp1.f16",w1);stage_save(dest/"warp2.f16",w2);stage_save(dest/"ring1.rgba16",std::as_bytes(std::span(ring)));
}
}  // namespace
TEST_CASE("RIFE4.25 motion strict stress1080", "[.rife_mlir_quality_stress]"){motion_case("425-1080","rife_v4.25","stress1080");}
TEST_CASE("RIFE4.25 motion strict Nia1080", "[.rife_mlir_quality_nia]"){motion_case("425-1080","rife_v4.25","nia1080");}
}  // namespace kirari::gpu::vk::test
