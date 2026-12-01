// True private wide engine, one fixed scene/shape per hidden Catch case. No product edits.
#include "gpu/vulkan/compute/image.h"
#include "gpu/vulkan/compute/sync.h"
#include "kernels/ref/color.h"
#include "kernels/ref/rife.h"

namespace kirari::gpu::vk::test {
namespace {
void wide_case(const std::string& contract,const std::string& model,const std::string& scene,int h,int w,int source_h){
  const fs::path root="/dev/shm/kirari-rife-wide-stage-v1";
  const fs::path fixtures="/dev/shm/kirari-rife-wide-cpu-v1/fixtures";
  const fs::path models="/dev/shm/kirari-rife-wide-cpu-v1/models";
  const fs::path dest=root/contract/scene;
  REQUIRE(fs::is_directory(dest));
  REQUIRE((h==384 || h==1088));REQUIRE((w==640 || w==1920));
  const auto top=((h-source_h)/2)&~1;
  const auto plane=static_cast<std::size_t>(h)*static_cast<std::size_t>(w);
  const auto cropped_plane=static_cast<std::size_t>(source_h)*static_cast<std::size_t>(w);
  const auto expected=stage_file(fixtures/(scene+".f16"),11U*plane*2U);
  auto backend=make_backend(root/contract/"cache",{.strict_precision=true,.rife_fused_for_tests=true});
  REQUIRE(backend->capabilities().rife_fused);
  const fs::path whole=fs::path(KIRARI_RIFE_MODEL_DIR)/(model+".onnx");REQUIRE(fs::is_regular_file(whole));
  const Shape shape{.dims={1,11,h,w}};Progress progress;
  const auto manifest=prepare::derive_rife_fused(whole,models,h,w,prepare::RifeFusedOutput::Image);REQUIRE(manifest);
  auto artifact=backend->build(spec_of(*manifest),fixed(shape),progress);
  if(!artifact)FAIL(artifact.error().detail);
  REQUIRE(artifact->cache_key.starts_with("rife-fused-vk-mixed-wide-v1:"));
  auto loaded=backend->load(*artifact);if(!loaded)FAIL(loaded.error().detail);
  auto* fused=dynamic_cast<RifeFusedEngine*>(loaded->get());REQUIRE(fused);
  auto a=rgb_tensor(*backend,w,source_h,TensorType::F16),b=rgb_tensor(*backend,w,source_h,TensorType::F16);
  auto input=require_value(backend->alloc_tensor(TensorType::F16,shape));auto output=rgb_tensor(*backend,w,h,TensorType::F16);
  // Recover the exact original A/C (or synthetic endpoints) from the archived half tensor; border and
  // normalized grid must be reproduced by the real kernel before running the engine.
  const auto rgb=[&](int base){
    std::vector<std::byte> bytes(3U*cropped_plane*2U);
    for(std::size_t c=0;c<3;++c){
      const auto from=(static_cast<std::size_t>(base)+c)*plane*2U+static_cast<std::size_t>(top)*static_cast<std::size_t>(w)*2U;
      std::copy_n(expected.data()+from,cropped_plane*2U,bytes.data()+c*cropped_plane*2U);
    }
    return bytes;
  };
  stage_upload(*backend,a->tensor(),rgb(0));stage_upload(*backend,b->tensor(),rgb(3));
  REQUIRE(backend->kernels()->rife_input(a->tensor(),b->tensor(),.5F,input->tensor()));
  const auto actual_input=stage_readback(*backend,input->tensor());
  REQUIRE(static_cast<bool>(actual_input==expected));
  REQUIRE(static_cast<bool>(read_tensor(*backend,input->tensor(),expected.size())==actual_input));
  stage_save(dest/"input.f16",actual_input);
  std::vector<std::byte> sentinel(3U*plane*2U,std::byte{0xC3});stage_upload(*backend,output->tensor(),sentinel);
  auto middle=rgb_tensor(*backend,w,source_h,TensorType::F16);
  auto image=require_value(StorageImage::create(backend->context(),backend->memory(),static_cast<std::uint32_t>(w),static_cast<std::uint32_t>(source_h)));
  auto sem=require_value(TimelineSemaphore::create(backend->context(),0));
  const RingSlotDesc slot{.index=0,.generation=1,.width=w,.height=source_h,
                          .image=detail::to_bits(image.image()),.semaphore=detail::to_bits(sem.handle())};
  const std::array ins{input->tensor()};std::array outs{output->tensor()};
  REQUIRE(backend->enqueue(*fused,ins,outs));
  REQUIRE(backend->kernels()->rife_crop(output->tensor(),middle->tensor()));
  REQUIRE(backend->kernels()->write_ring(middle->tensor(),slot,{.wait_value=0,.signal_value=1}));
  REQUIRE(backend->context().wait_on_host(sem.at(1)));
  // First host wait/readback occurs only after the whole consumer chain has signalled its ring slot.
  const auto ring=require_value(read_rgba16(backend->context(),backend->memory(),image));
  const auto actual=stage_readback(*backend,output->tensor());
  REQUIRE(static_cast<bool>(read_tensor(*backend,output->tensor(),actual.size())==actual));
  REQUIRE(static_cast<bool>(actual!=sentinel));
  REQUIRE(static_cast<bool>(stage_readback(*backend,input->tensor())==actual_input));
  const auto crop=stage_readback(*backend,middle->tensor());
  const auto expected_crop=kernels::ref::rife_crop(rgb_from(actual,w,h,TensorType::F16),kernels::rife_window(w,source_h,w,h));
  REQUIRE(expected_crop);REQUIRE(static_cast<bool>(crop==rgb_bytes(*expected_crop,TensorType::F16)));
  const auto expected_ring=kernels::ref::to_rgba16(*expected_crop);REQUIRE(expected_ring);REQUIRE(static_cast<bool>(ring==*expected_ring));
  CHECK(fused->encodes()==2);
  stage_save(dest/"output.f16",actual);stage_save(dest/"crop.f16",crop);stage_save(dest/"ring.rgba16",std::as_bytes(std::span(ring)));
}
}  // namespace
TEST_CASE("RIFE4.25 wide strict stress", "[.rife_wide_425_stress]"){wide_case("425-1080","rife_v4.25","stress1080",1088,1920,1080);}
TEST_CASE("RIFE4.25 wide strict Nia", "[.rife_wide_425_nia]"){wide_case("425-1080","rife_v4.25","nia1080",1088,1920,1080);}
TEST_CASE("RIFE4.22 Lite wide strict stress", "[.rife_wide_lite_stress]"){wide_case("422lite-1080","rife_v4.22_lite","stress1080",1088,1920,1080);}
TEST_CASE("RIFE4.22 Lite wide strict Nia", "[.rife_wide_lite_nia]"){wide_case("422lite-1080","rife_v4.22_lite","nia1080",1088,1920,1080);}
TEST_CASE("RIFE4.22 Lite 360 strict stress", "[.rife_wide_lite360_stress]"){wide_case("422lite-360","rife_v4.22_lite","stress360",384,640,384);}
}  // namespace kirari::gpu::vk::test
