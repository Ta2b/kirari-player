#define KIRARI_PRIVATE_B2_STAGE "/home/ta2b/Documents/Ultimate-Anime-VideoPlayer/build/chantier-nvidia/upgrade-11.5-20261130/rife-motion-b2-stage-v1"
#define KIRARI_PRIVATE_B2_RING "/home/ta2b/Documents/Ultimate-Anime-VideoPlayer/build/chantier-nvidia/upgrade-11.5-20261130/rife-motion-b2-ring-v1"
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

// Réutilise les octets déjà qualifiés de B2 motion. Aucun réseau réexécuté.
void direct_ring_case(const std::string& scene){
  const fs::path root=KIRARI_PRIVATE_B2_STAGE;
  const fs::path dir=root/"425-1080"/scene;
  const fs::path ring_root=KIRARI_PRIVATE_B2_RING;
  const fs::path output=ring_root/scene;
  REQUIRE(fs::is_directory(output));
  const auto input=stage_file(dir/"input.f16",11U*mplane*2U);
  auto backend=make_backend(ring_root/"cache",{.strict_precision=true});
  REQUIRE(backend->capabilities().ring_targets);
  auto flow=require_value(backend->alloc_tensor(TensorType::F16,{.dims={1,4,mh,mw}}));
  auto mask=require_value(backend->alloc_tensor(TensorType::F16,{.dims={1,1,mh,mw}}));
  const auto flow_bytes=stage_file(dir/"flow.f16",4U*mplane*2U),mask_bytes=stage_file(dir/"mask.f16",mplane*2U);
  stage_upload(*backend,flow->tensor(),flow_bytes);stage_upload(*backend,mask->tensor(),mask_bytes);
  REQUIRE(static_cast<bool>(stage_readback(*backend,flow->tensor())==flow_bytes));
  REQUIRE(static_cast<bool>(stage_readback(*backend,mask->tensor())==mask_bytes));
  const auto aa=motion_rgb(input,0),bb=motion_rgb(input,3);
  const Motion motion{.flow=flow->tensor(),.mask=mask->tensor(),.area={.x=0,.y=mtop,.width=mw,.height=msh},
                      .warp=kernels::RifeWarp::Bilinear,.pan_lock=false,.at_instant=true};
  // Les deux images et sémaphores restent vivants : aucun recyclage de handle entre échelles.
  std::vector<StorageImage> images;images.reserve(2);
  std::vector<TimelineSemaphore> semaphores;semaphores.reserve(2);
  for(int scale : {1,2}){
    const int w=mw*scale,h=msh*scale;
    auto a=rgb_tensor(*backend,w,h,TensorType::F16),b=rgb_tensor(*backend,w,h,TensorType::F16);
    stage_upload(*backend,a->tensor(),scale==1?aa:nearest2(aa));stage_upload(*backend,b->tensor(),scale==1?bb:nearest2(bb));
    images.push_back(require_value(StorageImage::create(backend->context(),backend->memory(),static_cast<std::uint32_t>(w),static_cast<std::uint32_t>(h))));
    semaphores.push_back(require_value(TimelineSemaphore::create(backend->context(),0)));
    auto& image=images.back();auto& sem=semaphores.back();
    const RingSlotDesc slot{.index=static_cast<std::uint32_t>(scale-1),.generation=1,.width=w,.height=h,.image=detail::to_bits(image.image()),.semaphore=detail::to_bits(sem.handle())};
    REQUIRE(backend->kernels()->warp_blend_ring(a->tensor(),b->tensor(),motion,.5F,{.slot=&slot,.sync={.wait_value=0,.signal_value=1}}));
    REQUIRE(backend->context().wait_on_host(sem.at(1)));
    const auto ring=require_value(read_rgba16(backend->context(),backend->memory(),image));
    const auto frozen=stage_file(dir/("warp"+std::to_string(scale)+".f16"),3U*static_cast<std::size_t>(w)*static_cast<std::size_t>(h)*2U);
    const auto expected=kernels::ref::to_rgba16(rgb_from(frozen,w,h,TensorType::F16));REQUIRE(expected);
    stage_save(output/("direct"+std::to_string(scale)+".rgba16"),std::as_bytes(std::span(ring)));
    REQUIRE(static_cast<bool>(ring==*expected));
  }
}
} // namespace
TEST_CASE("RIFE motion B2 actual direct ring stress", "[.rife_motion_b2_ring_stress]"){direct_ring_case("stress1080");}
TEST_CASE("RIFE motion B2 actual direct ring Nia", "[.rife_motion_b2_ring_nia]"){direct_ring_case("nia1080");}
} // namespace kirari::gpu::vk::test
