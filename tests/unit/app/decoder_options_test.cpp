// The decoder options by backend: CUDA reads NVDEC surfaces in place, without a safety copy or a copy into
// host memory; the other backends keep FFmpeg's copy.
#include <algorithm>

#include <catch2/catch_test_macros.hpp>

#include "app/play/live/chain_setup.h"
#include "core/gpu_device.h"
#include "media/hw_api.h"

namespace kirari::app::play {
namespace {

TEST_CASE("decoder_options: direct surfaces under CUDA only", "[app][decoder]") {
  GpuDevice render;
  render.uuid[0] = 7;
  const media::DecoderOptions trt = decoder_options("cuda", render, nullptr);
  // Software decoding takes what NVDEC refuses: the backend uploads its frames (host_upload.h).
  CHECK(trt.attempts == std::vector<media::HwApi>{media::HwApi::Cuda, media::HwApi::Software});
  CHECK(trt.render_device == render.uuid);
  CHECK_FALSE(trt.download);
  CHECK(trt.direct_surfaces == kHeldDecodedFrames);
  CHECK(trt.direct_surfaces <= media::kMaxExtraHwFrames);

  const media::DecoderOptions vulkan = decoder_options("vulkan", render, nullptr);
  CHECK(vulkan.download);
  // The 4:4:4 and 12 bits of a software source: kept where ingestion reads them.
  CHECK(vulkan.full_host_formats);
  CHECK(trt.full_host_formats);  // CUDA ingestion also reads 4:4:4 and 12 bits
  CHECK(trt.host_422);
  CHECK_FALSE(vulkan.host_422);
  CHECK(vulkan.direct_surfaces == 0);
  CHECK(vulkan.attempts.back() == media::HwApi::Software);
#if defined(__linux__)
  CHECK(std::ranges::find(vulkan.attempts, media::HwApi::Vaapi) != vulkan.attempts.end());
  GpuDevice nvidia;
  nvidia.pci_vendor = pci::kNvidia;
  const media::DecoderOptions on_nvidia = decoder_options("vulkan", nvidia, nullptr);
  CHECK(std::ranges::find(on_nvidia.attempts, media::HwApi::Vaapi) == on_nvidia.attempts.end());
  // NVDEC, copied to host memory, before software decoding (D55-07); never direct surfaces outside CUDA.
  CHECK(on_nvidia.attempts == std::vector<media::HwApi>{media::HwApi::Cuda, media::HwApi::Software});
  CHECK(on_nvidia.download);
  CHECK(on_nvidia.direct_surfaces == 0);
  CHECK(std::ranges::find(vulkan.attempts, media::HwApi::Cuda) == vulkan.attempts.end());
#endif
#if defined(_WIN32)
  CHECK(std::ranges::find(vulkan.attempts, media::HwApi::D3d11va) != vulkan.attempts.end());
#endif
#if defined(__APPLE__)
  CHECK(vulkan.attempts.front() == media::HwApi::VideoToolbox);
#else
  CHECK(std::ranges::find(vulkan.attempts, media::HwApi::VideoToolbox) == vulkan.attempts.end());
#endif
}

}  // namespace
}  // namespace kirari::app::play

TEST_CASE("Highest factor of playback: by hand, or in Auto what the display shows", "[app][chain]") {
  using namespace kirari::app::play;
  PlaySettings s;
  s.rife_factor = 4;
  s.rife_auto = true;
  CHECK(top_factor(s, 60.0, 23.976) == 2);   // 60 Hz: ×2 at most
  CHECK(top_factor(s, 144.0, 23.976) == 6);  // 144 Hz: Auto follows the screen, not rife_factor
  CHECK(top_factor(s, 0.0, 23.976) == 1);    // unknown screen: ×1 for the warp and the ring
  s.rife_auto = false;
  s.rife_factor = 3;
  CHECK(top_factor(s, 60.0, 23.976) == 3);
  s.rife_factor = 0;
  CHECK(top_factor(s, 144.0, 23.976) == 1);
}
