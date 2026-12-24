// The cross parity of RIFE (4.25, 4.22 lite) and DistilDRBA (cross_parity.h): the same ONNX split into a
// fused engine (".rifefused", ".drbafused" manifests), which both backends build and load, then run through
// the player's verdict passes (app/play/engines/verdict_probes.h): rife_input from the work images, the
// engine, then the cropped image (rife_crop) or, in the motion variant, the warp and blend of the two images
// at the instant (warp_blend). At 640 × 360, 720p, 1080p and 1440p: the kernels cut the image into blocks
// that do not divide every size alike. Hidden test, on the NVIDIA card and the player's models:
// kirari_backend_cuda_tests "[.cross_parity]", also run by `ctest -L parity`.
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <memory>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "cross_parity.h"
#include "kernels/spec/distil_drba.h"
#include "kernels/spec/rife.h"
#include "onnx/drba_split.h"
#include "onnx/rife_split.h"

namespace kirari::test::cross {
namespace {

namespace fs = std::filesystem;

// The work size of a measurement.
struct Size {
  int width = kWidth;
  int height = kHeight;
};
constexpr Size kSmall{};
constexpr Size k720{.width = 1280, .height = 720};
constexpr Size k1080{.width = 1920, .height = 1080};
constexpr Size k1440{.width = 2560, .height = 1440};

// The name of a report row: the network, then the size when it is not the small one.
std::string row(const std::string& network, Size size) {
  return size.width == kWidth && size.height == kHeight ? network
                                                        : std::format("{}.{}p", network, size.height);
}

// The scene's work images, in backend tensors.
std::vector<std::unique_ptr<gpu::TensorBuffer>> scene(gpu::Backend& backend, int count, Size size) {
  std::vector<std::unique_ptr<gpu::TensorBuffer>> frames;
  for (int i = 0; i < count; ++i) {
    frames.push_back(alloc(backend, 3, size.width, size.height));
    put(backend, frames.back()->tensor(), scene_frame(i, size.width, size.height));
  }
  return frames;
}

// The output of a pass, taken as the stage takes it: the padded image cropped, or the motion applied to
// images a and b at instant t (read as is: estimated at the output's instant).
struct Outputs {
  std::unique_ptr<gpu::TensorBuffer> image;  // padded, 1 × 3 × ph × pw; null in the motion variant
  std::unique_ptr<gpu::TensorBuffer> flow;   // 1 × 4 × ph × pw
  std::unique_ptr<gpu::TensorBuffer> mask;   // 1 × 1 × ph × pw
  std::vector<gpu::Tensor> tensors;
};

Outputs outputs_for(gpu::Backend& backend, const kernels::RifeGeometry& g, bool motion) {
  Outputs out;
  if (motion) {
    out.flow = alloc(backend, 4, g.padded_width, g.padded_height);
    out.mask = alloc(backend, 1, g.padded_width, g.padded_height);
    out.tensors = {out.flow->tensor(), out.mask->tensor()};
  } else {
    out.image = alloc(backend, 3, g.padded_width, g.padded_height);
    out.tensors = {out.image->tensor()};
  }
  return out;
}

kernels::RgbImage finish(gpu::Backend& backend, const Outputs& out, const kernels::RifeGeometry& g,
                         const gpu::Tensor& a, const gpu::Tensor& b, float t, Size size) {
  gpu::KernelOps& ops = *backend.kernels();
  const auto result = alloc(backend, 3, size.width, size.height);
  if (out.image) {
    REQUIRE(ops.rife_crop(out.image->tensor(), result->tensor()));
  } else {
    const gpu::Motion motion{
        .flow = out.flow->tensor(),
        .mask = out.mask->tensor(),
        .area = kernels::Window{.x = g.left, .y = g.top, .width = size.width, .height = size.height},
        .at_instant = true};
    const auto blended = ops.warp_blend(a, b, motion, t, result->tensor());
    INFO((blended ? "" : blended.error().detail));
    REQUIRE(blended);
  }
  return take(backend, result->tensor());
}

// --- RIFE ---

// Fused RIFE on one side: the player's verdict pass (two instants of the pair (0, 1), then the next pair).
std::vector<kernels::RgbImage> rife_side(Side side, const fs::path& onnx, bool motion, Size size) {
  const auto loaded = open_side(side);
  gpu::Backend& backend = *loaded->backend;
  REQUIRE(backend.capabilities().rife_fused);
  const kernels::RifeGeometry g = kernels::rife_geometry(size.width, size.height);
  const auto manifest =
      onnx::derive_rife_fused(onnx, derived_dir(), g.padded_height, g.padded_width,
                              motion ? onnx::RifeFusedOutput::Motion : onnx::RifeFusedOutput::Image);
  INFO((manifest ? "" : manifest.error().detail));
  REQUIRE(manifest);
  const auto engine =
      build_engine(backend, *manifest,
                   gpu::Shape{.dims = {1, kernels::kRifeInputChannels, g.padded_height, g.padded_width}},
                   gpu::Lane::Interpolate);
  return images_of(app::play::rife_verdict_pass(
      backend, *engine, {.geometry = g, .width = size.width, .height = size.height, .motion = motion}));
}

void rife_parity(const std::string& file, const std::string& network, bool motion, Size size = kSmall) {
  const fs::path onnx = fs::path(KIRARI_RIFE_MODEL_DIR) / file;
  if (!fs::is_regular_file(onnx)) SKIP("model missing: " << onnx.string());
  if (const std::string missing = missing_backends(); !missing.empty()) SKIP(missing);
  const std::vector<kernels::RgbImage> reference = rife_side(Side::VulkanReference, onnx, motion, size);
  const std::vector<kernels::RgbImage> cuda = rife_side(Side::Cuda, onnx, motion, size);
  REQUIRE(cuda.size() == reference.size());
  for (std::size_t i = 0; i < cuda.size(); ++i)
    judge(row(std::format("{}.{}.{}", network, motion ? "motion" : "frame", i), size), reference[i], cuda[i],
          app::play::kRifeVerdictFloors);
}

// --- DistilDRBA ---

// Fused DistilDRBA on one side: the player's verdict pass (images 0 to 3, an instant on each side of ½).
std::vector<kernels::RgbImage> drba_side(Side side, const fs::path& onnx, bool motion, Size size) {
  const auto loaded = open_side(side);
  gpu::Backend& backend = *loaded->backend;
  REQUIRE(backend.capabilities().drba_fused);
  const kernels::RifeGeometry g = kernels::rife_geometry(size.width, size.height, kernels::kDrbaAlign);
  const auto manifest = onnx::derive_drba_fused(onnx, derived_dir(), g.padded_height, g.padded_width);
  INFO((manifest ? "" : manifest.error().detail));
  REQUIRE(manifest);
  const gpu::Shape shape{.dims = {1, kernels::kDistilDrbaInputPlanes, g.padded_height, g.padded_width}};
  const auto engine = build_engine(backend, *manifest, shape, gpu::Lane::Interpolate);
  const auto names = engine->input_names();
  REQUIRE(names.size() == 2);
  CHECK(names[0] == "pair01");
  CHECK(names[1] == "pair12");
  return images_of(app::play::drba_verdict_pass(
      backend, *engine, {.geometry = g, .width = size.width, .height = size.height, .motion = motion}));
}

void drba_parity(bool motion, Size size = kSmall) {
  const fs::path onnx = fs::path(KIRARI_RIFE_MODEL_DIR) / "distil_drba_v2_lite.onnx";
  if (!fs::is_regular_file(onnx)) SKIP("model missing: " << onnx.string());
  if (const std::string missing = missing_backends(); !missing.empty()) SKIP(missing);
  const std::vector<kernels::RgbImage> reference = drba_side(Side::VulkanReference, onnx, motion, size);
  const std::vector<kernels::RgbImage> cuda = drba_side(Side::Cuda, onnx, motion, size);
  REQUIRE(cuda.size() == reference.size());
  constexpr std::array<float, 2> kInstants{0.25F, 0.75F};  // drba_verdict_pass's
  for (std::size_t i = 0; i < cuda.size() && i < kInstants.size(); ++i)
    judge(row(std::format("distil_drba.{}.t{:.2f}", motion ? "motion" : "frame", kInstants[i]), size),
          reference[i], cuda[i], app::play::kDrbaVerdictFloors);
}

// --- DistilDRBA, kept encodings ---

// What the player announces of a call (upscale_drba.cpp): the same trio at another instant, where it writes
// nothing but the instant, or the trio one image further.
enum class Announce : std::uint8_t { Nothing, SameTrio, NextTrio };

// The fused engine then keeps the encodings it has: the images must have the bits of a call that announces
// nothing. in_place: of such a call whose images are written in its inputs, when the engine reads them where
// they are, which a motion allows. The instants are before ½: always on the middle image of the trio.
void drba_kept_exact(bool motion, Size size, bool in_place = false) {
  const fs::path onnx = fs::path(KIRARI_RIFE_MODEL_DIR) / "distil_drba_v2_lite.onnx";
  if (!fs::is_regular_file(onnx)) SKIP("model missing: " << onnx.string());
  if (const std::string missing = missing_backends(); !missing.empty()) SKIP(missing);
  const auto loaded = open_side(Side::Cuda);
  gpu::Backend& backend = *loaded->backend;
  const kernels::RifeGeometry g = kernels::rife_geometry(size.width, size.height, kernels::kDrbaAlign);
  const auto manifest = onnx::derive_drba_fused(onnx, derived_dir(), g.padded_height, g.padded_width);
  INFO((manifest ? "" : manifest.error().detail));
  REQUIRE(manifest);
  const gpu::Shape shape{.dims = {1, kernels::kDistilDrbaInputPlanes, g.padded_height, g.padded_width}};
  const auto engine = build_engine(backend, *manifest, shape, gpu::Lane::Interpolate);

  struct Call {
    std::size_t first;  // image of the trio
    float t;
    Announce announce;
  };
  constexpr std::array kCalls{
      Call{.first = 0, .t = 0.25F, .announce = Announce::Nothing},
      Call{.first = 0, .t = 0.375F, .announce = Announce::SameTrio},
      Call{.first = 1, .t = 0.25F, .announce = Announce::NextTrio},
      Call{.first = 1, .t = 0.375F, .announce = Announce::SameTrio},
      Call{.first = 2, .t = 0.25F, .announce = Announce::NextTrio},
      Call{.first = 3, .t = 0.25F, .announce = Announce::NextTrio},
  };
  const auto frames = scene(backend, 6, size);
  const auto pair01 = alloc(backend, kernels::kDistilDrbaInputPlanes, g.padded_width, g.padded_height);
  const auto pair12 = alloc(backend, kernels::kDistilDrbaInputPlanes, g.padded_width, g.padded_height);
  const Outputs out = outputs_for(backend, g, motion);
  gpu::KernelOps& ops = *backend.kernels();
  backend.use_lane(gpu::Lane::Interpolate);
  const auto fill = [&](const gpu::Tensor& first, const gpu::Tensor& second, float u,
                        const gpu::Tensor& input, bool written) {
    REQUIRE((written ? ops.rife_input(first, second, u, input) : ops.rife_frames(first, second, u, input)));
  };
  const auto run = [&](const Call& call, Announce announce, bool written) {
    const gpu::Tensor& before = frames[call.first]->tensor();
    const gpu::Tensor& a = frames[call.first + 1]->tensor();
    const gpu::Tensor& b = frames[call.first + 2]->tensor();
    const kernels::DrbaCall at = kernels::drba_call(call.t);
    REQUIRE_FALSE(at.on_b);
    if (announce == Announce::SameTrio) {
      REQUIRE(ops.rife_time(pair01->tensor(), at.u));
      engine->next_times_only();
    } else {
      fill(before, a, at.u, pair01->tensor(), written);
      fill(a, b, at.u, pair12->tensor(), written);
      if (announce == Announce::NextTrio) engine->next_pair_follows();
    }
    const std::array inputs{pair01->tensor(), pair12->tensor()};
    std::vector<gpu::Tensor> outputs = out.tensors;
    const auto ran = backend.enqueue(*engine, inputs, outputs);
    INFO((ran ? "" : ran.error().detail));
    REQUIRE(ran);
    return finish(backend, out, g, a, b, call.t, size);
  };
  std::vector<kernels::RgbImage> kept;
  for (const Call& call : kCalls) kept.push_back(run(call, call.announce, !in_place));
  for (std::size_t i = 0; i < kCalls.size(); ++i) {
    const kernels::RgbImage fresh = run(kCalls[i], Announce::Nothing, true);
    for (std::size_t c = 0; c < 3; ++c) {
      INFO("call " << i << ", plane " << c);
      CHECK(kept[i].planes[c].data == fresh.planes[c].data);
    }
  }
  backend.use_lane(gpu::Lane::Upscale);
  backend.drain();
}

}  // namespace

TEST_CASE("Cross parity: fused RIFE, CUDA against the Vulkan reference",
          "[.cross_parity][backend_cuda][cuda][parity]") {
  SECTION("4.25, image") {
    rife_parity("rife_v4.25.onnx", "rife_4.25", false);
  }
  SECTION("4.25, flow and mask") {
    rife_parity("rife_v4.25.onnx", "rife_4.25", true);
  }
  SECTION("4.22 lite, image") {
    rife_parity("rife_v4.22_lite.onnx", "rife_4.22_lite", false);
  }
  SECTION("4.22 lite, flow and mask") {
    rife_parity("rife_v4.22_lite.onnx", "rife_4.22_lite", true);
  }
  SECTION("4.25, flow and mask, 720p") {
    rife_parity("rife_v4.25.onnx", "rife_4.25", true, k720);
  }
  SECTION("4.22 lite, flow and mask, 720p") {
    rife_parity("rife_v4.22_lite.onnx", "rife_4.22_lite", true, k720);
  }
  SECTION("4.25, image, 1080p") {
    rife_parity("rife_v4.25.onnx", "rife_4.25", false, k1080);
  }
  SECTION("4.25, flow and mask, 1080p") {
    rife_parity("rife_v4.25.onnx", "rife_4.25", true, k1080);
  }
  SECTION("4.22 lite, image, 1080p") {
    rife_parity("rife_v4.22_lite.onnx", "rife_4.22_lite", false, k1080);
  }
  SECTION("4.22 lite, flow and mask, 1080p") {
    rife_parity("rife_v4.22_lite.onnx", "rife_4.22_lite", true, k1080);
  }
  SECTION("4.25, flow and mask, 1440p") {
    rife_parity("rife_v4.25.onnx", "rife_4.25", true, k1440);
  }
  SECTION("4.22 lite, flow and mask, 1440p") {
    rife_parity("rife_v4.22_lite.onnx", "rife_4.22_lite", true, k1440);
  }
}

TEST_CASE("Cross parity: fused DistilDRBA, CUDA against the Vulkan reference",
          "[.cross_parity][backend_cuda][cuda][parity]") {
  SECTION("image") {
    drba_parity(false);
  }
  SECTION("flow and mask") {
    drba_parity(true);
  }
  SECTION("flow and mask, 720p") {
    drba_parity(true, k720);
  }
  SECTION("image, 1080p") {
    drba_parity(false, k1080);
  }
  SECTION("flow and mask, 1080p") {
    drba_parity(true, k1080);
  }
  SECTION("flow and mask, 1440p") {
    drba_parity(true, k1440);
  }
}

TEST_CASE("Cross parity: fused DistilDRBA, the calls that keep encodings give the bits of the others",
          "[.cross_parity][backend_cuda][cuda][parity]") {
  SECTION("image, 1080p") {
    drba_kept_exact(false, k1080);
  }
  SECTION("flow and mask, 1080p") {
    drba_kept_exact(true, k1080);
  }
  SECTION("flow and mask, the images read where they are, 1080p") {
    drba_kept_exact(true, k1080, true);
  }
  SECTION("image, 640 x 360") {
    drba_kept_exact(false, kSmall);
  }
  SECTION("flow and mask, the images read where they are, 640 x 360") {
    drba_kept_exact(true, kSmall, true);
  }
}

}  // namespace kirari::test::cross
