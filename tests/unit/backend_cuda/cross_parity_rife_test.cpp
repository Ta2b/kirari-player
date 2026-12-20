// The cross parity of RIFE (4.25, 4.22 lite) and DistilDRBA (cross_parity.h): the same ONNX split into a
// fused engine (".rifefused", ".drbafused" manifests), which both backends build and load, then run as the
// gpu stage runs it (chain/run/upscale_motion.cpp, upscale_drba.cpp): rife_input from the work images, one
// pass of the engine, then the cropped image (rife_crop) or, in the motion variant, the warp and blend of the
// two images at the instant (warp_blend). At 640 × 360 and at 1920 × 1080: the native engines choose their
// path by size (DistilDRBA's dedicated 1920 × 1088 load, RIFE's measured tile presets), and 1080p is what the
// player plays most. Hidden test, on the NVIDIA card and the player's models: kirari_backend_cuda_tests
// "[.cross_parity]", also run by `ctest -L parity`.
#include <array>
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

// The measured instants: one on each side of the middle (DistilDRBA changes its central image at ½).
constexpr std::array<float, 2> kInstants{0.25F, 0.75F};

// The work size of a measurement.
struct Size {
  int width = kWidth;
  int height = kHeight;
};
constexpr Size kSmall{};
constexpr Size k1080{.width = 1920, .height = 1080};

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

// Fused RIFE on one side: one pass per instant of kInstants on the pair (0, 1).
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
  const auto frames = scene(backend, 2, size);
  const auto input = alloc(backend, kernels::kRifeInputChannels, g.padded_width, g.padded_height);
  const Outputs out = outputs_for(backend, g, motion);
  std::vector<kernels::RgbImage> results;
  backend.use_lane(gpu::Lane::Interpolate);
  for (const float t : kInstants) {
    const gpu::Tensor& a = frames[0]->tensor();
    const gpu::Tensor& b = frames[1]->tensor();
    REQUIRE(backend.kernels()->rife_input(a, b, t, input->tensor()));
    const std::array inputs{input->tensor()};
    std::vector<gpu::Tensor> outputs = out.tensors;
    const auto ran = backend.enqueue(*engine, inputs, outputs);
    INFO((ran ? "" : ran.error().detail));
    REQUIRE(ran);
    results.push_back(finish(backend, out, g, a, b, t, size));
  }
  backend.use_lane(gpu::Lane::Upscale);
  backend.drain();
  return results;
}

void rife_parity(const std::string& file, const std::string& network, bool motion, Size size = kSmall) {
  const fs::path onnx = fs::path(KIRARI_RIFE_MODEL_DIR) / file;
  if (!fs::is_regular_file(onnx)) SKIP("model missing: " << onnx.string());
  if (const std::string missing = missing_backends(); !missing.empty()) SKIP(missing);
  const std::vector<kernels::RgbImage> reference = rife_side(Side::VulkanReference, onnx, motion, size);
  const std::vector<kernels::RgbImage> cuda = rife_side(Side::Cuda, onnx, motion, size);
  REQUIRE(cuda.size() == reference.size());
  for (std::size_t i = 0; i < kInstants.size(); ++i)
    judge(row(std::format("{}.{}.t{:.2f}", network, motion ? "motion" : "frame", kInstants[i]), size),
          reference[i], cuda[i]);
}

// --- DistilDRBA ---

// Fused DistilDRBA on one side over images 0 to 3, a = 1 and b = 2: before ½, centred on a (img0 = the image
// before); from ½ on, centred on b (img2 = the image after).
std::vector<kernels::RgbImage> drba_side(Side side, const fs::path& onnx, bool motion, Size size) {
  const auto loaded = open_side(side);
  gpu::Backend& backend = *loaded->backend;
  REQUIRE(backend.capabilities().drba_fused);
  const kernels::RifeGeometry g = kernels::rife_geometry(size.width, size.height);
  const auto manifest = onnx::derive_drba_fused(onnx, derived_dir(), g.padded_height, g.padded_width);
  INFO((manifest ? "" : manifest.error().detail));
  REQUIRE(manifest);
  const gpu::Shape shape{.dims = {1, kernels::kDistilDrbaInputPlanes, g.padded_height, g.padded_width}};
  const auto engine = build_engine(backend, *manifest, shape, gpu::Lane::Interpolate);
  const auto names = engine->input_names();
  REQUIRE(names.size() == 2);
  CHECK(names[0] == "pair01");
  CHECK(names[1] == "pair12");
  const auto frames = scene(backend, 4, size);
  const auto pair01 = alloc(backend, kernels::kDistilDrbaInputPlanes, g.padded_width, g.padded_height);
  const auto pair12 = alloc(backend, kernels::kDistilDrbaInputPlanes, g.padded_width, g.padded_height);
  const Outputs out = outputs_for(backend, g, motion);
  gpu::KernelOps& ops = *backend.kernels();
  std::vector<kernels::RgbImage> results;
  backend.use_lane(gpu::Lane::Interpolate);
  for (const float t : kInstants) {
    const kernels::DrbaCall call = kernels::drba_call(t);
    const gpu::Tensor& a = frames[1]->tensor();
    const gpu::Tensor& b = frames[2]->tensor();
    const gpu::Tensor& img0 = call.on_b ? a : frames[0]->tensor();
    const gpu::Tensor& img1 = call.on_b ? b : a;
    const gpu::Tensor& img2 = call.on_b ? frames[3]->tensor() : b;
    REQUIRE(ops.rife_input(img0, img1, call.u, pair01->tensor()));
    REQUIRE(ops.rife_input(img1, img2, call.u, pair12->tensor()));
    const std::array inputs{pair01->tensor(), pair12->tensor()};
    std::vector<gpu::Tensor> outputs = out.tensors;
    const auto ran = backend.enqueue(*engine, inputs, outputs);
    INFO((ran ? "" : ran.error().detail));
    REQUIRE(ran);
    // The warp reads the centre image then that of the chosen side: b then a from ½ on (upscale_drba.cpp).
    results.push_back(call.on_b ? finish(backend, out, g, b, a, 1.0F - t, size)
                                : finish(backend, out, g, a, b, t, size));
  }
  backend.use_lane(gpu::Lane::Upscale);
  backend.drain();
  return results;
}

void drba_parity(bool motion, Size size = kSmall) {
  const fs::path onnx = fs::path(KIRARI_RIFE_MODEL_DIR) / "distil_drba_v2_lite.onnx";
  if (!fs::is_regular_file(onnx)) SKIP("model missing: " << onnx.string());
  if (const std::string missing = missing_backends(); !missing.empty()) SKIP(missing);
  const std::vector<kernels::RgbImage> reference = drba_side(Side::VulkanReference, onnx, motion, size);
  const std::vector<kernels::RgbImage> cuda = drba_side(Side::Cuda, onnx, motion, size);
  REQUIRE(cuda.size() == reference.size());
  for (std::size_t i = 0; i < kInstants.size(); ++i)
    judge(row(std::format("distil_drba.{}.t{:.2f}", motion ? "motion" : "frame", kInstants[i]), size),
          reference[i], cuda[i]);
}

// The call that only changes the instant (upscale_drba.cpp: same frames, rife_time on pair01 and
// Engine::next_times_only, the fused engine keeping its downscales and encodings) gives the bits of a full
// call at the same instant. Both instants are before ½, so on the same central image.
void drba_times_only_exact(bool motion, Size size) {
  const fs::path onnx = fs::path(KIRARI_RIFE_MODEL_DIR) / "distil_drba_v2_lite.onnx";
  if (!fs::is_regular_file(onnx)) SKIP("model missing: " << onnx.string());
  if (const std::string missing = missing_backends(); !missing.empty()) SKIP(missing);
  const auto loaded = open_side(Side::Cuda);
  gpu::Backend& backend = *loaded->backend;
  const kernels::RifeGeometry g = kernels::rife_geometry(size.width, size.height);
  const auto manifest = onnx::derive_drba_fused(onnx, derived_dir(), g.padded_height, g.padded_width);
  INFO((manifest ? "" : manifest.error().detail));
  REQUIRE(manifest);
  const gpu::Shape shape{.dims = {1, kernels::kDistilDrbaInputPlanes, g.padded_height, g.padded_width}};
  const auto engine = build_engine(backend, *manifest, shape, gpu::Lane::Interpolate);
  const auto frames = scene(backend, 3, size);
  const auto pair01 = alloc(backend, kernels::kDistilDrbaInputPlanes, g.padded_width, g.padded_height);
  const auto pair12 = alloc(backend, kernels::kDistilDrbaInputPlanes, g.padded_width, g.padded_height);
  const Outputs out = outputs_for(backend, g, motion);
  gpu::KernelOps& ops = *backend.kernels();
  const gpu::Tensor& img0 = frames[0]->tensor();
  const gpu::Tensor& a = frames[1]->tensor();
  const gpu::Tensor& b = frames[2]->tensor();
  backend.use_lane(gpu::Lane::Interpolate);
  const auto run = [&](float t, bool times_only) {
    const kernels::DrbaCall call = kernels::drba_call(t);
    REQUIRE_FALSE(call.on_b);
    if (times_only) {
      REQUIRE(ops.rife_time(pair01->tensor(), call.u));
      engine->next_times_only();
    } else {
      REQUIRE(ops.rife_input(img0, a, call.u, pair01->tensor()));
      REQUIRE(ops.rife_input(a, b, call.u, pair12->tensor()));
    }
    const std::array inputs{pair01->tensor(), pair12->tensor()};
    std::vector<gpu::Tensor> outputs = out.tensors;
    const auto ran = backend.enqueue(*engine, inputs, outputs);
    INFO((ran ? "" : ran.error().detail));
    REQUIRE(ran);
    return finish(backend, out, g, a, b, t, size);
  };
  static_cast<void>(run(0.25F, false));
  const kernels::RgbImage kept = run(0.375F, true);
  const kernels::RgbImage fresh = run(0.375F, false);
  backend.use_lane(gpu::Lane::Upscale);
  backend.drain();
  for (std::size_t c = 0; c < 3; ++c) {
    INFO("plane " << c);
    CHECK(kept.planes[c].data == fresh.planes[c].data);
  }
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
  // The measured tile presets of the reference card (rife/engine.cpp) only apply at 1920 × 1088.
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
}

TEST_CASE("Cross parity: fused DistilDRBA, CUDA against the Vulkan reference",
          "[.cross_parity][backend_cuda][cuda][parity]") {
  SECTION("image") {
    drba_parity(false);
  }
  SECTION("flow and mask") {
    drba_parity(true);
  }
  // 1920 × 1088: the dedicated load (drba/engine.cpp: batched encoder, compact tail, glue), on every card.
  SECTION("image, 1080p") {
    drba_parity(false, k1080);
  }
  SECTION("flow and mask, 1080p") {
    drba_parity(true, k1080);
  }
}

TEST_CASE("Cross parity: fused DistilDRBA, a call that only changes the instant gives the bits of a full one",
          "[.cross_parity][backend_cuda][cuda][parity]") {
  SECTION("image, 1080p") {
    drba_times_only_exact(false, k1080);
  }
  SECTION("flow and mask, 1080p") {
    drba_times_only_exact(true, k1080);
  }
  SECTION("image, 640 x 360") {
    drba_times_only_exact(false, kSmall);
  }
}

}  // namespace kirari::test::cross
