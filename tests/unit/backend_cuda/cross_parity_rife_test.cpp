// The cross parity of RIFE (4.25, 4.22 lite) and DistilDRBA (cross_parity.h): the same ONNX split into a
// fused engine (".rifefused", ".drbafused" manifests), which both backends build and load, then run through
// the player's verdict passes (app/play/engines/verdict_probes.h): rife_input from the work images, the
// engine, then the cropped image (rife_crop) or, in the motion variant, the warp and blend of the two images
// at the instant (warp_blend). Hidden test, on the NVIDIA card and the player's models:
// kirari_backend_cuda_tests "[.cross_parity]".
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

// --- RIFE ---

// Fused RIFE on one side: the player's verdict pass (two instants of the pair (0, 1), then the next pair).
std::vector<kernels::RgbImage> rife_side(Side side, const fs::path& onnx, bool motion) {
  const auto loaded = open_side(side);
  gpu::Backend& backend = *loaded->backend;
  REQUIRE(backend.capabilities().rife_fused);
  const kernels::RifeGeometry g = kernels::rife_geometry(kWidth, kHeight);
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
      backend, *engine, {.geometry = g, .width = kWidth, .height = kHeight, .motion = motion}));
}

void rife_parity(const std::string& file, const std::string& network, bool motion) {
  const fs::path onnx = fs::path(KIRARI_RIFE_MODEL_DIR) / file;
  if (!fs::is_regular_file(onnx)) SKIP("model missing: " << onnx.string());
  if (const std::string missing = missing_backends(); !missing.empty()) SKIP(missing);
  const std::vector<kernels::RgbImage> reference = rife_side(Side::VulkanReference, onnx, motion);
  const std::vector<kernels::RgbImage> cuda = rife_side(Side::Cuda, onnx, motion);
  REQUIRE(cuda.size() == reference.size());
  for (std::size_t i = 0; i < cuda.size(); ++i)
    judge(std::format("{}.{}.{}", network, motion ? "motion" : "frame", i), reference[i], cuda[i]);
}

// --- DistilDRBA ---

// Fused DistilDRBA on one side: the player's verdict pass (images 0 to 3, an instant on each side of ½).
std::vector<kernels::RgbImage> drba_side(Side side, const fs::path& onnx, bool motion) {
  const auto loaded = open_side(side);
  gpu::Backend& backend = *loaded->backend;
  REQUIRE(backend.capabilities().drba_fused);
  const kernels::RifeGeometry g = kernels::rife_geometry(kWidth, kHeight);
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
      backend, *engine, {.geometry = g, .width = kWidth, .height = kHeight, .motion = motion}));
}

void drba_parity(bool motion) {
  const fs::path onnx = fs::path(KIRARI_RIFE_MODEL_DIR) / "distil_drba_v2_lite.onnx";
  if (!fs::is_regular_file(onnx)) SKIP("model missing: " << onnx.string());
  if (const std::string missing = missing_backends(); !missing.empty()) SKIP(missing);
  const std::vector<kernels::RgbImage> reference = drba_side(Side::VulkanReference, onnx, motion);
  const std::vector<kernels::RgbImage> cuda = drba_side(Side::Cuda, onnx, motion);
  REQUIRE(cuda.size() == reference.size());
  constexpr std::array<float, 2> kInstants{0.25F, 0.75F};  // drba_verdict_pass's
  for (std::size_t i = 0; i < cuda.size() && i < kInstants.size(); ++i)
    judge(std::format("distil_drba.{}.t{:.2f}", motion ? "motion" : "frame", kInstants[i]), reference[i],
          cuda[i]);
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
}

TEST_CASE("Cross parity: fused DistilDRBA, CUDA against the Vulkan reference",
          "[.cross_parity][backend_cuda][cuda][parity]") {
  SECTION("image") {
    drba_parity(false);
  }
  SECTION("flow and mask") {
    drba_parity(true);
  }
}

}  // namespace kirari::test::cross
