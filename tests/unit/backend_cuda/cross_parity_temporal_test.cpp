// The cross parity of TemporalFix (cross_parity.h): the same ONNX split into a fused encoder and window
// (".tfixfused" manifests), which both backends build and load, then run as the chain runs it
// (app/play/live/chain_temporal.cpp, chain/run/upscale_temporal.cpp): the encoder on each of the seven work
// images, then the window over the seven images and their encodings, the middle image stabilized at the
// output. The network at the work size, then at half size; at 640 × 360 and at 1920 × 1080, the size of a
// 1080p source, where TemporalFix runs before SPAN. Hidden test, on the NVIDIA card and the player's models:
// kirari_backend_cuda_tests "[.cross_parity]", also run by `ctest -L parity`.
#include <array>
#include <cstddef>
#include <filesystem>
#include <format>
#include <memory>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "cross_parity.h"
#include "kernels/spec/tfix_fused.h"
#include "onnx/onnx_cache.h"
#include "onnx/onnx_frames.h"
#include "onnx/tfix_split.h"

namespace kirari::test::cross {
namespace {

namespace fs = std::filesystem;

constexpr auto kFrames = static_cast<std::size_t>(kernels::kTfixFrames);

kernels::RgbImage tfix_side(Side side, const fs::path& onnx, bool half, int width, int height) {
  const auto loaded = open_side(side);
  gpu::Backend& backend = *loaded->backend;
  backend.use_lane(gpu::Lane::Upscale);
  const int net_height = half ? height / 2 : height;
  const int net_width = half ? width / 2 : width;
  REQUIRE(kernels::tfix_size_valid(net_height, net_width));
  const auto derive = [&](onnx::TfixRole role) {
    auto manifest = onnx::derive_tfix_fused(onnx, derived_dir(), role, net_height, net_width, half);
    INFO((manifest ? "" : manifest.error().detail));
    REQUIRE(manifest);
    return *manifest;
  };
  const gpu::Shape image{.dims = {1, kernels::kTfixImage, height, width}};
  const auto encoder = build_engine(backend, derive(onnx::TfixRole::Encoder), image, gpu::Lane::Upscale);
  const auto window = build_engine(backend, derive(onnx::TfixRole::Window), image, gpu::Lane::Upscale);
  REQUIRE(encoder->input_names().size() == 1);
  REQUIRE(encoder->output_names().size() == 1);
  REQUIRE(window->input_names().size() == 2 * kFrames);
  REQUIRE(window->output_names().size() == 1);
  for (std::size_t k = 0; k < kFrames; ++k) {
    CHECK(window->input_names()[k] == onnx::frame_input_name("input", static_cast<int>(k)));
    CHECK(window->input_names()[kFrames + k] == onnx::feature_input_name("features", static_cast<int>(k)));
  }
  // The window's images and their encodings, stored as the chain keeps them (tfix_packed_planes).
  const int packed_planes = kernels::tfix_packed_planes(net_height, net_width, half);
  std::vector<std::unique_ptr<gpu::TensorBuffer>> frames;
  std::vector<std::unique_ptr<gpu::TensorBuffer>> packed;
  std::array<gpu::Tensor, 2 * kFrames> inputs;
  for (std::size_t k = 0; k < kFrames; ++k) {
    frames.push_back(alloc(backend, kernels::kTfixImage, width, height));
    packed.push_back(alloc(backend, packed_planes, width, height));
    put(backend, frames[k]->tensor(), scene_frame(static_cast<int>(k), width, height));
    const std::array encode_in{frames[k]->tensor()};
    std::array encode_out{packed[k]->tensor()};
    const auto encoded = backend.enqueue(*encoder, encode_in, encode_out);
    INFO((encoded ? "" : encoded.error().detail));
    REQUIRE(encoded);
    inputs[k] = frames[k]->tensor();
    inputs[kFrames + k] = packed[k]->tensor();
  }
  const auto out = alloc(backend, kernels::kTfixImage, width, height);
  std::array outputs{out->tensor()};
  const auto ran = backend.enqueue(*window, inputs, outputs);
  INFO((ran ? "" : ran.error().detail));
  REQUIRE(ran);
  kernels::RgbImage result = take(backend, out->tensor());
  backend.drain();
  return result;
}

void tfix_parity(const std::string& file, const std::string& strength) {
  const fs::path onnx = fs::path(KIRARI_TFIX_MODEL_DIR) / file;
  if (!fs::is_regular_file(onnx)) SKIP("TemporalFix model missing: " << onnx.string());
  if (const std::string missing = missing_backends(); !missing.empty()) SKIP(missing);
  for (const auto [width, height] : {std::array{kWidth, kHeight}, std::array{1920, 1080}}) {
    for (const bool half : {false, true}) {
      INFO(width << " x " << height << ", half size: " << half);
      const kernels::RgbImage reference = tfix_side(Side::VulkanReference, onnx, half, width, height);
      const kernels::RgbImage cuda = tfix_side(Side::Cuda, onnx, half, width, height);
      const std::string at = width == kWidth ? std::string() : std::format(".{}p", height);
      judge(std::format("temporalfix_{}.{}{}", strength, half ? "half" : "full", at), reference, cuda);
    }
  }
}

}  // namespace

// The menu's three strengths (chain/run/temporal_fix.h).
TEST_CASE("Cross parity: fused TemporalFix, CUDA against the Vulkan reference",
          "[.cross_parity][backend_cuda][cuda][parity]") {
  SECTION("Light") {
    tfix_parity("temporalfix_s1_v1.1_op18_fp16.onnx", "light");
  }
  SECTION("Normal") {
    tfix_parity("temporalfix_s2_v1_op18_fp16.onnx", "normal");
  }
  SECTION("Strong") {
    tfix_parity("temporalfix_s3_v1_op18_fp16.onnx", "strong");
  }
}

}  // namespace kirari::test::cross
