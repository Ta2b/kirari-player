// Hidden bench of fused TemporalFix at 1920 × 1080, as the chain runs it (chain/run/upscale_temporal.cpp):
// the window over seven images encoded once, and the encoder of one image, at half size and at full size; the
// dispatch profile of the networks in the log, to compare with the CUDA graph node by node of the cross
// bench.
//   kirari_vk_backend_tests "[.tfix_fused_bench]"
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <iostream>
#include <memory>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "backend_rig.h"
#include "core/sha256.h"
#include "kernels/spec/tfix_fused.h"
#include "onnx/tfix_split.h"

namespace kirari::gpu::vk::test {
namespace {

namespace fs = std::filesystem;
constexpr int kHeight = 1080;
constexpr int kWidth = 1920;
constexpr int kPasses = 60;
constexpr auto kFrames = static_cast<std::size_t>(kernels::kTfixFrames);

std::unique_ptr<Engine> built(VulkanBackend& backend, const fs::path& manifest, const Shape& shape) {
  const auto sha = core::sha256_file(manifest);
  REQUIRE(sha);
  Progress progress;
  auto artifact = backend.build(ModelSpec{.id = manifest.stem().string(),
                                          .onnx_path = manifest,
                                          .sha256 = *sha,
                                          .precision = TensorType::F16},
                                ShapeSet{.min = shape, .opt = shape, .max = shape}, progress);
  if (!artifact) FAIL(artifact.error().detail);
  auto engine = backend.load(*artifact);
  if (!engine) FAIL(engine.error().detail);
  return std::move(*engine);
}

// The mean time of a pass, queues drained before and after (reading a tensor back waits for everything).
double timed(VulkanBackend& backend, Engine& engine, std::span<const Tensor> inputs,
             std::span<Tensor> outputs) {
  const auto pass = [&] { REQUIRE(backend.enqueue(engine, inputs, outputs)); };
  for (int i = 0; i < 12; ++i) pass();
  (void)read_tensor(backend, outputs[0], 2);
  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < kPasses; ++i) pass();
  (void)read_tensor(backend, outputs[0], 2);
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() /
         kPasses;
}

}  // namespace

TEST_CASE("Fused TemporalFix: time of the window at 1920 × 1080", "[.tfix_fused_bench]") {
  const fs::path model = fs::path(KIRARI_TFIX_MODEL_DIR) / "temporalfix_s2_v1_op18_fp16.onnx";
  if (!fs::is_regular_file(model)) SKIP("TemporalFix model missing: " << model.string());
  const bool matrices = std::getenv("KIRARI_AB_M") != nullptr;
  const bool half = GENERATE(true, false);
  const bool profile = GENERATE(false, true);  // its timestamps take time: the pass is timed without them
  TempDir dir("kirari-tfix-fused-bench");
  // Like playback: the tables' choice or the deduced choice, without measurement; the backend's log on the
  // output, where the dispatch profile goes when the networks unload.
  auto created = VulkanBackend::create(
      BackendInit{.cache_dir = dir.path() / "cache",
                  .log = [](BackendLogLevel, std::string_view line) { std::cout << line << '\n'; },
                  .trials = matrices ? 0U : kTrialVkNoMatrix},
      {.autotune = true, .profile_dispatches = profile});
  if (!created) SKIP("no Vulkan: " << created.error().detail);
  std::unique_ptr<VulkanBackend> backend = std::move(*created);
  const int net_height = half ? kHeight / 2 : kHeight;
  const int net_width = half ? kWidth / 2 : kWidth;
  const auto derive = [&](onnx::TfixRole role) {
    auto manifest = onnx::derive_tfix_fused(model, dir.path(), role, net_height, net_width, half);
    REQUIRE(manifest);
    return *manifest;
  };
  const Shape image{.dims = {1, kernels::kTfixImage, kHeight, kWidth}};
  auto encoder = built(*backend, derive(onnx::TfixRole::Encoder), image);
  auto window = built(*backend, derive(onnx::TfixRole::Window), image);
  const int packed_planes = kernels::tfix_packed_planes(net_height, net_width, half, false);
  std::vector<std::unique_ptr<TensorBuffer>> frames;
  std::vector<std::unique_ptr<TensorBuffer>> packed;
  std::array<Tensor, 2 * kFrames> inputs;
  for (std::size_t k = 0; k < kFrames; ++k) {
    frames.push_back(rgb_tensor(*backend, kWidth, kHeight, TensorType::F16));
    write_tensor(
        *backend, frames[k]->tensor(),
        rgb_bytes(synthetic_rgb(kWidth, kHeight, static_cast<std::uint32_t>(k + 1)), TensorType::F16));
    packed.push_back(rgb_tensor(*backend, kWidth, kHeight, TensorType::F16, packed_planes));
    inputs[k] = frames[k]->tensor();
    inputs[kFrames + k] = packed[k]->tensor();
    const std::array encode_in{frames[k]->tensor()};
    std::array encode_out{packed[k]->tensor()};
    REQUIRE(backend->enqueue(*encoder, encode_in, encode_out));
  }
  double encode = 0.0;
  {
    const std::array encode_in{frames[0]->tensor()};
    std::array encode_out{packed[0]->tensor()};
    encode = timed(*backend, *encoder, encode_in, encode_out);
  }
  auto out = rgb_tensor(*backend, kWidth, kHeight, TensorType::F16);
  std::array outputs{out->tensor()};
  const double full = timed(*backend, *window, inputs, outputs);
  std::cout << std::format("\n== Fused TemporalFix {}×{}, {}{}{}: window {:.3f} ms, encoder {:.3f} ms ==\n",
                           kWidth, kHeight, half ? "half size" : "full size",
                           matrices ? "" : ", without matrices", profile ? ", dispatch profile" : "", full,
                           encode);
  for (const GpuStageSummary& step : backend->kernels()->gpu_profile())
    if (step.name.starts_with("TemporalFix, "))
      std::cout << std::format("{:<28} {:>7.3f} ms\n", step.name, step.median_ms);
  window.reset();  // the networks' profile is written to the log when they unload
  encoder.reset();
}

}  // namespace kirari::gpu::vk::test
