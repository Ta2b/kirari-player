// Hidden bench of fused RIFE (4.25 and 4.22 lite) at playback size (1920 × 1088): the time of a frame in
// steady state, encoder included one time in three (factor 3: the following pair keeps B's encoding), then
// without the encoder, and the dispatch profile of the networks in the log. The difference between the whole
// frame and the sum of the networks is what the glue kernels and the gaps between submissions cost. The
// image, or the motion variant (the flow and the mask), the playback one when the warp follows SPAN. The
// second bench takes two sizes that the tables do not record (1280 × 768, 3840 × 2176): the deduced choices
// serve there.
//   kirari_vk_backend_tests "[.rife_fused_bench]"
//   kirari_vk_backend_tests "[.rife_fused_bench_sizes]"
#include <array>
#include <chrono>
#include <filesystem>
#include <format>
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "backend_rig.h"
#include "core/sha256.h"
#include "gpu/vulkan/backend/nets/rife/fused_engine.h"
#include "onnx/rife_split.h"

namespace kirari::gpu::vk::test {
namespace {

namespace fs = std::filesystem;
constexpr int kFrames = 120;

// The time of a frame of name at width × height, like playback: the tables' choice or the deduced choice,
// without measurement; the profile on request; with or without cooperative matrices (--vk-no-matrix).
void bench(const std::string& name, int width, int height, bool matrices, bool profile,
           onnx::RifeFusedOutput output = onnx::RifeFusedOutput::Image) {
  const fs::path onnx = fs::path(KIRARI_RIFE_MODEL_DIR) / (name + ".onnx");
  if (!fs::is_regular_file(onnx)) SKIP("model missing: " << onnx.string());
  TempDir dir("kirari-rife-fused-bench");
  std::unique_ptr<VulkanBackend> backend =
      make_backend(dir.path() / "cache", {.autotune = true, .profile_dispatches = profile},
                   matrices ? 0U : kTrialVkNoMatrix);
  if (!backend->capabilities().rife_fused) SKIP("device without 16-bit storage");
  const Shape input_shape{.dims = {1, 11, height, width}};
  Progress progress;
  const auto manifest = onnx::derive_rife_fused(onnx, dir.path(), height, width, output);
  REQUIRE(manifest);
  auto sha = core::sha256_file(*manifest);
  REQUIRE(sha);
  const ModelSpec spec{
      .id = manifest->stem().string(), .onnx_path = *manifest, .sha256 = *sha, .precision = TensorType::F16};
  auto artifact =
      backend->build(spec, {.min = input_shape, .opt = input_shape, .max = input_shape}, progress);
  if (!artifact) FAIL(artifact.error().detail);
  auto loaded = backend->load(*artifact);
  if (!loaded) FAIL(loaded.error().detail);
  auto* fused = dynamic_cast<RifeFusedEngine*>(loaded->get());
  REQUIRE(fused != nullptr);

  auto a = rgb_tensor(*backend, width, height, TensorType::F16);
  auto b = rgb_tensor(*backend, width, height, TensorType::F16);
  write_tensor(*backend, a->tensor(), rgb_bytes(synthetic_rgb(width, height, 1), TensorType::F16));
  write_tensor(*backend, b->tensor(), rgb_bytes(synthetic_rgb(width, height, 2), TensorType::F16));
  std::array<std::unique_ptr<TensorBuffer>, 2> inputs;
  for (auto& input : inputs) {
    auto made = backend->alloc_tensor(TensorType::F16, input_shape);
    REQUIRE(made);
    input = std::move(*made);
  }
  const bool motion = output == onnx::RifeFusedOutput::Motion;
  auto out = rgb_tensor(*backend, width, height, TensorType::F16, motion ? 4 : 3);
  auto mask = rgb_tensor(*backend, width, height, TensorType::F16, 1);
  std::vector<Tensor> outs{out->tensor()};
  if (motion) outs.push_back(mask->tensor());

  // One frame: a new pair every three calls (B's encoder alone), otherwise the instant alone.
  const auto frame = [&](int i, bool encode) {
    const Tensor& input = inputs[static_cast<std::size_t>((i / 3) % 2)]->tensor();
    const float t = 0.25F * static_cast<float>(1 + i % 3);
    if (encode && i % 3 == 0) {
      REQUIRE(backend->kernels()->rife_input(a->tensor(), b->tensor(), t, input));
      if (i > 0) fused->next_pair_follows();
    } else {
      REQUIRE(backend->kernels()->rife_time(input, t));
      if (i > 0) fused->next_times_only();
    }
    const std::array ins{input};
    REQUIRE(backend->enqueue(*fused, ins, outs));
  };
  const auto timed = [&](bool encode) {
    // Reading a tensor waits for everything the backend's queues have received.
    const auto drain = [&] { (void)read_tensor(*backend, out->tensor(), 2); };
    for (int i = 0; i < 12; ++i) frame(i, encode);
    drain();
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < kFrames; ++i) frame(i, encode);
    drain();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() /
           kFrames;
  };
  const double with_encoder = timed(true);
  const double without_encoder = timed(false);
  std::cout << std::format(
      "\n== Fused {} {}×{}{}{}{}: {:.3f} ms per frame (encoder once in three), "
      "{:.3f} ms without encoder ==\n",
      name, width, height, motion ? ", motion" : "", matrices ? "" : ", without matrices",
      profile ? ", dispatch profile" : "", with_encoder, without_encoder);
  for (const GpuStageSummary& step : backend->kernels()->gpu_profile())
    if (step.name.starts_with("RIFE, "))
      std::cout << std::format("{:<24} {:>7.3f} ms\n", step.name, step.median_ms);
  loaded->reset();  // the networks' profile is written to the log when they unload
}

}  // namespace

TEST_CASE("Fused RIFE: time of a frame at 1920 × 1088", "[.rife_fused_bench]") {
  const std::string name = GENERATE(as<std::string>{}, "rife_v4.25", "rife_v4.22_lite");
  const bool matrices = GENERATE(true, false);
  const bool profile = GENERATE(false, true);
  const auto output = GENERATE(onnx::RifeFusedOutput::Image, onnx::RifeFusedOutput::Motion);
  if (!matrices && output == onnx::RifeFusedOutput::Motion) SKIP("motion: with matrices only");
  bench(name, 1920, 1088, matrices, profile, output);
}

TEST_CASE("Fused RIFE: time of a frame outside the table sizes", "[.rife_fused_bench_sizes]") {
  const std::string name = GENERATE(as<std::string>{}, "rife_v4.25", "rife_v4.22_lite");
  const auto [width, height] = GENERATE(std::pair{1280, 768}, std::pair{3840, 2176});
  const bool profile = GENERATE(false, true);
  bench(name, width, height, true, profile);
}

}  // namespace kirari::gpu::vk::test
