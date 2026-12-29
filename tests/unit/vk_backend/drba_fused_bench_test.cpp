// Hidden bench of fused DistilDRBA v2 lite at playback size (1920 × 1088): the time of a pass in steady
// state, a new pair at each pass then the same instant replayed (next_times_only: no image encoded),
// and the dispatch profile of the networks in the log. The difference between the whole pass and the sum of
// the networks is what the glue kernels and the gaps between submissions cost.
//   kirari_vk_backend_tests "[.drba_fused_bench]"
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstdint>
#include <filesystem>
#include <format>
#include <iostream>
#include <memory>
#include <string_view>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "backend_rig.h"
#include "core/sha256.h"
#include "onnx/drba_split.h"

namespace kirari::gpu::vk::test {
namespace {

namespace fs = std::filesystem;
constexpr int kHeight = 1088;
constexpr int kWidth = 1920;
constexpr int kPasses = 120;

}  // namespace

TEST_CASE("Fused DistilDRBA: time of a pass at 1920 × 1088", "[.drba_fused_bench]") {
  const fs::path onnx = fs::path(KIRARI_RIFE_MODEL_DIR) / "distil_drba_v2_lite.onnx";
  if (!fs::is_regular_file(onnx)) SKIP("model missing: " << onnx.string());
  TempDir dir("kirari-drba-fused-bench");
  // Like playback: the tables' choice or the deduced choice, without measurement; the dispatch profile in the
  // log. With and without cooperative matrices (--vk-no-matrix); with matrices, the playback recipe or block
  // 2 outside the strict gate (float16 sums allowed, like the tail of the native CUDA kernel); the image, or
  // the motion variant (the flow and the mask, the playback one when SPAN follows).
  const bool matrices = std::getenv("KIRARI_AB_M") != nullptr;
  const bool sums16 = false;
  const bool motion = GENERATE(true);
  if (!matrices && sums16) SKIP("float16 sums of block 2: with matrices only");
  const std::uint32_t trials = matrices ? 0U : kTrialVkNoMatrix;
  const bool profile = GENERATE(true);  // its timestamps take time: the pass is timed without them
  // The backend's log on the output: the dispatch profile goes there at unload.
  auto created = VulkanBackend::create(
      BackendInit{.cache_dir = dir.path() / "cache",
                  .log = [](BackendLogLevel, std::string_view line) { std::cout << line << '\n'; },
                  .trials = trials},
      {.autotune = true,
       .profile_dispatches = profile,
       .strict_precision = false,
       .drba_tail_strict = !sums16});
  if (!created) SKIP("no Vulkan: " << created.error().detail);
  std::unique_ptr<VulkanBackend> backend = std::move(*created);
  if (!backend->capabilities().drba_fused) SKIP("device without 16-bit storage");
  const Shape input_shape{.dims = {1, 7, kHeight, kWidth}};
  Progress progress;
  const auto manifest = onnx::derive_drba_fused(onnx, dir.path(), kHeight, kWidth);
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

  std::array<std::unique_ptr<TensorBuffer>, 2> pairs;
  for (int k = 0; k < 2; ++k) {
    pairs[static_cast<std::size_t>(k)] = rgb_tensor(*backend, kWidth, kHeight, TensorType::F16, 7);
    std::vector<kernels::PlaneF> planes;
    for (int c = 0; c < 7; ++c) {
      kernels::PlaneF plane(kWidth, kHeight, 0.0F);
      for (int y = 0; y < kHeight; ++y)
        for (int x = 0; x < kWidth; ++x)
          plane.at(x, y) = c == 6 ? 0.25F : static_cast<float>(((x + 3 * k + c) ^ y) & 255) / 255.0F;
      planes.push_back(std::move(plane));
    }
    write_tensor(*backend, pairs[static_cast<std::size_t>(k)]->tensor(),
                 planes_bytes(planes, TensorType::F16));
  }
  const std::array inputs{pairs[0]->tensor(), pairs[1]->tensor()};
  auto out = rgb_tensor(*backend, kWidth, kHeight, TensorType::F16, motion ? 4 : 3);
  auto mask = rgb_tensor(*backend, kWidth, kHeight, TensorType::F16, 1);
  std::vector<Tensor> outs{out->tensor()};
  if (motion) outs.push_back(mask->tensor());
  const auto timed = [&](bool times_only) {
    const auto drain = [&] { (void)read_tensor(*backend, out->tensor(), 2); };
    const auto pass = [&] {
      if (times_only) (*loaded)->next_times_only();
      REQUIRE(backend->enqueue(**loaded, inputs, outs));
    };
    REQUIRE(backend->enqueue(**loaded, inputs, outs));
    for (int i = 0; i < 12; ++i) pass();
    drain();
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < kPasses; ++i) pass();
    drain();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() /
           kPasses;
  };
  const double full = timed(false);
  const double times_only = timed(true);
  std::cout << std::format(
      "\n== Fused DistilDRBA v2 lite {}×{}, {}, {}, {}{}: {:.3f} ms per pass (new pair), {:.3f} ms at "
      "a single instant ==\n",
      kWidth, kHeight, matrices ? "matrices" : "without matrices", sums16 ? "block 2 in fp16 sums" : "read",
      motion ? "motion" : "frame", profile ? ", dispatch profile" : "", full, times_only);
  for (const GpuStageSummary& step : backend->kernels()->gpu_profile())
    if (step.name.starts_with("DistilDRBA, "))
      std::cout << std::format("{:<28} {:>7.3f} ms\n", step.name, step.median_ms);
  loaded->reset();  // the networks' profile is written to the log when they unload
}

}  // namespace kirari::gpu::vk::test
