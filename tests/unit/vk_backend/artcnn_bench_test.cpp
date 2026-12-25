// Hidden bench of ArtCNN at 1920 × 1080: the time of a frame by its kernel and by the graph, in turn, so that
// the clock of the card weighs on both; without cooperative matrices, then with them.
//   kirari_vk_backend_tests "[.artcnn_bench]"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <format>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "backend_rig.h"
#include "core/sha256.h"
#include "gpu/vulkan/backend/nets/artcnn/engine.h"
#include "net_rig.h"

namespace kirari::gpu::vk::test {
namespace {

namespace fs = std::filesystem;
constexpr int kHeight = 1080;
constexpr int kWidth = 1920;
constexpr int kRounds = 10;
// Short measures, with rests: a card that reaches its power limit lowers its clock. Held at 900 MHz, a T4
// fell to 360 to 885 MHz with measures of 200 ms one after the other.
constexpr double kMeasureMs = 40.0;
constexpr std::chrono::milliseconds kRest{160};

// One of the two, ready to play the same frame again.
struct Contender {
  std::unique_ptr<VulkanBackend> backend;
  std::unique_ptr<Engine> engine;
  std::unique_ptr<TensorBuffer> source, enlarged;
  bool by_kernel = false;
  int passes = 4;
  std::vector<double> ms;

  // The mean time of a pass after a rest, the queue drained before and after.
  double measure() const {
    const std::array in{source->tensor()};
    std::array out{enlarged->tensor()};
    std::this_thread::sleep_for(kRest);
    (void)read_tensor(*backend, enlarged->tensor(), 2);
    const auto start = std::chrono::steady_clock::now();
    for (int k = 0; k < passes; ++k) require_ok(backend->enqueue(*engine, in, out));
    (void)read_tensor(*backend, enlarged->tensor(), 2);
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() /
           passes;
  }
  std::string summary() {
    std::ranges::sort(ms);
    return std::format("{:.3f} ms ({:.3f} to {:.3f})", ms[ms.size() / 2], ms.front(), ms.back());
  }
};

Contender contender(const fs::path& cache, const std::string& id, ArtcnnBy by, bool matrices) {
  Contender made;
  made.backend = make_backend(cache, {.autotune = true, .artcnn = by}, matrices ? 0U : kTrialVkNoMatrix);
  const fs::path file = fs::path(KIRARI_ARTCNN_MODEL_DIR) / (id + ".onnx");
  const Shape frame{.dims = {1, 3, kHeight, kWidth}};
  Progress progress;
  const Artifact artifact =
      require_value(made.backend->build({.id = id,
                                         .onnx_path = file,
                                         .sha256 = require_value(core::sha256_file_known(file)),
                                         .precision = TensorType::F16},
                                        {.min = frame, .opt = frame, .max = frame}, progress));
  made.by_kernel = artcnn_artifact_key_parse(artifact.cache_key).has_value();
  made.engine = require_value(made.backend->load(artifact));
  made.source = rgb_tensor(*made.backend, kWidth, kHeight, TensorType::F16);
  made.enlarged = rgb_tensor(*made.backend, 2 * kWidth, 2 * kHeight, TensorType::F16);
  write_tensor(*made.backend, made.source->tensor(),
               rgb_bytes(synthetic_rgb(kWidth, kHeight, 1), TensorType::F16));
  made.passes = std::clamp(static_cast<int>(kMeasureMs / made.measure()), 1, 256);
  return made;
}

}  // namespace

TEST_CASE("ArtCNN: time of a frame at 1920 × 1080, by its kernel and by the graph", "[.artcnn_bench]") {
  const int channels = GENERATE(16, 32);
  const bool matrices = GENERATE(false, true);
  const TempDir dir("artcnn-bench");
  const std::string id = std::format("2x_ArtCNN_C4F{}_rgb_fp16", channels);
  Contender kernel = contender(dir.path() / "kernel", id, ArtcnnBy::Kernel, matrices);
  Contender graph = contender(dir.path() / "graph", id, ArtcnnBy::Graph, matrices);
  if (!kernel.by_kernel) SKIP("no kernel for this card");
  for (int round = 0; round < kRounds; ++round) {
    Contender& first = round % 2 == 0 ? kernel : graph;
    Contender& second = round % 2 == 0 ? graph : kernel;
    first.ms.push_back(first.measure());
    second.ms.push_back(second.measure());
  }
  std::cout << std::format(
      "\n== ArtCNN, {} channels, {} × {}, {} cooperative matrices: kernel {}, graph {} ==\n", channels,
      kWidth, kHeight, matrices ? "with" : "without", kernel.summary(), graph.summary());
}

}  // namespace kirari::gpu::vk::test
