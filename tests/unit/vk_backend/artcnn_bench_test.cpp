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
constexpr double kMeasureMs = 200.0;

// One of the two, ready to play the same frame again.
struct Contender {
  std::unique_ptr<VulkanBackend> backend;
  std::unique_ptr<Engine> engine;
  std::unique_ptr<TensorBuffer> source, enlarged;
  bool by_kernel = false;
  int passes = 4;
  std::vector<double> ms;

  // The mean time of a pass, the queue drained before and after.
  double measure() const {
    const std::array in{source->tensor()};
    std::array out{enlarged->tensor()};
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

#include <cstdlib>
#include "gpu/vulkan/compute/recording.h"
#include "gpu/vulkan/backend/nets/artcnn/race.h"
#include "core/binary_file.h"
namespace kirari::gpu::vk::test {
TEST_CASE("lab held", "[.lab_held]") {
  NetRig rig = make_net_rig();
  DeviceProfile profile; profile.target = rig.target; profile.target.resident = true; profile.target.nvidia_tiles = true;
  profile.target.compute_units = 40;
  for (const std::uint32_t channels : {16U, 32U}) {
    const auto bytes = core::read_binary_file(fs::path(KIRARI_ARTCNN_MODEL_DIR) / std::format("2x_ArtCNN_C4F{}_rgb_fp16.onnx", channels), std::uintmax_t{1} << 20U);
    const onnx::ArtcnnNative net = require_value(onnx::artcnn_native(*bytes));
    for (auto& f : artcnn::forms(channels, {1080, 1920}, profile, false)) {
      if (!f.held) continue;
      const auto run = [&](const artcnn::Form& form, const char* m, std::uint32_t cut) {
        setenv("KB_MASK", m, 1);
        const auto engine = require_value(ArtcnnEngine::create(*rig.context, *rig.memory, *rig.pipelines, net, form, {1080, 1920}, cut));
        const Buffer in = require_value(Buffer::create(*rig.context, *rig.memory, 1080 * 1920 * 6, MemoryUse::Device));
        const Buffer out = require_value(Buffer::create(*rig.context, *rig.memory, 1080 * 1920 * 24, MemoryUse::Device));
        const auto rec = require_value(engine->record(in.view(), out.view()));
        std::array<Recording*, 1> all{rec.get()};
        (void)vk::race(*rig.context, all, {});
        const auto times = vk::race(*rig.context, all, {});
        std::cout << std::format("C{} mask {} across {} rows {} band {} step {} words {} cut {}: {:.3f}\n", channels, m, form.held->across, form.held->kb_rows, form.held->band, form.held->step, form.held->words, cut, (*times)[0]);
      };
      for (const char* rows : {"72", "136", "270"}) { setenv("KB_FIXED", "1", 1); setenv("KB_ROWS", rows, 1); std::cout << "fixed " << rows << " "; run(f, "1", 216); unsetenv("KB_FIXED"); }
      for (const std::uint32_t across : {8U, 16U, 24U})
        for (const std::uint32_t rows : {72U, 136U, 270U}) {
          artcnn::Form form = f; form.held->across = across; form.held->kb_rows = rows;
          run(form, "1", 216);
        }
      for (const auto& [band, step, words] : std::vector<std::array<std::uint32_t, 3>>{{14, 4, 4}, {14, 2, 4}, {14, 4, 2}, {14, 2, 2}, {30, 2, 2}, {22, 4, 4}}) {
        artcnn::Form form = f; form.held->band = band; form.held->step = step; form.held->words = words;
        if (form.lanes() > 1024 || form.shared_bytes() > 48000) continue;
        for (const std::uint32_t cut : {216U, 128U, 84U}) run(form, "4", cut);
      }
    }
  }
}
}
