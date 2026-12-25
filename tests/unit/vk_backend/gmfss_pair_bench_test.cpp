// Hidden bench of GMFSS's pair on the Vulkan backend at the size of a 1080p film (frames of 1088 × 1920, the
// fusion at half): the time of a pair in pieces (onnx/gmfss_pair_pieces.h) in steady state, with the dispatch
// profile of its networks, then without the matrix units; and the whole graph, which it replaces.
//   kirari_vk_backend_tests "[.gmfss_pair_bench]"
//   kirari_vk_backend_tests "[.gmfss_pair_bench_whole]"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <iostream>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "backend_rig.h"
#include "core/sha256.h"
#include "gpu/vulkan/backend/io/kernel_ops.h"
#include "gpu/vulkan/backend/io/kernel_ops_detail.h"
#include "gpu/vulkan/backend/net/build.h"
#include "gpu/vulkan/backend/nets/gmfss/flow_choice.h"
#include "gpu/vulkan/backend/nets/gmfss/flow_steps.h"
#include "gpu/vulkan/backend/nets/gmfss/flow_weights.h"
#include "gpu/vulkan/backend/nets/gmfss/gmflow_net.h"
#include "gpu/vulkan/backend/sched/stage_clock.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"
#include "lower/onnx_model.h"
#include "net_rig.h"
#include "onnx/gmflow_onnx_view.h"
#include "onnx/gmfss_pair_pieces.h"

namespace kirari::gpu::vk::test {
namespace {

namespace fs = std::filesystem;

constexpr int kH = 544;  // of the fusion
constexpr int kW = 960;

// The shape of an output of the pair, by its name (nets/gmfss/pair_engine.h).
Shape output_shape(const std::string& name) {
  const int level = name.ends_with("_2") ? 1 : name.ends_with("_3") ? 2 : 0;
  std::int64_t planes = 3;
  if (name.starts_with("feature")) planes = 64;
  if (name.starts_with("source")) planes = level == 1 ? 128 : 192;
  return {.dims = {1, planes, kH >> level, kW >> level}};
}

void bench(const fs::path& file, const char* what, bool profile, int pairs, std::uint32_t trials = 0) {
  const TempDir dir("kirari-gmfss-bench");
  const auto backend =
      make_backend(dir.path() / "cache", {.autotune = true, .profile_dispatches = profile}, trials);
  const auto sha = core::sha256_file(file);
  REQUIRE(sha);
  const Shape shape{.dims = {1, 6, 2 * kH, 2 * kW}};
  Progress progress;
  const Artifact artifact = require_value(backend->build(
      ModelSpec{.id = file.stem().string(), .onnx_path = file, .sha256 = *sha, .precision = TensorType::F16},
      ShapeSet{.min = shape, .opt = shape, .max = shape}, progress));
  std::unique_ptr<Engine> engine = require_value(backend->load(artifact));
  const auto input = require_value(backend->alloc_tensor(TensorType::F16, shape));
  std::vector<std::byte> frames = rgb_bytes(synthetic_rgb(2 * kW, 2 * kH, 1), TensorType::F16);
  const std::vector<std::byte> second = rgb_bytes(synthetic_rgb(2 * kW, 2 * kH, 2), TensorType::F16);
  frames.insert(frames.end(), second.begin(), second.end());
  write_tensor(*backend, input->tensor(), frames);
  std::vector<std::unique_ptr<TensorBuffer>> buffers;
  std::vector<Tensor> tensors;
  for (const std::string& name : engine->output_names()) {
    buffers.push_back(require_value(backend->alloc_tensor(TensorType::F16, output_shape(name))));
    tensors.push_back(buffers.back()->tensor());
  }
  const std::array inputs{input->tensor()};
  const auto run = [&](int count) {
    for (int i = 0; i < count; ++i) require_ok(backend->enqueue(*engine, inputs, tensors));
    require_ok(backend->context().wait_on_host(backend->queue().last(), std::chrono::minutes(5)));
  };
  run(3);
  const auto start = std::chrono::steady_clock::now();
  run(pairs);
  const double ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / pairs;
  std::cout << std::format("\n== GMFSS pair {}, {}×{}{}: {:.2f} ms ==\n", what, 2 * kW, 2 * kH,
                           profile ? ", dispatch profile" : "", ms);
  for (const GpuStageSummary& stage : backend->kernels()->gpu_profile())
    std::cout << std::format("  {:<40} {:8.3f} ms (median of {})\n", stage.name, stage.median_ms,
                             stage.count);
  engine.reset();  // the networks' profile is written to the log when they unload
}

fs::path pair_model() {
  return fs::path(KIRARI_GMFSS_MODEL_DIR) / "gmfss_fortuna_union_pair.onnx";
}

// Features without a pattern in the zones of a flow, the same each time.
class DrawnFeatures {
 public:
  DrawnFeatures(VkContext& context, MemoryAllocator& memory, const GmfssFlow& flow) {
    for (const BufferView* to : {&flow.features_quarter(), &flow.features_eighth()}) {
      std::vector<float> values(to->size / 2);
      std::mt19937 draw(1);
      for (float& v : values) v = std::uniform_real_distribution<float>(-1.0F, 1.0F)(draw);
      const std::vector<std::uint16_t> halves = gmflow::halves_of(values);
      Buffer from = require_value(Buffer::create(context, memory, to->size, MemoryUse::Device));
      require_ok(upload(context, memory, from, 0, std::as_bytes(std::span(halves))));
      drawn_.push_back({std::move(from), *to});
    }
  }

  Done record(const VkContext& context, Recorder& recorder) const {
    return recorder.commands([&](VkCommandBuffer cb) {
      for (const auto& [from, to] : drawn_) {
        const VkBufferCopy range{.srcOffset = 0, .dstOffset = to.offset, .size = to.size};
        context.fn().vkCmdCopyBuffer(cb, from.handle(), to.buffer, 1, &range);
      }
    });
  }

 private:
  std::vector<std::pair<Buffer, BufferView>> drawn_;
};

}  // namespace

TEST_CASE("GMFSS: time of the pair in pieces at 1080p", "[.gmfss_pair_bench]") {
  if (!fs::exists(pair_model())) SKIP("no GMFSS pair: " << pair_model().string());
  const TempDir dir("kirari-gmfss-pieces");
  const fs::path pair = dir.path() / "pair.onnx";
  fs::copy_file(pair_model(), pair);
  const fs::path manifest = require_value(onnx::derive_gmfss_pieces(pair, kH, kW));
  SECTION("as the card chooses") {
    bench(manifest, "in pieces", false, 20);
    bench(manifest, "in pieces", true, 10);
  }
  SECTION("no matrix unit") {
    bench(manifest, "in pieces, no matrix unit", false, 8, kTrialVkNoMatrix);
  }
}

TEST_CASE("GMFSS: time of GMFlow's kernels at 1080p", "[.gmfss_flow_bench]") {
  if (!fs::exists(pair_model())) SKIP("no GMFSS pair: " << pair_model().string());
  const std::vector<std::byte> bytes = require_value(net::read_file(pair_model()));
  const auto model = require_value(lower::onnx::read_onnx(bytes));
  const GmflowNet weights = require_value(read_gmflow(onnx::OnnxView(model)));
  const TempDir dir("kirari-gmflow-bench");
  const auto backend = make_backend(dir.path() / "cache");
  StageClock* clock = static_cast<VulkanKernelOps&>(*backend->kernels()).clock();
  if (clock == nullptr) SKIP("no timestamps on the compute queue");
  const std::unique_ptr<PipelineCache> pipelines = require_value(PipelineCache::create(backend->context()));
  std::vector<std::unique_ptr<GmfssFlow>> flows;
  for (const bool matrices : {false, true}) {
    if (matrices && !backend->profile().matrix_lanes) continue;
    flows.push_back(require_value(GmfssFlow::create(backend->context(), backend->memory(), weights, kH, kW,
                                                    {.mask = true, .metric = true},
                                                    matrices ? &backend->profile() : nullptr)));
  }
  std::vector<std::unique_ptr<TensorBuffer>> buffers;
  const auto view = [&](const std::string& name) {
    const Shape shape = output_shape(name);
    buffers.push_back(require_value(backend->alloc_tensor(TensorType::F16, shape)));
    const Tensor& t = buffers.back()->tensor();
    return BufferView{.buffer = detail::to_buffer(t.handle),
                      .offset = t.offset,
                      .size = static_cast<VkDeviceSize>(2 * shape.dims[1] * shape.dims[2] * shape.dims[3])};
  };
  GmfssFlow::Tensors tensors{.halves = {view("half0"), view("half1")}, .motions = {}};
  for (int side = 0; side < 2; ++side)
    for (int level = 1; level <= 3; ++level)
      tensors.motions[static_cast<std::size_t>(side)][static_cast<std::size_t>(level - 1)] =
          view(std::format("motion{}_{}", side, level));
  std::vector<std::pair<std::string, std::unique_ptr<Recording>>> steps;
  const auto record = [&](const std::string& name, const auto& write) {
    Recorder recorder = require_value(Recorder::begin(backend->context(), backend->memory()));
    require_ok(write(recorder));
    steps.emplace_back(name, require_value(recorder.finish()));
  };
  for (std::size_t f = 0; f < flows.size(); ++f) {
    for (std::size_t part = 0; part < GmfssFlow::kFlowParts; ++part)
      record(std::format("flow{}, part {}", f == 0 ? "" : " on matrix units", part),
             [&](Recorder& r) { return flows[f]->record_flow(r, *pipelines, part); });
  }
  const GmfssFlow& flow = *flows.front();
  record("motion", [&](Recorder& r) { return flow.record_motion(r, *pipelines, tensors); });
  record("metric", [&](Recorder& r) { return flow.record_metric(r, *pipelines, tensors); });
  for (int pass = 0; pass < 12; ++pass) {
    for (const auto& [name, recording] : steps) {
      const StageClock::Scope timed(clock, name);
      require_ok(backend->queue().submit(*recording));
    }
    require_ok(backend->context().wait_on_host(backend->queue().last(), std::chrono::minutes(5)));
  }
  for (const GpuStageSummary& stage : backend->kernels()->gpu_profile())
    std::cout << std::format("  {:<40} {:8.3f} ms (median of {})\n", stage.name, stage.median_ms,
                             stage.count);
}

// A card whose matrix products go wrong once in a while makes another image from one time to the next.
TEST_CASE("GMFSS: GMFlow gives the same bits each time at 1080p", "[.gmfss_flow_repeat]") {
  if (!fs::exists(pair_model())) SKIP("no GMFSS pair: " << pair_model().string());
  const std::vector<std::byte> bytes = require_value(net::read_file(pair_model()));
  const auto model = require_value(lower::onnx::read_onnx(bytes));
  const GmflowNet weights = require_value(read_gmflow(onnx::OnnxView(model)));
  const TempDir dir("kirari-gmflow-repeat");
  const auto backend = make_backend(dir.path() / "cache");
  VkContext& context = backend->context();
  const std::unique_ptr<PipelineCache> pipelines = require_value(PipelineCache::create(context));
  if (!backend->profile().matrix_lanes) SKIP("no matrix kernels on this card");
  const Agreement agreement =
      require_value(matrix_units_agree(context, backend->memory(), *pipelines, backend->profile(), weights));
  std::cout << std::format(
      "  against the kernels of every card: tokens {:.1f} dB at an eighth, {:.1f} dB at a quarter, "
      "flow {:.1f} dB\n",
      agreement.tokens[kEighth], agreement.tokens[kQuarter], agreement.flow);
  const std::unique_ptr<GmfssFlow> flow =
      require_value(GmfssFlow::create(context, backend->memory(), weights, kH, kW, {}, &backend->profile()));
  const DrawnFeatures features(context, backend->memory(), *flow);
  const BufferView& left = flow->mask_input();
  const Buffer result =
      require_value(Buffer::create(context, backend->memory(), left.size, MemoryUse::Readback));
  std::vector<std::unique_ptr<Recording>> steps;
  const auto record = [&](const auto& write) {
    Recorder recorder = require_value(Recorder::begin(context, backend->memory()));
    require_ok(write(recorder));
    steps.push_back(require_value(recorder.finish()));
  };
  record([&](Recorder& r) { return features.record(context, r); });
  for (std::size_t part = 0; part < GmfssFlow::kFlowParts; ++part)
    record([&](Recorder& r) { return flow->record_flow(r, *pipelines, part); });
  record([&](Recorder& r) {
    return r.commands([&](VkCommandBuffer cb) {
      const VkBufferCopy range{.srcOffset = left.offset, .dstOffset = 0, .size = left.size};
      context.fn().vkCmdCopyBuffer(cb, left.buffer, result.handle(), 1, &range);
    });
  });
  const std::span<const std::byte> made(result.mapped(), result.size());
  std::vector<std::byte> first;
  int wrong = 0;
  for (int time = 0; time < 20; ++time) {
    for (const auto& step : steps) require_ok(backend->queue().submit(*step));
    require_ok(context.wait_on_host(backend->queue().last(), std::chrono::minutes(5)));
    if (time == 0) first.assign(made.begin(), made.end());
    if (!std::ranges::equal(made, first)) ++wrong;
  }
  CHECK(wrong == 0);
}

TEST_CASE("GMFSS: time of the whole pair at 1080p", "[.gmfss_pair_bench_whole]") {
  if (!fs::exists(pair_model())) SKIP("no GMFSS pair: " << pair_model().string());
  SECTION("as the card chooses") {
    bench(pair_model(), "whole", false, 5);
  }
  SECTION("no matrix unit") {
    bench(pair_model(), "whole, no matrix unit", false, 3, kTrialVkNoMatrix);
  }
}

}  // namespace kirari::gpu::vk::test
