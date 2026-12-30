// Hidden benches of GMFSS on the Vulkan backend, for a film of 1080 lines (frames of 1088 × 1920, the fusion
// at half), then of 720 and 540: the time of a pair, then of an image that the fusion creates, in steady
// state, where a pair follows the last one and shares an image with it. Both graphs in pieces
// (onnx/gmfss_pieces.h), with the dispatch profile of their networks, then without the matrix units; and the
// whole graphs, which the pieces replace.
//   kirari_vk_backend_tests "[.gmfss_pair_bench]" -c "NeuFlow v2" -c "1080 lines" -c "as the card chooses"
//   kirari_vk_backend_tests "[.gmfss_pair_bench_whole]"
//   kirari_vk_backend_tests "[.gmfss_fusion_bench]" -c "AnimeRun" -c "540 lines" -c "no matrix unit"
//   kirari_vk_backend_tests "[.gmfss_fusion_bench_whole]"
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators_range.hpp>

#include "backend_rig.h"
#include "core/file_sync.h"
#include "core/sha256.h"
#include "gmfss_rig.h"
#include "gpu/vulkan/backend/io/kernel_ops.h"
#include "gpu/vulkan/backend/io/kernel_ops_detail.h"
#include "gpu/vulkan/backend/net/build.h"
#include "gpu/vulkan/backend/nets/gmfss/chain.h"
#include "gpu/vulkan/backend/nets/gmfss/flow_choice.h"
#include "gpu/vulkan/backend/nets/gmfss/flow_steps.h"
#include "gpu/vulkan/backend/nets/gmfss/flow_weights.h"
#include "gpu/vulkan/backend/nets/gmfss/gmflow_net.h"
#include "gpu/vulkan/backend/nets/gmfss/splats.h"
#include "gpu/vulkan/backend/sched/stage_clock.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"
#include "kernels/ref/half.h"
#include "kernels/spec/gmfss.h"
#include "lower/onnx_model.h"
#include "net_rig.h"
#include "onnx/gmflow_onnx_view.h"
#include "onnx/gmfss_fusion_pieces.h"
#include "onnx/gmfss_pair_pieces.h"
#include "onnx/onnx_dims.h"

namespace kirari::gpu::vk::test {
namespace {

namespace fs = std::filesystem;

// A film, and the size of its fusion.
struct Film {
  const char* name;
  int h, w;
};
constexpr Film kFull{.name = "1080 lines", .h = 544, .w = 960};
constexpr std::array kFilms{kFull, Film{.name = "720 lines", .h = 384, .w = 640},
                            Film{.name = "540 lines", .h = 288, .w = 480}};

// The shape of what the pair leaves to the fusion, by its name, and of the whole fusion's inputs.
Shape shape_of(const std::string& name, const Film& film) {
  if (name == "time") return {.dims = {1, 1, 1, 1}};
  Shape shape = gmfss_shape_of(name, film.h, film.w);
  if (name.starts_with("warped")) shape.dims[1] = kernels::gmfss_warped_channels(gmfss_level_of(name) + 1);
  return shape;
}

// An engine as the player loads it, with the tensors given to it by name.
class Played {
 public:
  Played(const fs::path& cache, const fs::path& file, const Film& film, const Shape& shape, bool profile,
         std::uint32_t trials)
      : backend_(make_backend(cache, {.autotune = true, .profile_dispatches = profile}, trials)),
        film_(film),
        profile_(profile) {
    const auto sha = core::sha256_file(file);
    REQUIRE(sha);
    Progress progress;
    const Artifact artifact = require_value(backend_->build(
        ModelSpec{
            .id = file.stem().string(), .onnx_path = file, .sha256 = *sha, .precision = TensorType::F16},
        ShapeSet{.min = shape, .opt = shape, .max = shape}, progress));
    engine_ = require_value(backend_->load(artifact));
  }

  VulkanBackend& backend() { return *backend_; }
  Engine& engine() { return *engine_; }
  const Tensor& tensor(const std::string& name, const Shape& shape) {
    const auto [at, added] = tensors_.try_emplace(name);
    if (added) at->second = require_value(backend_->alloc_tensor(TensorType::F16, shape));
    return at->second->tensor();
  }
  std::vector<Tensor> tensors(std::span<const std::string> names) {
    std::vector<Tensor> out;
    for (const std::string& name : names) out.push_back(tensor(name, shape_of(name, film_)));
    return out;
  }

  // A turn in steady state, which it writes with the profile of its steps.
  template <class Turn>
  void time(const char* what, int turns, const Turn& turn) {
    const auto run = [&](int count) {
      for (int i = 0; i < count; ++i) turn();
      require_ok(backend_->context().wait_on_host(backend_->queue().last(), std::chrono::minutes(5)));
    };
    // Every set of tensors of a pair, and the second that a Radeon card takes to reach its clock.
    const auto warm = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    do run(6);
    while (std::chrono::steady_clock::now() < warm);
    const auto start = std::chrono::steady_clock::now();
    run(turns);
    const std::chrono::duration<double, std::milli> took = std::chrono::steady_clock::now() - start;
    std::cout << std::format("\n== GMFSS {}, {}, {}×{}{}: {:.2f} ms ==\n", what, film_.name, 2 * film_.w,
                             2 * film_.h, profile_ ? ", dispatch profile" : "", took.count() / turns);
    for (const GpuStageSummary& stage : backend_->kernels()->gpu_profile())
      std::cout << std::format("  {:<40} {:8.3f} ms (median of {})\n", stage.name, stage.median_ms,
                               stage.count);
    engine_.reset();  // the networks' profile is written to the log when they unload
  }

 private:
  std::unique_ptr<VulkanBackend> backend_;
  std::unique_ptr<Engine> engine_;
  std::map<std::string, std::unique_ptr<TensorBuffer>> tensors_;
  Film film_;
  bool profile_;
};

void bench_pair(const fs::path& cache, const fs::path& file, const Film& film, const char* what, bool profile,
                int pairs, std::uint32_t trials = 0) {
  const int h = 2 * film.h, w = 2 * film.w;
  const Shape shape{.dims = {1, 6, h, w}};
  Played played(cache, file, film, shape, profile, trials);
  std::vector<std::byte> frames = rgb_bytes(synthetic_rgb(w, h, 1), TensorType::F16);
  const std::vector<std::byte> second = rgb_bytes(synthetic_rgb(w, h, 2), TensorType::F16);
  frames.insert(frames.end(), second.begin(), second.end());
  const std::array inputs{played.tensor("frames", shape)};
  write_tensor(played.backend(), inputs[0], frames);
  // As the stage binds them (upscale_gmfss.cpp): two sets in turn, and the features in three banks, where a
  // pair finds those of the image that it shares with the one before.
  std::array<std::vector<Tensor>, 6> outputs;
  for (std::size_t pair = 0; pair < outputs.size(); ++pair) {
    for (const std::string& name : played.engine().output_names()) {
      const std::size_t side = name.contains("0_") ? 0 : 1;
      const std::string tensor =
          gmfss_features(name) ? std::format("level {}, bank {}", gmfss_level_of(name), (pair + side) % 3)
                               : std::format("{}, set {}", name, pair % 2);
      outputs[pair].push_back(played.tensor(tensor, shape_of(name, film)));
    }
  }
  std::size_t pair = 0;
  played.time(what, pairs, [&] {
    static_cast<void>(played.engine().next_gmfss_pair(pair > 0));
    require_ok(played.backend().enqueue(played.engine(), inputs, outputs[pair % outputs.size()]));
    ++pair;
  });
}

// What the pair could have left: images and features drawn, and a motion that turns around the middle, by
// sixteen pixels of the fusion at most.
std::vector<std::byte> drawn(const std::string& name, const Shape& shape) {
  const std::int64_t planes = shape.dims[1], height = shape.dims[2], width = shape.dims[3];
  std::vector<float> values(static_cast<std::size_t>(planes * height * width));
  std::mt19937 draw(static_cast<std::uint32_t>(std::hash<std::string>{}(name)));
  std::uniform_real_distribution<float> any(0.0F, 1.0F);
  for (float& v : values) v = any(draw);
  if (name.starts_with("motion")) {
    const float reach = 32.0F / static_cast<float>(width << gmfss_level_of(name));
    for (std::int64_t y = 0, i = 0; y < height; ++y)
      for (std::int64_t x = 0; x < width; ++x, ++i) {
        values[static_cast<std::size_t>(i)] = reach * static_cast<float>(height / 2 - y);
        values[static_cast<std::size_t>(height * width + i)] = reach * static_cast<float>(x - width / 2);
      }
  }
  const std::vector<std::uint16_t> halves = gmflow::halves_of(values);
  const std::span<const std::byte> bytes = std::as_bytes(std::span(halves));
  return {bytes.begin(), bytes.end()};
}

void bench_fusion(const fs::path& cache, const fs::path& file, const Film& film, const char* what,
                  bool profile, int created, std::uint32_t trials = 0) {
  Played played(cache, file, film, {.dims = {1, 3, film.h, film.w}}, profile, trials);
  VulkanBackend& backend = played.backend();
  const std::vector<Tensor> inputs = played.tensors(played.engine().input_names());
  std::vector outputs{played.tensor("image", {.dims = {1, 3, 2 * film.h, 2 * film.w}})};
  const auto given = [&](const std::string& name) {
    const Shape shape = shape_of(name, film);
    const Tensor& tensor = played.tensor(name, shape);
    write_tensor(backend, tensor, drawn(name, shape));
    return tensor;
  };
  // The splats of the whole graph, whose outputs it reads.
  std::vector<KernelOps::SplatJob> jobs;
  for (int side = 0; side < 2; ++side) {
    const float s = kernels::gmfss_side_time(side, 0.5F);
    const Tensor image = given(std::format("half{}", side));
    for (int level = 1; level <= kernels::kGmfssLevels; ++level) {
      const std::string moved = std::format("warped{}_{}", side, level);
      const Tensor source = given(std::format("{}{}_{}", level == 1 ? "feature" : "source", side, level));
      const Tensor motion = given(std::format("motion{}_{}", side, level));
      const Tensor out = played.tensor(moved, shape_of(moved, film));
      const std::int64_t images = level == 1 ? kernels::kGmfssImagePlanes : 0;
      if (images > 0)
        jobs.push_back({.source = image, .motion = motion, .s = s, .out = channel_slice(out, 0, images)});
      jobs.push_back({.source = source,
                      .motion = motion,
                      .s = s,
                      .out = channel_slice(out, images, source.shape.dims[1])});
    }
  }
  played.time(what, created, [&] {
    if (!played.engine().next_instant(0.5F))
      require_ok(
          backend.kernels()->soft_splat_fill(jobs, played.tensor("time", shape_of("time", film)), 0.5F));
    require_ok(backend.enqueue(played.engine(), inputs, outputs));
  });
}

fs::path pair_model() {
  return fs::path(KIRARI_GMFSS_MODEL_DIR) / "gmfss_fortuna_union_pair.onnx";
}
fs::path fusion_model() {
  return fs::path(KIRARI_GMFSS_MODEL_DIR) / "gmfss_fortuna_union_fusion.onnx";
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

TEST_CASE("GMFSS: time of the pair in pieces", "[.gmfss_pair_bench]") {
  const GmfssGraphs graphs = GENERATE(from_range(kGmfssGraphs));
  if (!fs::exists(graphs.pair())) SKIP("no GMFSS pair: " << graphs.pair().string());
  DYNAMIC_SECTION(graphs.name) {
    for (const Film& film : kFilms) {
      DYNAMIC_SECTION(film.name) {
        const TempDir dir("kirari-gmfss-pieces");
        const fs::path pair = dir.path() / "pair.onnx";
        fs::copy_file(graphs.pair(), pair);
        const fs::path manifest = require_value(graphs.cut_pair(pair, film.h, film.w));
        const fs::path cache = dir.path() / "cache";
        const std::string what = std::format("pair in pieces, {}", graphs.name);
        SECTION("as the card chooses") {
          // The first one also writes what it builds.
          bench_pair(cache, manifest, film, what.c_str(), true, 10);
          bench_pair(cache, manifest, film, what.c_str(), false, 20);
        }
        SECTION("no matrix unit") {
          bench_pair(cache, manifest, film, (what + ", no matrix unit").c_str(), false, 8, kTrialVkNoMatrix);
        }
      }
    }
  }
}

TEST_CASE("GMFSS: time of a created image in pieces", "[.gmfss_fusion_bench]") {
  const GmfssGraphs graphs = GENERATE(from_range(kGmfssGraphs));
  if (!fs::exists(graphs.fusion())) SKIP("no GMFSS fusion: " << graphs.fusion().string());
  DYNAMIC_SECTION(graphs.name) {
    for (const Film& film : kFilms) {
      DYNAMIC_SECTION(film.name) {
        const TempDir dir("kirari-gmfss-pieces");
        const fs::path fusion = dir.path() / "fusion.onnx";
        fs::copy_file(graphs.fusion(), fusion);
        const fs::path manifest = require_value(onnx::derive_gmfss_fusion_pieces(fusion, film.h, film.w));
        const fs::path cache = dir.path() / "cache";
        const std::string what = std::format("image in pieces, {}", graphs.name);
        SECTION("as the card chooses") {
          // The first one also writes what it builds.
          bench_fusion(cache, manifest, film, what.c_str(), true, 20);
          bench_fusion(cache, manifest, film, what.c_str(), false, 40);
        }
        SECTION("no matrix unit") {
          bench_fusion(cache, manifest, film, (what + ", no matrix unit").c_str(), false, 8,
                       kTrialVkNoMatrix);
        }
      }
    }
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
  // The kernels of every card, those by columns, then those by lanes.
  std::vector<std::pair<std::string, std::unique_ptr<GmfssFlow>>> flows;
  const auto add = [&](const std::string& name, const DeviceProfile* profile) {
    flows.emplace_back(
        name, require_value(GmfssFlow::create(backend->context(), backend->memory(), weights, kFull.h,
                                              kFull.w, {.mask = true, .metric = true}, profile)));
  };
  add("flow", nullptr);
  DeviceProfile columns = backend->profile();
  if (columns.matrix_lanes) columns.matrix_columns = MatrixColumns::Stored;
  columns.matrix_lanes = false;
  if (columns.matrix_bytes) add("flow by columns, keys in 8 bits", &columns);
  columns.matrix_bytes = false;
  if (columns.matrix_columns == MatrixColumns::Held) add("flow by columns", &columns);
  if (columns.matrix_columns != MatrixColumns::None) {
    columns.matrix_columns = MatrixColumns::Stored;
    add("flow by stored columns", &columns);
  }
  if (backend->profile().matrix_lanes) add("flow by lanes", &backend->profile());
  std::vector<std::unique_ptr<TensorBuffer>> buffers;
  const auto view = [&](const std::string& name) {
    const Shape shape = shape_of(name, kFull);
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
  for (const auto& [name, made] : flows) {
    for (std::size_t part = 0; part < GmfssFlow::kFlowParts; ++part)
      record(std::format("{}, part {}", name, part),
             [&](Recorder& r) { return made->record_flow(r, *pipelines, part); });
  }
  const GmfssFlow& flow = *flows.front().second;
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

// LAB: the peak of the units, from registers.
TEST_CASE("Vulkan: peak of the matrix units", "[.peak_bench]") {
  const TempDir dir("kirari-peak-bench");
  const auto backend = make_backend(dir.path() / "cache");
  StageClock* clock = static_cast<VulkanKernelOps&>(*backend->kernels()).clock();
  if (clock == nullptr) SKIP("no timestamps on the compute queue");
  const auto pipelines = require_value(PipelineCache::create(backend->context()));
  const auto data = require_value(backend->alloc_tensor(TensorType::F32, {.dims = {1, 1, 16, 64}}));
  const std::vector<float> values(1024, 0.001F);
  write_tensor(*backend, data->tensor(), std::as_bytes(std::span(values)));
  const BufferView view{
      .buffer = detail::to_buffer(data->tensor().handle), .offset = data->tensor().offset, .size = 4096};
  struct Push {
    VkDeviceAddress data;
    std::uint32_t turns, none;
  };
  const Push push{.data = address_of(backend->context(), view), .turns = 400, .none = 0};
  std::vector<std::pair<std::string, std::unique_ptr<Recording>>> steps;
  for (const auto& [name, mode] : {std::pair{"f16 products, f16 sums", 0U},
                                   std::pair{"f16 products, f32 sums", 1U}, std::pair{"i8 products", 2U},
                                   std::pair{"f16 packed fma", 3U}, std::pair{"f16 products in a row", 4U}}) {
    Recorder recorder = require_value(Recorder::begin(backend->context(), backend->memory()));
    require_ok(gmflow::Chain(recorder, *pipelines)
                   .reach("lab_peak", std::array<std::uint32_t, 1>{mode},
                          Reached{.reads = {}, .writes = std::span(&view, 1)}, push, {1024, 1, 1})
                   .done());
    steps.emplace_back(name, require_value(recorder.finish()));
  }
  const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(4);
  while (std::chrono::steady_clock::now() < until) {
    for (int i = 0; i < 4; ++i)
      for (const auto& [name, recording] : steps) {
        const StageClock::Scope timed(clock, name);
        require_ok(backend->queue().submit(*recording));
      }
    require_ok(backend->context().wait_on_host(backend->queue().last(), std::chrono::minutes(5)));
  }
  // 256 products, or 256 instructions, are 16 turns of the clock each at the announced peak, or one.
  for (const GpuStageSummary& stage : backend->kernels()->gpu_profile())
    std::cout << std::format("  peak {:<26} {:8.3f} ms (median of {})\n", stage.name, stage.median_ms,
                             stage.count);
}

// LAB: the splats part by part at 720 lines, a slow pan with a little zoom.
TEST_CASE("GMFSS: time of the splats", "[.gmfss_splats_bench]") {
  const TempDir dir("kirari-splats-bench");
  const auto backend = make_backend(dir.path() / "cache");
  StageClock* clock = static_cast<VulkanKernelOps&>(*backend->kernels()).clock();
  if (clock == nullptr) SKIP("no timestamps on the compute queue");
  const auto pipelines = require_value(PipelineCache::create(backend->context()));
  const Film film = kFilms[1];
  std::vector<std::unique_ptr<TensorBuffer>> buffers;
  const auto view = [&](int channels, int level, bool motion) {
    const int h = film.h >> level, w = film.w >> level;
    const Shape shape{.dims = {1, channels, h, w}};
    buffers.push_back(require_value(backend->alloc_tensor(TensorType::F16, shape)));
    const Tensor& t = buffers.back()->tensor();
    std::vector<std::uint16_t> values(static_cast<std::size_t>(channels * h * w));
    for (std::size_t i = 0; i < values.size(); ++i) {
      const auto x = static_cast<float>(i % static_cast<std::size_t>(w)),
                 at = static_cast<float>(i / static_cast<std::size_t>(h * w));
      const float v = !motion     ? static_cast<float>(i % 97) / 97.F
                      : at == 0.F ? 9.3F / static_cast<float>(1 << level) + 0.02F * x
                      : at == 1.F ? 2.7F
                                  : -0.5F;
      values[i] = kernels::ref::float_to_half(v);
    }
    write_tensor(*backend, t, std::as_bytes(std::span(values)));
    return BufferView{.buffer = detail::to_buffer(t.handle),
                      .offset = t.offset,
                      .size = static_cast<VkDeviceSize>(2 * values.size())};
  };
  const auto splats =
      require_value(GmfssSplats::create(backend->context(), backend->memory(), film.h, film.w, true));
  std::array<GmfssSplats::Side, 2> sides;
  for (auto& side : sides) {
    side.image = view(3, 0, false);
    for (int level = 0; level < 3; ++level) {
      side.features[static_cast<std::size_t>(level)] =
          view(level == 0 ? kernels::kGmfssFeaturePlanes : kernels::gmfss_warped_channels(level + 1), level,
               false);
      side.motions[static_cast<std::size_t>(level)] = view(3, level, true);
    }
  }
  std::vector<std::pair<std::string, std::unique_ptr<Recording>>> steps;
  const auto record = [&](const std::string& name, const auto& write) {
    Recorder recorder = require_value(Recorder::begin(backend->context(), backend->memory()));
    require_ok(write(recorder));
    steps.emplace_back(name, require_value(recorder.finish()));
  };
  record("instant", [&](Recorder& r) {
    return splats->record_instant(r, *pipelines,
                                  require_value(r.parameter(std::bit_cast<std::uint32_t>(0.4F))));
  });
  const auto some = [&](const std::string& name, std::size_t first, std::size_t last) {
    record(name, [&](Recorder& r) {
      auto pieces = splats->pieces(*pipelines, sides);
      last = std::min(last, pieces.size());
      r.beside({pieces.begin() + static_cast<std::ptrdiff_t>(first),
                pieces.begin() + static_cast<std::ptrdiff_t>(last)});
      return r.settle();
    });
  };
  some("index", 0, 7);
  some("features", 7, 100);
  record("images", [&](Recorder& r) { return splats->record_images(r, *pipelines, sides); });
  const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(3);
  while (std::chrono::steady_clock::now() < until) {
    for (int i = 0; i < 20; ++i)
      for (const auto& [name, recording] : steps) {
        const StageClock::Scope timed(clock, name);
        require_ok(backend->queue().submit(*recording));
      }
    require_ok(backend->context().wait_on_host(backend->queue().last(), std::chrono::minutes(5)));
  }
  for (const GpuStageSummary& stage : backend->kernels()->gpu_profile())
    std::cout << std::format("  splats {:<20} {:8.3f} ms (median of {})\n", stage.name, stage.median_ms,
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
  if (!backend->profile().matrix_lanes && backend->profile().matrix_columns == MatrixColumns::None)
    SKIP("no matrix kernels on this card");
  const Agreement agreement =
      require_value(matrix_units_agree(context, backend->memory(), *pipelines, backend->profile(), weights));
  std::cout << std::format(
      "  against the kernels of every card: tokens {:.1f} dB at an eighth, {:.1f} dB at a quarter, "
      "flow {:.1f} dB, near each token {:.1f} dB\n",
      agreement.tokens[kEighth], agreement.tokens[kQuarter], agreement.flow, agreement.near);
  const std::unique_ptr<GmfssFlow> flow = require_value(
      GmfssFlow::create(context, backend->memory(), weights, kFull.h, kFull.w, {}, &backend->profile()));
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
  const TempDir dir("kirari-gmfss-whole");
  const fs::path cache = dir.path() / "cache";
  SECTION("as the card chooses") {
    bench_pair(cache, pair_model(), kFull, "pair whole", false, 5);
  }
  SECTION("no matrix unit") {
    bench_pair(cache, pair_model(), kFull, "pair whole, no matrix unit", false, 3, kTrialVkNoMatrix);
  }
}

TEST_CASE("GMFSS: time of a created image by the whole fusion at 1080p", "[.gmfss_fusion_bench_whole]") {
  if (!fs::exists(fusion_model())) SKIP("no GMFSS fusion: " << fusion_model().string());
  const TempDir dir("kirari-gmfss-whole");
  const std::vector<std::byte> bytes = require_value(net::read_file(fusion_model()));
  std::vector<onnx::NamedDim> dims;
  for (const int scale : {1, 2, 4, 8}) {
    const std::string divided = scale == 1 ? "" : std::format("/{}", scale);
    dims.push_back({"H" + divided, 2 * kFull.h / scale});
    dims.push_back({"W" + divided, 2 * kFull.w / scale});
  }
  const fs::path fusion = dir.path() / "fusion.onnx";
  REQUIRE(core::write_atomic(fusion, require_value(onnx::with_fixed_dims(bytes, dims))));
  const fs::path cache = dir.path() / "cache";
  SECTION("as the card chooses") {
    bench_fusion(cache, fusion, kFull, "image, whole graph", false, 20);
  }
  SECTION("no matrix unit") {
    bench_fusion(cache, fusion, kFull, "image, whole graph, no matrix unit", false, 4, kTrialVkNoMatrix);
  }
}

}  // namespace kirari::gpu::vk::test
