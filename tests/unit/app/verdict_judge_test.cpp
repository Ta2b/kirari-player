// The chain's kernel verdict without a GPU (app/play/engines/verdict_judge.h, verdict_probes.h): the decision
// over the networks, its cache, and SPAN's playback pass on a host backend whose ring write or moving tiles
// can be wrong while its plain enqueue is right.
#include "app/play/engines/verdict_judge.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/engines/verdict_probes.h"
#include "kernels/ref/half.h"

namespace kirari::app::play {
namespace {

std::filesystem::path fresh_dir(const std::string& name) {
  const std::filesystem::path dir = kirari::test::scratch_root() / ("kirari-judge-" + name);
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  return dir;
}

// --- The decision ---

struct Bench {
  std::filesystem::path dir;
  std::filesystem::path file;
  std::filesystem::path model;
  std::vector<VerdictNetwork> networks;
  int reference_calls = 0;
  int native_calls = 0;

  explicit Bench(const std::string& name, int count = 1)
      : dir(fresh_dir(name)), file(dir / "kernel-verdicts.tsv"), model(dir / "model.onnx") {
    std::ofstream(model) << "model";
    for (int i = 0; i < count; ++i) {
      networks.push_back({.key = {.network = i == 0 ? "span" : "rife-motion",
                                  .card = "RTX 5070",
                                  .driver = "CUDA 13.0 · 590.1",
                                  .module = "libkirari_backend_cuda.so:10:1",
                                  .model = model,
                                  .width = 64,
                                  .height = 48},
                          .label = i == 0 ? "SPAN" : "RIFE motion"});
    }
  }
  ~Bench() { std::filesystem::remove_all(dir); }
  Bench(const Bench&) = delete;
  Bench& operator=(const Bench&) = delete;

  static VerdictShots shots(const kernels::RgbImage& image) {
    return {{.what = "whole", .image = tensor_image(image, gpu::TensorType::F16)}};
  }

  // Reference passes that return image for every network; native passes that return native(i).
  VerdictRuns runs(const kernels::RgbImage& image,
                   std::function<std::expected<VerdictShots, Refusal>(std::size_t)> native) {
    return {.reference = [this, image](std::span<const std::size_t> indices)
                -> std::expected<std::vector<std::expected<VerdictShots, Refusal>>, Refusal> {
              ++reference_calls;
              return std::vector<std::expected<VerdictShots, Refusal>>(indices.size(), shots(image));
            },
            .native =
                [this, native = std::move(native)](std::size_t i) {
                  ++native_calls;
                  return native(i);
                }};
  }
};

kernels::RgbImage shifted(kernels::RgbImage image, float by) {
  for (kernels::PlaneF& plane : image.planes)
    for (float& v : plane.data) v += by;
  return image;
}

TEST_CASE("Chain verdict: a wrong network refuses the chain, and the refusal is kept and read first",
          "[app][kernel_verdict]") {
  Bench bench("refused", 2);
  const kernels::RgbImage image = verdict_image(64, 48);
  // SPAN right, RIFE shifted by 8 levels: the PSNR alone (30.5 dB) let it through.
  auto runs = bench.runs(image, [&](std::size_t i) -> std::expected<VerdictShots, Refusal> {
    return Bench::shots(i == 0 ? image : shifted(image, 8.0F / 255.0F));
  });
  const ChainJudgement first = judge_networks(bench.file, bench.networks, true, runs);
  CHECK(first.check == KernelCheck::Refused);
  REQUIRE(first.networks.size() == 2);
  CHECK(first.networks[0].outcome == NetworkOutcome::Passed);
  CHECK(first.networks[1].outcome == NetworkOutcome::Refused);
  CHECK(first.refused == "RIFE motion");
  CHECK(first.refused_index == 1U);
  CHECK(bench.reference_calls == 1);  // one reference instance for both networks
  CHECK(bench.native_calls == 2);
  // Check enabled: reads the cached refusal without running anything again.
  const ChainJudgement again = judge_networks(bench.file, bench.networks, true, runs);
  CHECK(again.check == KernelCheck::Refused);
  CHECK(again.networks[1].cached);
  CHECK(again.refused_index == 1U);
  // Check disabled: ignores cached refusals and skips judging entirely.
  const ChainJudgement disabled = judge_networks(bench.file, bench.networks, false, runs);
  CHECK(disabled.check == KernelCheck::Skipped);
  CHECK(bench.reference_calls == 1);
  CHECK(bench.native_calls == 2);
}

TEST_CASE("Chain verdict: passing networks are kept, and a new network alone is judged",
          "[app][kernel_verdict]") {
  Bench bench("passed", 1);
  const kernels::RgbImage image = verdict_image(64, 48);
  auto runs = bench.runs(
      image, [&](std::size_t) -> std::expected<VerdictShots, Refusal> { return Bench::shots(image); });
  CHECK(judge_networks(bench.file, bench.networks, true, runs).check == KernelCheck::Passed);
  CHECK(judge_networks(bench.file, bench.networks, true, runs).check == KernelCheck::Passed);
  CHECK(bench.native_calls == 1);
  Bench two("passed-two", 2);
  std::filesystem::copy_file(bench.file, two.file);
  // A chain of two networks: both judged in one round, then read from the cache.
  auto runs_two = two.runs(
      image, [&](std::size_t) -> std::expected<VerdictShots, Refusal> { return Bench::shots(image); });
  CHECK(judge_networks(two.file, two.networks, true, runs_two).check == KernelCheck::Passed);
  CHECK(judge_networks(two.file, two.networks, true, runs_two).check == KernelCheck::Passed);
  CHECK(two.reference_calls == 1);
  // The check turned off with nothing kept: nothing runs, nothing is refused.
  Bench off("off", 1);
  auto runs_off = off.runs(
      image, [&](std::size_t) -> std::expected<VerdictShots, Refusal> { return Bench::shots(image); });
  CHECK(judge_networks(off.file, off.networks, false, runs_off).check == KernelCheck::Skipped);
  CHECK(off.reference_calls == 0);
}

// The file keeps 64 verdicts: the chain of every day, judged first, must not be the first to leave.
TEST_CASE("Chain verdict: the chain that is opened again outlives those that are not",
          "[app][kernel_verdict]") {
  Bench bench("used", 1);
  const kernels::RgbImage image = verdict_image(64, 48);
  auto runs = bench.runs(
      image, [&](std::size_t) -> std::expected<VerdictShots, Refusal> { return Bench::shots(image); });
  REQUIRE(judge_networks(bench.file, bench.networks, true, runs).check == KernelCheck::Passed);
  KernelVerdictKey other = bench.networks[0].key;
  const auto written = [&] { return std::filesystem::last_write_time(bench.file); };
  for (int other_chain = 0; other_chain < 100; ++other_chain) {
    other.width = 100 + other_chain;
    REQUIRE(keep_verdict(bench.file, other, {.state = VerdictState::Passed, .psnr_db = 50.0}));
    REQUIRE(judge_networks(bench.file, bench.networks, true, runs).networks[0].cached);
  }
  CHECK(bench.native_calls == 1);
  // The verdict is among the latest: reading it again writes nothing.
  const auto before = written();
  REQUIRE(judge_networks(bench.file, bench.networks, true, runs).networks[0].cached);
  CHECK((written() == before));  // libc++'s instants do not print
  other.width = 100;
  CHECK_FALSE(cached_verdict(bench.file, other));
}

TEST_CASE("Chain verdict: without a Vulkan reference, nothing is judged for a day", "[app][kernel_verdict]") {
  Bench bench("noref", 1);
  int references = 0;
  const VerdictRuns runs{
      .reference = [&](std::span<const std::size_t>)
          -> std::expected<std::vector<std::expected<VerdictShots, Refusal>>, Refusal> {
        ++references;
        return std::unexpected(Refusal{RefusalCode::FeatureUnavailable, "no Vulkan module"});
      },
      .native = [](std::size_t) -> std::expected<VerdictShots, Refusal> {
        return std::unexpected(Refusal{RefusalCode::FeatureUnavailable, "not reached"});
      }};
  const std::time_t now = 1'800'000'000;
  const ChainJudgement first = judge_networks(bench.file, bench.networks, true, runs, now);
  CHECK(first.check == KernelCheck::Skipped);
  CHECK(first.new_no_reference);
  CHECK(first.networks[0].outcome == NetworkOutcome::NoReference);
  const ChainJudgement later = judge_networks(bench.file, bench.networks, true, runs, now + 3600);
  CHECK(later.check == KernelCheck::Skipped);
  CHECK_FALSE(later.new_no_reference);
  CHECK(references == 1);
  // Past the day, the attempt is made again.
  static_cast<void>(judge_networks(bench.file, bench.networks, true, runs, now + 2 * 24 * 3600));
  CHECK(references == 2);
}

TEST_CASE("Chain verdict: a reference out of memory is not kept, like a CUDA pass out of memory (E52-03)",
          "[app][kernel_verdict]") {
  const kernels::RgbImage image = verdict_image(64, 48);
  for (const bool whole_instance : {false, true}) {
    Bench bench(whole_instance ? "refmem-instance" : "refmem-network", 1);
    int references = 0;
    const VerdictRuns runs{
        .reference = [&](std::span<const std::size_t> indices)
            -> std::expected<std::vector<std::expected<VerdictShots, Refusal>>, Refusal> {
          ++references;
          const Refusal full{RefusalCode::GpuMemoryExhausted, "vkAllocateMemory"};
          if (whole_instance) return std::unexpected(full);
          return std::vector<std::expected<VerdictShots, Refusal>>(indices.size(), std::unexpected(full));
        },
        .native = [&](std::size_t) -> std::expected<VerdictShots, Refusal> { return Bench::shots(image); }};
    const ChainJudgement first = judge_networks(bench.file, bench.networks, true, runs);
    CHECK(first.check == KernelCheck::Skipped);
    CHECK_FALSE(first.new_no_reference);
    CHECK(first.networks[0].outcome == NetworkOutcome::MemoryFull);
    CHECK_FALSE(cached_verdict(bench.file, bench.networks[0].key));
    // The next opening tries the reference again.
    static_cast<void>(judge_networks(bench.file, bench.networks, true, runs));
    CHECK(references == 2);
  }
}

TEST_CASE("Chain verdict: a full memory keeps CUDA unjudged, a CUDA pass that fails refuses without keeping",
          "[app][kernel_verdict]") {
  const kernels::RgbImage image = verdict_image(64, 48);
  Bench memory("memory", 1);
  auto full = memory.runs(image, [](std::size_t) -> std::expected<VerdictShots, Refusal> {
    return std::unexpected(Refusal{RefusalCode::GpuMemoryExhausted, "cudaMalloc"});
  });
  const ChainJudgement taken = judge_networks(memory.file, memory.networks, true, full);
  CHECK(taken.check == KernelCheck::Skipped);
  CHECK(taken.networks[0].outcome == NetworkOutcome::MemoryFull);
  static_cast<void>(judge_networks(memory.file, memory.networks, true, full));
  CHECK(memory.native_calls == 2);  // nothing kept: judged again at the next opening
  // A context lost on an error of the environment (a TDR): refused for this opening, not kept.
  Bench crash("crash", 1);
  auto failed = crash.runs(image, [](std::size_t) -> std::expected<VerdictShots, Refusal> {
    return std::unexpected(Refusal{RefusalCode::DeviceLost,
                                   "CUDA context lost: restart the player (x: cudaErrorLaunchTimeout)"});
  });
  const ChainJudgement crashed = judge_networks(crash.file, crash.networks, true, failed);
  CHECK(crashed.check == KernelCheck::Refused);
  CHECK(crashed.networks[0].outcome == NetworkOutcome::DidNotRun);
  CHECK_FALSE(cached_verdict(crash.file, crash.networks[0].key));
  Bench closed("closed", 1);
  auto cancelled = closed.runs(image, [](std::size_t) -> std::expected<VerdictShots, Refusal> {
    return std::unexpected(Refusal{RefusalCode::Cancelled, "window closed"});
  });
  CHECK(judge_networks(closed.file, closed.networks, true, cancelled).check == KernelCheck::Skipped);
  CHECK_FALSE(cached_verdict(closed.file, closed.networks[0].key));
}

// F52-06: a CUDA pass that loses the context on an error of our kernels is kept as a crash, so that the next
// launches do not load CUDA, lose the context again and only then move to Vulkan.
TEST_CASE("Chain verdict: a CUDA pass lost on a kernel fault is kept as a crash", "[app][kernel_verdict]") {
  const kernels::RgbImage image = verdict_image(64, 48);
  Bench bench("kernel-fault", 1);
  auto faulted = bench.runs(image, [](std::size_t) -> std::expected<VerdictShots, Refusal> {
    return std::unexpected(Refusal{RefusalCode::DeviceLost,
                                   "CUDA context lost: restart the player (cudaStreamSynchronize: "
                                   "cudaErrorIllegalAddress)"});
  });
  const ChainJudgement first = judge_networks(bench.file, bench.networks, true, faulted);
  CHECK(first.check == KernelCheck::Refused);
  CHECK(first.networks[0].outcome == NetworkOutcome::DidNotRun);
  const auto kept = cached_verdict(bench.file, bench.networks[0].key);
  REQUIRE(kept);
  CHECK(kept->state == VerdictState::Crashed);
  // The next opening reads it without running anything.
  const ChainJudgement again = judge_networks(bench.file, bench.networks, true, faulted);
  CHECK(again.check == KernelCheck::Refused);
  CHECK(bench.native_calls == 1);
}

// The error of a lost context is sticky (gpu/nvidia/cuda_status.h): the passes after the fault return it
// without running, and must not be kept as crashes of their own network.
TEST_CASE("Chain verdict: a lost CUDA context judges only the network that lost it",
          "[app][kernel_verdict]") {
  const kernels::RgbImage image = verdict_image(64, 48);
  for (const std::string error : {"cudaErrorIllegalAddress", "cudaErrorLaunchTimeout"}) {
    INFO(error);
    Bench bench("sticky", 2);
    auto lost = bench.runs(image, [&](std::size_t) -> std::expected<VerdictShots, Refusal> {
      return std::unexpected(Refusal{RefusalCode::DeviceLost,
                                     "CUDA context lost: restart the player (cudaMalloc: " + error + ")"});
    });
    const ChainJudgement judged = judge_networks(bench.file, bench.networks, true, lost);
    CHECK(judged.check == KernelCheck::Refused);
    CHECK(judged.refused == "SPAN");
    CHECK(bench.native_calls == 1);
    CHECK(judged.networks[0].outcome == NetworkOutcome::DidNotRun);
    CHECK(judged.networks[1].outcome == NetworkOutcome::NotJudged);
    CHECK_FALSE(cached_verdict(bench.file, bench.networks[1].key));
    // SPAN turned off: the next opening judges RIFE, which passes.
    auto right = bench.runs(
        image, [&](std::size_t) -> std::expected<VerdictShots, Refusal> { return Bench::shots(image); });
    const std::span<const VerdictNetwork> rife(&bench.networks[1], 1);
    CHECK(judge_networks(bench.file, rife, true, right).check == KernelCheck::Passed);
  }
}

// F08-03: the measures go where the caller puts them (the player: off the window's thread); a refusal there
// (the window closed) judges and keeps nothing.
TEST_CASE("Chain verdict: the shots are measured through the caller's measure", "[app][kernel_verdict]") {
  const kernels::RgbImage image = verdict_image(64, 48);
  Bench bench("measure", 2);
  auto runs = bench.runs(
      image, [&](std::size_t) -> std::expected<VerdictShots, Refusal> { return Bench::shots(image); });
  int measured = 0;
  runs.measure = [&](const VerdictShots& reference,
                     const VerdictShots& shots) -> std::expected<std::optional<ShotsMeasure>, Refusal> {
    ++measured;
    return measure_shots(reference, shots);
  };
  CHECK(judge_networks(bench.file, bench.networks, true, runs).check == KernelCheck::Passed);
  CHECK(measured == 2);
  Bench closed("measure-closed", 1);
  auto closing = closed.runs(
      image, [&](std::size_t) -> std::expected<VerdictShots, Refusal> { return Bench::shots(image); });
  closing.measure = [](const VerdictShots&,
                       const VerdictShots&) -> std::expected<std::optional<ShotsMeasure>, Refusal> {
    return std::unexpected(Refusal{RefusalCode::Cancelled, "window closed"});
  };
  const ChainJudgement judged = judge_networks(closed.file, closed.networks, true, closing);
  CHECK(judged.check == KernelCheck::Skipped);
  CHECK(judged.networks[0].outcome == NetworkOutcome::NotJudged);
  CHECK_FALSE(cached_verdict(closed.file, closed.networks[0].key));
}

TEST_CASE("Chain verdict: a ring shot is compared with the reference clamped to [0, 1]",
          "[app][kernel_verdict]") {
  constexpr auto kType = gpu::TensorType::F32;
  kernels::RgbImage reference = verdict_image(64, 48);
  for (kernels::PlaneF& plane : reference.planes)
    for (std::size_t i = 0; i < plane.data.size(); i += 3) plane.data[i] = 1.2F;  // the network overshoots
  const VerdictShots want{{.what = "whole", .image = tensor_image(reference, kType)}};
  for (kernels::PlaneF& plane : reference.planes)
    for (float& v : plane.data) v = std::clamp(v, 0.0F, 1.0F);
  const TensorImage ring = tensor_image(reference, kType);
  const auto as_ring = measure_shots(want, {{.what = "ring", .image = ring, .clamped = true}});
  REQUIRE(as_ring);
  CHECK(as_ring->failure.empty());
  const auto as_tensor = measure_shots(want, {{.what = "tensor", .image = ring}});
  REQUIRE(as_tensor);
  CHECK_FALSE(as_tensor->failure.empty());
  CHECK_FALSE(measure_shots(want, {{.what = "lost", .reference = 3, .image = ring}}));
  CHECK_FALSE(measure_shots(want, {}));
}

TEST_CASE("Chain verdict: each shot has the floors of its network", "[app][kernel_verdict]") {
  kernels::RgbImage image = verdict_image(640, 480);
  const VerdictShots reference{{.what = "t 0.25", .image = tensor_image(image, gpu::TensorType::F32)}};
  for (kernels::PlaneF& plane : image.planes)
    for (int y = 0; y < 480; ++y) plane.at(100, y) += 0.053F;
  // 25.5 dB on its column, 53.6 dB over the image.
  const TensorImage line = tensor_image(image, gpu::TensorType::F32);
  const auto usual = measure_shots(reference, {{.what = "t 0.25", .image = line}});
  REQUIRE(usual);
  CHECK(usual->failure.empty());
  const auto rife =
      measure_shots(reference, {{.what = "t 0.25", .image = line, .floors = kRifeVerdictFloors}});
  REQUIRE(rife);
  CHECK(rife->failure.contains("row or column"));
  const auto drba =
      measure_shots(reference, {{.what = "t 0.25", .image = line, .floors = kDrbaVerdictFloors}});
  REQUIRE(drba);
  CHECK(drba->failure.contains("PSNR"));
}

// --- SPAN's playback pass on a host backend ---

// Tensors in host memory; "SPAN" is a nearest ×2. The ring write can shift the slot (a wrong fused
// epilogue), the moving tiles can leave their core unwritten: the plain enqueue stays right in both cases.
class HostBackend final : public gpu::Backend, public gpu::KernelOps {
 public:
  float ring_shift = 0.0F;
  bool tiles_broken = false;
  int tiled_calls = 0;

  struct Buffer final : gpu::TensorBuffer {
    gpu::Tensor t;
    std::vector<float> data;
    const gpu::Tensor& tensor() const override { return t; }
  };
  class Span final : public gpu::Engine {
   public:
    std::span<const std::string> input_names() const override { return names_in_; }
    std::span<const std::string> output_names() const override { return names_out_; }
    kernels::SpanTileGrid span_tile_grid() const override {
      return {.tile_w = 16,
              .tile_h = 16,
              .cols = 4,
              .rows = 3,
              .reach_cols = 1,
              .reach_rows = 1,
              .shift_step = 2,
              .scale = 2};
    }
    bool next_span_tiles(std::span<const std::uint8_t> core, int, int, const gpu::Tensor*) override {
      tiles_ = !core.empty();
      return tiles_;
    }
    bool take_tiles() { return std::exchange(tiles_, false); }

   private:
    bool tiles_ = false;
    std::vector<std::string> names_in_{"input"};
    std::vector<std::string> names_out_{"output"};
  };

  std::unique_ptr<Span> span() { return std::make_unique<Span>(); }

  gpu::BackendCaps capabilities() const override { return {.name = "cuda", .ring_targets = true}; }
  std::expected<gpu::Artifact, Refusal> build(const gpu::ModelSpec&, const gpu::ShapeSet&,
                                              gpu::Progress&) override {
    return std::unexpected(Refusal{RefusalCode::FeatureUnavailable, "host"});
  }
  std::expected<std::unique_ptr<gpu::Engine>, Refusal> load(const gpu::Artifact&) override {
    return std::unexpected(Refusal{RefusalCode::FeatureUnavailable, "host"});
  }
  std::expected<std::unique_ptr<gpu::TensorBuffer>, Refusal> alloc_tensor(gpu::TensorType type,
                                                                          const gpu::Shape& shape) override {
    auto buffer = std::make_unique<Buffer>();
    buffer->t = {.type = type, .shape = shape, .handle = ++next_};
    buffer->data.assign(
        static_cast<std::size_t>(shape.dims[0] * shape.dims[1] * shape.dims[2] * shape.dims[3]), 0.0F);
    buffers_[buffer->t.handle] = buffer.get();
    return buffer;
  }
  gpu::KernelOps* kernels() override { return this; }
  std::expected<void, Refusal> enqueue(gpu::Engine& engine, std::span<const gpu::Tensor> inputs,
                                       std::span<gpu::Tensor> outputs) override {
    run(static_cast<Span&>(engine), inputs[0], data(outputs[0]), outputs[0]);
    return {};
  }
  std::expected<void, Refusal> enqueue_ring(gpu::Engine& engine, std::span<const gpu::Tensor> inputs,
                                            std::span<gpu::Tensor> outputs,
                                            const gpu::RingTarget& target) override {
    const gpu::Tensor& in = inputs[0];
    gpu::Tensor shape = in;
    shape.shape.dims[2] *= 2;
    shape.shape.dims[3] *= 2;
    std::vector<float> scratch;
    std::vector<float>* out = &scratch;
    if (outputs.empty()) {
      scratch.assign(static_cast<std::size_t>(3 * shape.shape.dims[2] * shape.shape.dims[3]), 0.0F);
    } else {
      out = &data(outputs[0]);
      shape = outputs[0];
    }
    run(static_cast<Span&>(engine), in, *out, shape);
    std::vector<float>& slot = slots_[target.slot->image];
    slot = *out;
    for (float& v : slot) v = std::clamp(v + ring_shift, 0.0F, 1.0F);
    return {};
  }
  std::expected<gpu::Fence, Refusal> signal() override { return gpu::Fence{}; }
  std::expected<void, Refusal> wait(const gpu::Fence&) override { return {}; }

  std::expected<void, Refusal> write_tensor(const gpu::Tensor& tensor,
                                            std::span<const std::byte> bytes) override {
    std::vector<float>& d = data(tensor);
    const std::size_t size = tensor.type == gpu::TensorType::F16 ? 2 : 4;
    if (bytes.size() != d.size() * size) return std::unexpected(Refusal{RefusalCode::ShapeInvalid, "size"});
    for (std::size_t i = 0; i < d.size(); ++i) {
      if (size == 2) {
        std::uint16_t half = 0;
        std::memcpy(&half, bytes.data() + i * 2, 2);
        d[i] = kernels::ref::half_to_float(half);
      } else {
        std::memcpy(&d[i], bytes.data() + i * 4, 4);
      }
    }
    return {};
  }
  std::expected<void, Refusal> read_tensor(const gpu::Tensor& tensor, std::span<std::byte> bytes) override {
    const std::vector<float>& d = data(tensor);
    const std::size_t size = tensor.type == gpu::TensorType::F16 ? 2 : 4;
    if (bytes.size() != d.size() * size) return std::unexpected(Refusal{RefusalCode::ShapeInvalid, "size"});
    for (std::size_t i = 0; i < d.size(); ++i) {
      if (size == 2) {
        const std::uint16_t half = kernels::ref::float_to_half(d[i]);
        std::memcpy(bytes.data() + i * 2, &half, 2);
      } else {
        std::memcpy(bytes.data() + i * 4, &d[i], 4);
      }
    }
    return {};
  }
  std::expected<void, Refusal> read_ring(const RingSlotDesc& slot, const gpu::RingWrite& sync,
                                         const gpu::Tensor& rgb) override {
    // The protocol of core/ring.h: an odd value written, the next even one read.
    if (sync.wait_value % 2 != 1 || sync.signal_value != sync.wait_value + 1)
      return std::unexpected(Refusal{RefusalCode::InputMismatch, "ring protocol"});
    data(rgb) = slots_.at(slot.image);
    return {};
  }
  std::expected<void, Refusal> ingest(const DecodedFrame&, const gpu::IngestSpec&,
                                      const gpu::Tensor&) override {
    return std::unexpected(Refusal{RefusalCode::FeatureUnavailable, "host"});
  }
  std::expected<void, Refusal> resample(const gpu::Tensor&, kernels::Filter, const gpu::Tensor&) override {
    return std::unexpected(Refusal{RefusalCode::FeatureUnavailable, "host"});
  }
  std::expected<void, Refusal> rife_crop(const gpu::Tensor&, const gpu::Tensor&) override {
    return std::unexpected(Refusal{RefusalCode::FeatureUnavailable, "host"});
  }
  std::expected<void, Refusal> warp_blend(const gpu::Tensor&, const gpu::Tensor&, const gpu::Motion&, float,
                                          const gpu::Tensor&) override {
    return std::unexpected(Refusal{RefusalCode::FeatureUnavailable, "host"});
  }
  std::expected<void, Refusal> write_ring(const gpu::Tensor&, const RingSlotDesc&,
                                          const gpu::RingWrite&) override {
    return std::unexpected(Refusal{RefusalCode::FeatureUnavailable, "host"});
  }

 private:
  std::vector<float>& data(const gpu::Tensor& tensor) { return buffers_.at(tensor.handle)->data; }
  // Nearest ×2 of the input's three planes; moving tiles broken: the output kept as it was.
  void run(Span& span, const gpu::Tensor& in, std::vector<float>& out, const gpu::Tensor& out_shape) {
    const bool tiled = span.take_tiles();
    tiled_calls += tiled ? 1 : 0;
    if (tiled && tiles_broken) return;
    const std::vector<float>& src = data(in);
    const auto w = static_cast<std::size_t>(in.shape.dims[3]);
    const auto h = static_cast<std::size_t>(in.shape.dims[2]);
    const auto ow = static_cast<std::size_t>(out_shape.shape.dims[3]);
    const auto oh = static_cast<std::size_t>(out_shape.shape.dims[2]);
    for (std::size_t c = 0; c < 3; ++c)
      for (std::size_t y = 0; y < oh; ++y)
        for (std::size_t x = 0; x < ow; ++x) out[(c * oh + y) * ow + x] = src[(c * h + y / 2) * w + x / 2];
  }

  std::uintptr_t next_ = 0;
  std::map<std::uintptr_t, Buffer*> buffers_;
  std::map<std::uint64_t, std::vector<float>> slots_;
};

// SPAN's verdict on the host backend: the reference through enqueue, the playback pass through the ring
// and the tiles, measured like the player.
std::optional<ShotsMeasure> host_span_verdict(HostBackend& backend, bool with_slot) {
  constexpr int kWidth = 64;
  constexpr int kHeight = 48;
  const auto engine = backend.span();
  auto reference = span_reference_pass(backend, *engine, kWidth, kHeight, 2, gpu::TensorType::F32);
  REQUIRE(reference);
  REQUIRE(reference->size() == 2);
  const RingSlotDesc slot{.width = kWidth * 2, .height = kHeight * 2, .image = 7};
  auto played = span_playback_pass(backend, *engine, kWidth, kHeight, 2, with_slot ? &slot : nullptr);
  REQUIRE(played);
  // Through the ring: the ring with and without an output, the output beside it, the tiles.
  CHECK(played->size() == (with_slot ? 4U : 2U));
  return measure_shots(*reference, *played);
}

TEST_CASE("SPAN verdict pass: a right ring write and right tiles pass", "[app][kernel_verdict]") {
  HostBackend backend;
  const auto measured = host_span_verdict(backend, true);
  REQUIRE(measured);
  CHECK(measured->failure.empty());
  CHECK(backend.tiled_calls == 1);
  HostBackend no_ring;
  const auto plain = host_span_verdict(no_ring, false);
  REQUIRE(plain);
  CHECK(plain->failure.empty());
}

TEST_CASE("SPAN verdict pass: a wrong fused ring write is refused though enqueue is right",
          "[app][kernel_verdict]") {
  HostBackend backend;
  backend.ring_shift = 6.0F / 255.0F;  // a bias in the epilogue that writes the slot
  const auto measured = host_span_verdict(backend, true);
  REQUIRE(measured);
  CHECK_FALSE(measured->failure.empty());
  CHECK(measured->shot.starts_with("ring"));
}

TEST_CASE("SPAN verdict pass: moving tiles that miss their core are refused", "[app][kernel_verdict]") {
  HostBackend backend;
  backend.tiles_broken = true;
  const auto measured = host_span_verdict(backend, false);
  REQUIRE(measured);
  CHECK_FALSE(measured->failure.empty());
  CHECK(measured->shot == "moving tiles");
}

}  // namespace
}  // namespace kirari::app::play
