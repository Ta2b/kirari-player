// GMFSS's pair in pieces end to end on the Vulkan backend, as a hidden test (a real model read in place): the
// manifest derived (onnx/gmfss_pair_pieces.h, onnx/neuflow_pieces.h), built and loaded, against the whole
// pair played in float by lower's interpreter, output by output, on two moving synthetic images. The gaps of
// the whole pair in float16 on the same backend are printed next to its own: they say what the images allow.
// Then a pair that takes over what the one before made of the image that they share.
//   kirari_vk_backend_tests "[.gmfss_pair]"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators_range.hpp>

#include "backend_rig.h"
#include "core/sha256.h"
#include "gmfss_rig.h"
#include "gpu/backend.h"
#include "gpu/tensor.h"
#include "gpu/vulkan/backend/backend.h"
#include "gpu/vulkan/backend/nets/gmfss/pair_engine.h"
#include "kernels/ref/half.h"
#include "kernels/spec/gmfss.h"
#include "lower/graph.h"
#include "lower/import.h"
#include "lower/interpreter.h"
#include "lower/passes.h"
#include "lower/shape.h"
#include "net_rig.h"
#include "onnx/neuflow_pieces.h"

namespace kirari::gpu::vk::test {
namespace {

namespace fs = std::filesystem;

constexpr int kH = 64;  // of the fusion
constexpr int kW = 96;

using Outputs = std::map<std::string, std::vector<float>>;

// Two images in a row, `first` the rank of the first one: a drawing whose parts move by a few pixels, each
// its own way, over a slow gradient.
std::vector<float> moving_frames(int first) {
  const int h = 2 * kH;
  const int w = 2 * kW;
  std::vector<float> frames;
  for (int image = first; image < first + 2; ++image) {
    for (int c = 0; c < 3; ++c) {
      for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
          const auto u = static_cast<float>(x - 5 * image);
          const auto v = static_cast<float>(y + 3 * image);
          const auto phase = static_cast<float>(c);
          float value = 0.45F + 0.2F * std::sin(0.11F * u + phase) * std::cos(0.13F * v - phase);
          const int bx = x + 6 * image;
          if (bx > w / 2 && bx < 3 * w / 4 && y > h / 4 && y < 2 * h / 3)
            value = 0.7F - 0.1F * phase + 0.15F * std::sin(0.5F * static_cast<float>(bx + y));
          frames.push_back(kernels::ref::round_to_half(value));
        }
      }
    }
  }
  return frames;
}

Outputs interpreted(const fs::path& model, const std::vector<float>& frames) {
  lower::Graph graph = require_value(lower::load_onnx_file(model));
  const lower::Dims dims{1, 6, 2 * kH, 2 * kW};
  const std::vector<lower::InputShape> shapes{{.name = "frames", .dims = dims}};
  require_ok(lower::infer_shapes(graph, shapes));
  (void)require_value(lower::optimize(graph));
  lower::Value value = lower::make_value(graph.tensors[graph.inputs[0]].type, dims);
  value.f = frames;
  const std::vector<lower::NamedValue> inputs{{.name = "frames", .value = std::move(value)}};
  Outputs out;
  for (lower::NamedValue& named : require_value(lower::run(graph, inputs)))
    out[named.name] = std::move(named.value.f);
  return out;
}

// The planes of a tensor held by pixel.
std::vector<float> in_planes(const std::vector<float>& pixels, std::size_t channels) {
  const std::size_t area = pixels.size() / channels;
  std::vector<float> planes(pixels.size());
  for (std::size_t i = 0; i < pixels.size(); ++i) planes[i % channels * area + i / channels] = pixels[i];
  return planes;
}

// The engine that the backend makes of a file, a pair or a manifest, and tensors for it.
class PlayedPair {
 public:
  PlayedPair(VulkanBackend& backend, const fs::path& file) : backend_(backend) {
    const auto sha = core::sha256_file(file);
    REQUIRE(sha);
    const Shape shape{.dims = {1, 6, 2 * kH, 2 * kW}};
    Progress progress;
    const Artifact artifact = require_value(backend.build(
        ModelSpec{
            .id = file.stem().string(), .onnx_path = file, .sha256 = *sha, .precision = TensorType::F16},
        ShapeSet{.min = shape, .opt = shape, .max = shape}, progress));
    engine_ = require_value(backend.load(artifact));
    frames_ = require_value(backend.alloc_tensor(TensorType::F16, shape));
  }

  Engine& engine() { return *engine_; }
  // Another tensor for each output.
  std::vector<Tensor> outputs() {
    std::vector<Tensor> tensors;
    for (const std::string& name : engine_->output_names()) {
      buffers_.push_back(require_value(backend_.alloc_tensor(TensorType::F16, gmfss_shape_of(name, kH, kW))));
      tensors.push_back(buffers_.back()->tensor());
    }
    return tensors;
  }
  void play(const std::vector<float>& frames, std::span<Tensor> outputs) {
    std::vector<std::uint16_t> halves(frames.size());
    std::ranges::transform(frames, halves.begin(), kernels::ref::float_to_half);
    write_tensor(backend_, frames_->tensor(), std::as_bytes(std::span(halves)));
    const std::array inputs{frames_->tensor()};
    require_ok(backend_.enqueue(*engine_, inputs, outputs));
    // A CPU driver takes seconds.
    require_ok(backend_.context().wait_on_host(backend_.queue().last(), std::chrono::minutes(5)));
  }
  std::vector<std::uint16_t> read(const Tensor& tensor) {
    const auto& dims = tensor.shape.dims;
    std::vector<std::uint16_t> halves(static_cast<std::size_t>(dims[1] * dims[2] * dims[3]));
    const std::vector<std::byte> bytes = read_tensor(backend_, tensor, halves.size() * 2);
    std::memcpy(halves.data(), bytes.data(), bytes.size());
    return halves;
  }

 private:
  VulkanBackend& backend_;
  std::unique_ptr<Engine> engine_;
  std::unique_ptr<TensorBuffer> frames_;
  std::vector<std::unique_ptr<TensorBuffer>> buffers_;
};

// The outputs of the engine of a file: the features by pixel for a manifest, all in planes here.
Outputs played(VulkanBackend& backend, const fs::path& file, const std::vector<float>& frames,
               bool in_pieces) {
  PlayedPair pair(backend, file);
  std::vector<Tensor> tensors = pair.outputs();
  // Twice: the second pass finds the recordings and what the first one left in the work buffer.
  for (int pass = 0; pass < 2; ++pass) pair.play(frames, tensors);
  Outputs out;
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    const std::string& name = pair.engine().output_names()[i];
    const std::vector<std::uint16_t> halves = pair.read(tensors[i]);
    std::vector<float>& to = out[name];
    to.resize(halves.size());
    std::ranges::transform(halves, to.begin(), kernels::ref::half_to_float);
    if (in_pieces && gmfss_features(name))
      to = in_planes(to, static_cast<std::size_t>(tensors[i].shape.dims[1]));
  }
  return out;
}

struct Gap {
  double psnr = 0.0;  // against the largest value wanted
  double worst = 0.0;
};

Gap gap_of(const std::vector<float>& got, const std::vector<float>& want) {
  REQUIRE(got.size() == want.size());
  double square = 0.0;
  double peak = 0.0;
  Gap gap;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double d = std::abs(static_cast<double>(got[i]) - static_cast<double>(want[i]));
    square += d * d;
    gap.worst = std::isfinite(d) ? std::max(gap.worst, d) : INFINITY;
    peak = std::max(peak, std::abs(static_cast<double>(want[i])));
  }
  gap.psnr =
      square == 0.0 ? 200.0 : 10.0 * std::log10(peak * peak * static_cast<double>(want.size()) / square);
  return gap;
}

}  // namespace

TEST_CASE("GMFSS: the pair in pieces against the interpreter", "[vk_backend][gmfss][.gmfss_pair]") {
  const GmfssGraphs graphs = GENERATE(from_range(kGmfssGraphs));
  const fs::path model = graphs.pair();
  if (!fs::exists(model)) SKIP("no GMFSS pair: " << model.string());
  const TempDir dir("kirari-gmfss-pieces");
  // The pieces are written next to the pair they come from.
  const fs::path pair = dir.path() / "pair.onnx";
  fs::copy_file(model, pair);
  const fs::path manifest = require_value(graphs.cut_pair(pair, kH, kW));
  const auto backend = make_backend(dir.path() / "cache");
  const std::vector<float> frames = moving_frames(0);
  const Outputs want = interpreted(pair, frames);
  const Outputs pieces = played(*backend, manifest, frames, true);
  const Outputs whole = played(*backend, pair, frames, false);
  // Measured on an L4 and a T4: 77.8 dB on the halved images, 87 on the features (the whole pair 71.9 on the
  // T4). The motions with GMFlow, 39.4 for the whole pair, 39.7 for the pieces, 30.8 by the matrix units,
  // which compare queries and keys in 8 bits; with NeuFlow, on the processor, 55 for the whole pair and the
  // pieces.
  constexpr double kImageDb = 75.0;
  const double motion_db = graphs.cut_pair == onnx::derive_neuflow_pair_pieces ? 45.0 : 28.0;
  std::string report = std::format("{}\n", graphs.name);
  for (const auto& [name, values] : want) {
    const double least = name.starts_with("motion") ? motion_db : kImageDb;
    const Gap ours = gap_of(pieces.at(name), values);
    const Gap before = gap_of(whole.at(name), values);
    report += std::format("{:12} {:6.1f} dB, largest gap {:.3g} (whole pair: {:.1f} dB, {:.3g})\n", name,
                          ours.psnr, ours.worst, before.psnr, before.worst);
    INFO(name << ": " << ours.psnr << " dB, whole pair " << before.psnr);
    CHECK(ours.psnr >= least);
  }
  WARN(report);
}

TEST_CASE("GMFSS: a pair that follows the last one gives what it gives on its own",
          "[vk_backend][gmfss][.gmfss_pair]") {
  const GmfssGraphs graphs = GENERATE(from_range(kGmfssGraphs));
  const fs::path model = graphs.pair();
  if (!fs::exists(model)) SKIP("no GMFSS pair: " << model.string());
  const TempDir dir("kirari-gmfss-follows");
  const fs::path whole = dir.path() / "pair.onnx";
  fs::copy_file(model, whole);
  const auto backend = make_backend(dir.path() / "cache");
  PlayedPair pair(*backend, require_value(graphs.cut_pair(whole, kH, kW)));
  CHECK_FALSE(pair.engine().next_gmfss_pair(true));
  std::vector<float> next = moving_frames(1);
  std::vector<Tensor> alone = pair.outputs();
  pair.play(next, alone);
  // The image that it shares with the last one, erased: it must not be read again.
  std::fill_n(next.begin(), next.size() / 2, 0.0F);
  std::vector<Tensor> last = pair.outputs();
  for (const bool rebound : {false, true}) {
    pair.play(moving_frames(0), last);
    std::vector<Tensor> tensors = last;
    if (rebound) {  // as the stage does (upscale_gmfss.cpp): the features where the last pair wrote them
      tensors = pair.outputs();
      constexpr std::size_t kFirst = GmfssPairEngine::kFeatures;
      std::ranges::copy(std::span(last).subspan(kFirst + kernels::kGmfssLevels, kernels::kGmfssLevels),
                        tensors.begin() + kFirst);
    }
    REQUIRE(pair.engine().next_gmfss_pair(true));
    pair.play(next, tensors);
    for (std::size_t i = 0; i < tensors.size(); ++i) {
      INFO(pair.engine().output_names()[i] << (rebound ? ", in other tensors" : ", in the same tensors"));
      CHECK(pair.read(tensors[i]) == pair.read(alone[i]));
    }
  }

  // Its steps in the GPU profile, the last pair perhaps still open: within the time of the whole.
  double steps = 0.0;
  double whole_ms = 0.0;
  std::size_t handed_over = 0;
  for (const GpuStageSummary& s : backend->kernels()->gpu_profile()) {
    if (s.name.starts_with("GMFSS pair, ")) steps += s.total_ms;
    if (s.name.starts_with("fused GMFSS pair engine")) whole_ms += s.total_ms;
    if (s.name == "GMFSS pair, handover") handed_over = s.count;
  }
  if (whole_ms == 0.0) return;  // no timestamps on this queue
  CHECK(handed_over >= 1);
  CHECK(steps > 0.5 * whole_ms);
  CHECK(steps < 1.5 * whole_ms);
}

}  // namespace kirari::gpu::vk::test
