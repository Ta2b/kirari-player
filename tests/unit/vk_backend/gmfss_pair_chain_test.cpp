// GMFSS's pair in pieces end to end on the Vulkan backend, as a hidden test (a real model read in place): the
// manifest derived (onnx/gmfss_pair_pieces.h), built and loaded, against the whole pair played in float by
// lower's interpreter, output by output, on two moving synthetic images. The gaps of the whole pair in
// float16 on the same backend are printed next to its own: they say what the images allow.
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
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "backend_rig.h"
#include "core/sha256.h"
#include "kernels/ref/half.h"
#include "lower/graph.h"
#include "lower/import.h"
#include "lower/interpreter.h"
#include "lower/passes.h"
#include "lower/shape.h"
#include "net_rig.h"
#include "onnx/gmfss_pair_pieces.h"

namespace kirari::gpu::vk::test {
namespace {

namespace fs = std::filesystem;

constexpr int kH = 64;  // of the fusion
constexpr int kW = 96;

using Outputs = std::map<std::string, std::vector<float>>;

// Two images: a drawing whose parts move by a few pixels, each its own way, over a slow gradient.
std::vector<float> moving_frames() {
  const int h = 2 * kH;
  const int w = 2 * kW;
  std::vector<float> frames;
  for (int image = 0; image < 2; ++image) {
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

// The outputs of the engine that the backend makes of a file, a pair or a manifest: the features by pixel for
// a manifest, all in planes here.
Outputs played(VulkanBackend& backend, const fs::path& file, const std::vector<float>& frames,
               const Outputs& like, bool in_pieces) {
  const auto sha = core::sha256_file(file);
  REQUIRE(sha);
  const Shape shape{.dims = {1, 6, 2 * kH, 2 * kW}};
  Progress progress;
  const Artifact artifact = require_value(backend.build(
      ModelSpec{.id = file.stem().string(), .onnx_path = file, .sha256 = *sha, .precision = TensorType::F16},
      ShapeSet{.min = shape, .opt = shape, .max = shape}, progress));
  const std::unique_ptr<Engine> engine = require_value(backend.load(artifact));
  const auto input = require_value(backend.alloc_tensor(TensorType::F16, shape));
  std::vector<std::uint16_t> halves(frames.size());
  std::ranges::transform(frames, halves.begin(), kernels::ref::float_to_half);
  write_tensor(backend, input->tensor(), std::as_bytes(std::span(halves)));
  std::vector<std::unique_ptr<TensorBuffer>> buffers;
  std::vector<Tensor> tensors;
  for (const std::string& name : engine->output_names()) {
    INFO(name);
    const std::size_t count = like.at(name).size();
    const int level = name.ends_with("_2") ? 1 : name.ends_with("_3") ? 2 : 0;
    const auto area = static_cast<std::size_t>((kH >> level) * (kW >> level));
    const Shape of{.dims = {1, static_cast<std::int64_t>(count / area), kH >> level, kW >> level}};
    buffers.push_back(require_value(backend.alloc_tensor(TensorType::F16, of)));
    tensors.push_back(buffers.back()->tensor());
  }
  const std::array inputs{input->tensor()};
  // Twice: the second pass finds the recordings and what the first one left in the work buffer.
  for (int pass = 0; pass < 2; ++pass) {
    require_ok(backend.enqueue(*engine, inputs, tensors));
    // A CPU driver takes seconds.
    require_ok(backend.context().wait_on_host(backend.queue().last(), std::chrono::minutes(5)));
  }
  Outputs out;
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    const std::string& name = engine->output_names()[i];
    const std::vector<std::byte> bytes = read_tensor(backend, tensors[i], like.at(name).size() * 2);
    std::vector<float>& to = out[name];
    to.resize(bytes.size() / 2);
    for (std::size_t k = 0; k < to.size(); ++k) {
      std::uint16_t half = 0;
      std::memcpy(&half, bytes.data() + 2 * k, 2);
      to[k] = kernels::ref::half_to_float(half);
    }
    if (in_pieces && (name.starts_with("feature") || name.starts_with("source")))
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
  const fs::path model = fs::path(KIRARI_GMFSS_MODEL_DIR) / "gmfss_fortuna_union_pair.onnx";
  if (!fs::exists(model)) SKIP("no GMFSS pair: " << model.string());
  const TempDir dir("kirari-gmfss-pieces");
  // The pieces are written next to the pair they come from.
  const fs::path pair = dir.path() / "pair.onnx";
  fs::copy_file(model, pair);
  const fs::path manifest = require_value(onnx::derive_gmfss_pair_pieces(pair, kH, kW));
  const auto backend = make_backend(dir.path() / "cache");
  const std::vector<float> frames = moving_frames();
  const Outputs want = interpreted(pair, frames);
  const Outputs pieces = played(*backend, manifest, frames, want, true);
  const Outputs whole = played(*backend, pair, frames, want, false);
  // Measured on an L4 and a T4: 77.8 dB on the halved images, 87 on the features (the whole pair 71.9 on the
  // T4); on the motions 39.4 for the whole pair, 39.7 for the pieces, 30.8 by the matrix units, which compare
  // queries and keys in 8 bits.
  constexpr double kImageDb = 75.0, kMotionDb = 28.0;
  std::string report;
  for (const auto& [name, values] : want) {
    const double least = name.starts_with("motion") ? kMotionDb : kImageDb;
    const Gap ours = gap_of(pieces.at(name), values);
    const Gap before = gap_of(whole.at(name), values);
    report += std::format("{:12} {:6.1f} dB, largest gap {:.3g} (whole pair: {:.1f} dB, {:.3g})\n", name,
                          ours.psnr, ours.worst, before.psnr, before.worst);
    INFO(name << ": " << ours.psnr << " dB, whole pair " << before.psnr);
    CHECK(ours.psnr >= least);
  }
  WARN(report);
}

}  // namespace kirari::gpu::vk::test
