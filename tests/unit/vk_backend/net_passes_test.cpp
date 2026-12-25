// The Vulkan engine's passes (engine_passes) keep the network's outputs: the interpreter on the imported
// graph against the interpreter on the graph the engine lowers, on RIFE and SPAN in small. The input is a
// smooth image shifted from one image to the next: on noise, an optical flow network amplifies the slightest
// rounding and the agreement no longer measures the passes. Then on the shipped SPAN and GMFSS, which no
// other test compares with their file: that of the pair on the device takes the graph already rewritten as
// its reference. Without the models (KIRARI_SPAN_MODEL, KIRARI_GMFSS_MODEL_DIR), these are skipped.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../lower/test_util.h"
#include "gpu/vulkan/backend/net/build.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "kernels/ref/half.h"
#include "lower/graph.h"
#include "lower/import.h"
#include "lower/onnx_model.h"
#include "lower/passes.h"
#include "lower/shape.h"
#include "net_rig.h"
#include "test_models.h"

using namespace kirari;
using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;

namespace {

// Sinusoidal gradients in [0.1; 0.9], one per channel, shifted by two pixels every three layers.
kirari::lower::Value smooth_input(const kirari::lower::Tensor& tensor) {
  kirari::lower::Value value = kirari::lower::make_value(tensor.type, tensor.dims);
  const auto width = static_cast<std::size_t>(tensor.dims[3]);
  const std::size_t plane = width * static_cast<std::size_t>(tensor.dims[2]);
  for (std::size_t k = 0; k < value.f.size(); ++k) {
    const std::size_t c = k / plane;
    const auto x = static_cast<float>((k % width) + (c >= 3 ? 2U : 0U));
    const auto y = static_cast<float>((k % plane) / width);
    const float v = 0.5F + (0.4F * std::sin((0.21F * x) + (0.17F * y) + static_cast<float>(c % 3)));
    value.f[k] = tensor.type == kirari::lower::DataType::F16 ? kernels::ref::round_to_half(v) : v;
  }
  return value;
}

double psnr_db(const std::vector<float>& got, const std::vector<float>& want) {
  double error = 0.0;
  for (std::size_t k = 0; k < want.size(); ++k) {
    const double d = static_cast<double>(got[k]) - static_cast<double>(want[k]);
    error += d * d;
  }
  if (error == 0.0) return 200.0;
  return 10.0 * std::log10(static_cast<double>(want.size()) / error);
}

// The agreement, in dB, between the imported graph and the one the engine lowers for this target.
double passes_fidelity(const kirari::lower::test::ModelBuilder& model, bool half, bool matrices) {
  const kirari::lower::Graph before = kirari::lower::test::build(model);
  kirari::lower::Graph after = before;
  const vk::net::Target target{.f16_storage = true, .matrix_units = matrices};
  require_ok(vk::net::engine_passes(after, "trial", half, target));
  require_ok(kirari::lower::validate(after));
  std::vector<kirari::lower::NamedValue> inputs;
  for (const kirari::lower::TensorId id : before.inputs)
    inputs.push_back({.name = before.tensors[id].name, .value = smooth_input(before.tensors[id])});
  const std::vector<kirari::lower::Value> want = run_reference(before, inputs);
  const std::vector<kirari::lower::Value> got = run_reference(after, inputs);
  REQUIRE(got.size() == want.size());
  REQUIRE(got[0].dims == want[0].dims);
  return psnr_db(got[0].f, want[0].f);
}

// RIFE's residual block: Conv, Mul by a per-channel constant, Add of the input, LeakyRelu, twice. The Mul is
// fused into the Conv's weights (fuse_conv_bias), rounded to float16 in a float16 model.
kirari::lower::test::ModelBuilder scaled_blocks(bool half, int channels = 8) {
  kirari::lower::test::ModelBuilder m(17);
  const std::int32_t type = half ? kirari::lower::onnx::kFloat16 : kirari::lower::onnx::kFloat;
  m.input("x", {1, channels, 12, 16}, type);
  std::string from = "x";
  for (std::size_t block = 0; block < 2; ++block) {
    const std::string tag = std::to_string(block);
    add_weight(m, "w" + tag, {channels, channels, 3, 3}, half, 81 + (3 * block), 0.15F);
    add_weight(m, "b" + tag, {channels}, half, 82 + (3 * block), 0.1F);
    add_weight(m, "beta" + tag, {1, channels, 1, 1}, half, 83 + (3 * block), 0.4F);
    m.node("Conv", {from, "w" + tag, "b" + tag}, {"c" + tag},
           {kirari::lower::test::attr_ints("pads", {1, 1, 1, 1})});
    m.node("Mul", {"c" + tag, "beta" + tag}, {"s" + tag});
    m.node("Add", {"s" + tag, from}, {"r" + tag});
    m.node("LeakyRelu", {"r" + tag}, {block == 1 ? "y" : "l" + tag},
           {kirari::lower::test::attr_float("alpha", 0.2F)});
    from = "l" + tag;
  }
  m.output("y", type);
  return m;
}

// The first Conv of a DistilDRBA block in small: x [1, 24, 12, 16] → 3 × 3 Conv with stride 2 to 16 channels,
// Relu.
kirari::lower::test::ModelBuilder input_conv(bool half) {
  kirari::lower::test::ModelBuilder m(17);
  const std::int32_t type = half ? kirari::lower::onnx::kFloat16 : kirari::lower::onnx::kFloat;
  m.input("x", {1, 24, 12, 16}, type);
  add_weight(m, "w", {16, 24, 3, 3}, half, 91, 0.2F);
  add_weight(m, "b", {16}, half, 92, 0.1F);
  m.node("Conv", {"x", "w", "b"}, {"c"},
         {kirari::lower::test::attr_ints("strides", {2, 2}),
          kirari::lower::test::attr_ints("pads", {1, 1, 1, 1})});
  m.node("Relu", {"c"}, {"y"});
  m.output("y", type);
  return m;
}

// --- Shipped models ---

// Everything in float, so that only the rewrites play: the constants keep their values.
void to_float(kirari::lower::Graph& graph) {
  using kirari::lower::DataType;
  const auto widen = [](DataType& type) {
    if (type == DataType::F16) type = DataType::F32;
  };
  for (kirari::lower::Tensor& t : graph.tensors) {
    widen(t.type);
    widen(t.value.type);
  }
  for (kirari::lower::Node& node : graph.nodes) {
    if (auto* cast = std::get_if<kirari::lower::CastAttrs>(&node.attrs)) widen(cast->to);
    if (auto* fill = std::get_if<kirari::lower::FillAttrs>(&node.attrs)) widen(fill->type);
  }
}

// GMFSS's fusion takes three levels of images, numbered from 1: each is half the size of the one before.
std::int64_t downscale_of(std::string_view input) {
  if (input.ends_with("_2")) return 2;
  return input.ends_with("_3") ? 4 : 1;
}

// Each output of the shipped model at size × size, before and after the engine's passes: at most 1e-4 of its
// largest value apart, or of 1.
void check_shipped(const std::filesystem::path& file, std::int64_t size) {
  if (!std::filesystem::exists(file)) SKIP("no model: " << file.string());
  CAPTURE(file.string());
  kirari::lower::Graph before = require_value(kirari::lower::load_onnx_file(file));
  to_float(before);
  std::vector<kirari::lower::InputShape> shapes;
  for (const kirari::lower::TensorId id : before.inputs) {
    const kirari::lower::Tensor& input = before.tensors[id];
    kirari::lower::Dims dims = input.dims;
    std::ranges::replace_if(dims, [](std::int64_t d) { return d < 0; }, size / downscale_of(input.name));
    shapes.push_back({.name = input.name, .dims = std::move(dims)});
  }
  require_ok(kirari::lower::infer_shapes(before, shapes));
  std::vector<kirari::lower::NamedValue> inputs;
  for (const kirari::lower::TensorId id : before.inputs)
    inputs.push_back({.name = before.tensors[id].name, .value = smooth_input(before.tensors[id])});
  const std::vector<kirari::lower::Value> want = run_reference(before, inputs);
  for (const bool matrices : {false, true}) {
    CAPTURE(matrices);
    kirari::lower::Graph after = before;
    const vk::net::Target target{.f16_storage = true, .matrix_units = matrices};
    require_ok(vk::net::engine_passes(after, file.filename().string(), true, target, false));
    CHECK(after.nodes.size() < before.nodes.size());
    const std::vector<kirari::lower::Value> got = run_reference(after, inputs);
    REQUIRE(got.size() == want.size());
    for (std::size_t k = 0; k < want.size(); ++k) {
      CAPTURE(before.tensors[before.outputs[k]].name);
      REQUIRE(got[k].dims == want[k].dims);
      double apart = 0.0;
      double largest = 1.0;
      std::size_t not_finite = 0;
      for (std::size_t i = 0; i < want[k].f.size(); ++i) {
        const double w = want[k].f[i];
        const double g = got[k].f[i];
        if (!std::isfinite(w) || !std::isfinite(g)) ++not_finite;
        apart = std::max(apart, std::abs(g - w));
        largest = std::max(largest, std::abs(w));
      }
      CHECK(not_finite == 0);
      CHECK(apart <= 1e-4 * largest);
    }
  }
}

}  // namespace

TEST_CASE("Network: the engine's passes keep the RIFE and SPAN output in float",
          "[vk_backend][net][passes][no_device]") {
  for (const bool matrices : {false, true}) {
    CAPTURE(matrices);
    // In float, only the rewrites play: the difference is that of the order of the sums.
    CHECK(passes_fidelity(rife_like(false), false, matrices) > 100.0);
    CHECK(passes_fidelity(span_like(false), false, matrices) > 100.0);
    CHECK(passes_fidelity(scaled_blocks(false), false, matrices) > 100.0);
  }
}

TEST_CASE("Network: the engine's passes keep the RIFE and SPAN output in float16",
          "[vk_backend][net][passes][no_device]") {
  for (const bool matrices : {false, true}) {
    CAPTURE(matrices);
    // In float16, the fused or rewritten weights are rounded once (pass_fuse.cpp): above the step of an 8-bit
    // image (59 dB), far from a pass defect (under 30 dB).
    CHECK(passes_fidelity(rife_like(true), true, matrices) > 60.0);
    CHECK(passes_fidelity(span_like(true), true, matrices) > 60.0);
    const double scaled = passes_fidelity(scaled_blocks(true), true, matrices);
    CHECK(scaled > 60.0);
    CHECK(scaled < 200.0);  // the fused weights are indeed rounded: the pass played
  }
}

TEST_CASE("Network: the engine's passes rewrite the ConvTranspose, with or without cooperative matrices",
          "[vk_backend][net][passes][no_device]") {
  kirari::lower::Graph graph = kirari::lower::test::build(rife_like(false));
  require_ok(vk::net::engine_passes(graph, "trial", false, {.f16_storage = true, .matrix_units = true}));
  CHECK(kirari::lower::test::count_ops(graph, kirari::lower::OpKind::ConvTranspose) == 0);
  // Without matrices: a single Conv, never phases (they cost a Concat and a DepthToSpace).
  kirari::lower::Graph plain = kirari::lower::test::build(rife_like(false));
  const std::size_t convs = kirari::lower::test::count_ops(plain, kirari::lower::OpKind::Conv);
  const std::size_t concats = kirari::lower::test::count_ops(plain, kirari::lower::OpKind::Concat);
  require_ok(vk::net::engine_passes(plain, "trial", false, {.f16_storage = true, .matrix_units = false}));
  CHECK(kirari::lower::test::count_ops(plain, kirari::lower::OpKind::ConvTranspose) == 0);
  CHECK(kirari::lower::test::count_ops(plain, kirari::lower::OpKind::Conv) == convs + 1);
  CHECK(kirari::lower::test::count_ops(plain, kirari::lower::OpKind::Concat) <= concats);
}

TEST_CASE(
    "Vulkan RIFE: the weights and the computation go to float before the passes, FP16 interfaces unchanged",
    "[vk_backend][net][passes][no_device]") {
  const auto model = scaled_blocks(true, 11);
  const auto before = kirari::lower::test::build(model);
  auto stable = before;
  const vk::net::Target target{.f16_storage = true, .matrix_units = true};
  require_ok(vk::net::engine_passes(stable, "rife_v4.25", true, target));
  REQUIRE(stable.inputs.size() == 1);
  REQUIRE(stable.outputs.size() == 1);
  const auto in = stable.inputs.front();
  const auto out = stable.outputs.front();
  CHECK(stable.tensors[in].name == before.tensors[before.inputs.front()].name);
  CHECK(stable.tensors[out].name == before.tensors[before.outputs.front()].name);
  CHECK(stable.tensors[in].type == kirari::lower::DataType::F16);
  CHECK(stable.tensors[out].type == kirari::lower::DataType::F16);
  for (std::size_t k = 0; k < stable.tensors.size(); ++k) {
    if (k != in && k != out) CHECK(stable.tensors[k].type != kirari::lower::DataType::F16);
  }
  // The same network from another family does not change policy.
  auto other = before;
  require_ok(vk::net::engine_passes(other, "other", true, target));
  CHECK(std::ranges::any_of(other.tensors, [](const kirari::lower::Tensor& t) {
    return t.kind == kirari::lower::TensorKind::Constant && t.type == kirari::lower::DataType::F16;
  }));
}

// The input copied into Nhwc16 (OptimizeOptions::input_nhwc, forced here: lavapipe has no cooperative
// matrices): each variant of the Conv that reads the copy against the interpreter, and the output against
// that of the graph without the copy.
TEST_CASE("Network: an input read by a single Conv goes to Nhwc16", "[vk_backend][net][passes]") {
  NetRig rig = make_net_rig();
  for (const bool half : {false, true}) {
    CAPTURE(half);
    if (half) require_f16(rig);
    const auto type = half ? kirari::lower::DataType::F16 : kirari::lower::DataType::F32;
    const Tolerance tolerance = half ? kFp16 : kFp32;
    const std::vector<kirari::lower::NamedValue> inputs{{"x", test_values(type, {1, 24, 12, 16}, 93)}};
    kirari::lower::Graph plain = kirari::lower::test::build(input_conv(half));
    (void)require_value(kirari::lower::optimize(plain));
    kirari::lower::Graph copied = kirari::lower::test::build(input_conv(half));
    const auto stats = require_value(kirari::lower::optimize(copied, {.input_nhwc = true}));
    CHECK(stats.input_copies == 1);
    REQUIRE(copied.nodes.size() == 2);
    REQUIRE(copied.nodes[0].op == kirari::lower::OpKind::Identity);
    const kirari::lower::TensorId x = copied.nodes[1].inputs[kirari::lower::kConvX];
    CHECK(copied.tensors[x].layout == kirari::lower::Layout::Nhwc16);
    const std::vector<kirari::lower::Value> want = run_on_device(rig, plain, inputs);
    const std::vector<vk::net::KernelChoice> defaults =
        require_value(vk::net::default_choices(copied, rig.target));
    const auto options = require_value(vk::net::candidates(copied, 1, rig.target));
    for (const vk::net::KernelChoice& option : options) {
      INFO("variant " << option.variant);
      std::vector<vk::net::KernelChoice> choices = defaults;
      choices[1] = option;
      check_graph(rig, copied, inputs, tolerance, choices);
      const std::vector<kirari::lower::Value> got = run_on_device(rig, copied, inputs, choices);
      REQUIRE(got.size() == 1);
      require_close(got[0], want[0], tolerance, "without the copy");
    }
  }
}

// An input that the caller can write in Nhwc16 (nhwc_input), of 24 channels: taken so with cooperative
// matrices and on NVIDIA's driver, where a kernel reads it by vec4; elsewhere it stays in planes, which the
// direct kernel reads. The Conv is alone in the graph either way: no copy.
TEST_CASE("Network: a narrow input is taken in Nhwc16 where a kernel reads it so",
          "[vk_backend][net][passes]") {
  const auto input_layout = [](const vk::net::Target& target) {
    kirari::lower::Graph graph = kirari::lower::test::build(input_conv(true));
    require_ok(vk::net::engine_passes(graph, "trial", true, target, true, true));
    CHECK(graph.nodes.size() == 1);
    return graph.tensors[graph.inputs[0]].layout;
  };
  CHECK(input_layout({.f16_storage = true}) == kirari::lower::Layout::Nchw);
  CHECK(input_layout({.f16_storage = true, .nvidia_tiles = true}) == kirari::lower::Layout::Nhwc16);
  CHECK(input_layout({.f16_storage = true, .matrix_units = true}) == kirari::lower::Layout::Nhwc16);
}

TEST_CASE("Network: the engine's passes keep the output of the shipped SPANs", "[vk_backend][net][passes]") {
  constexpr std::array<std::string_view, 4> kFiles{
      "2x_AnimeJaNai_HD_V3.1Sharp1_Performance_SPANF3_b5f48_unshuffle_fp16.onnx",
      "2x_AnimeJaNai_HD_V3.1Sharp1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx",
      "2x_AnimeJaNai_HD_V3.1_Performance_SPANF3_b5f48_unshuffle_fp16.onnx",
      "2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx"};
  const std::filesystem::path folder = std::filesystem::path(KIRARI_SPAN_MODEL).parent_path();
  for (const std::string_view file : kFiles) check_shipped(folder / file, 16);
}

// The smallest frames that these two networks take.
TEST_CASE("Network: the engine's passes keep the output of the shipped GMFSS pair",
          "[vk_backend][net][passes][gmfss]") {
  check_shipped(std::filesystem::path(KIRARI_GMFSS_MODEL_DIR) / "gmfss_fortuna_union_pair.onnx", 64);
}

TEST_CASE("Network: the engine's passes keep the output of the shipped GMFSS fusion",
          "[vk_backend][net][passes][gmfss]") {
  check_shipped(std::filesystem::path(KIRARI_GMFSS_MODEL_DIR) / "gmfss_fortuna_union_fusion.onnx", 32);
}
