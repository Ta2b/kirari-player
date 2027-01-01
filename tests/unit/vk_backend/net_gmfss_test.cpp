// GMFlow's transformer (GMFSS's "pair" graph, tools/gmfss/export_gmfss.py) on the Vulkan engine: each of its
// operations against the interpreter in float, then the whole pair, which lowers without refusal and, as a
// hidden test, runs on the device against the interpreter. Without the model (KIRARI_GMFSS_MODEL_DIR), these
// last two are skipped.
//   kirari_vk_backend_tests "[.gmfss_pair]"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "../lower/onnx_builder.h"
#include "gpu/vulkan/backend/net/build.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/net/mat_mul_matrix.h"
#include "kernels/ref/half.h"
#include "kernels/spec/gmfss.h"
#include "kernels/spec/rife.h"
#include "lower/graph.h"
#include "lower/import.h"
#include "lower/memory_plan.h"
#include "lower/ops.h"
#include "lower/passes.h"
#include "lower/shape.h"
#include "net_rig.h"
#include "test_models.h"

using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;
using kirari::lower::test::attr_float;
using kirari::lower::test::attr_int;
using kirari::lower::test::attr_ints;
using kirari::lower::test::ModelBuilder;
using kirari::lower::test::tensor_f16;
using kirari::lower::test::tensor_f32;
using kirari::lower::test::tensor_i64;

namespace {

namespace fs = std::filesystem;

using Dims = std::vector<std::int64_t>;

// The optimized model, its inputs of deterministic values in [lo, hi[, against the interpreter.
void check_model(const ModelBuilder& m, const std::vector<std::pair<std::string, Dims>>& inputs,
                 float lo = -1.0F, float hi = 1.0F, Tolerance tolerance = kFp32) {
  NetRig rig = make_net_rig();
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(m.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  std::vector<kirari::lower::NamedValue> values;
  std::size_t seed = 21;
  for (const auto& [name, dims] : inputs)
    values.push_back({name, test_values(kirari::lower::DataType::F32, dims, seed++, lo, hi)});
  check_graph(rig, graph, values, tolerance);
}

// The pair at 256 × 192 (the bench of the second batch), engine passes played. In float16, the Casts between
// floats stay for the interpreter, which requires equal types; in float, everything is float and they
// disappear.
kirari::lower::Graph pair_graph(const NetRig& rig, bool fp16) {
  const fs::path model = fs::path(KIRARI_GMFSS_MODEL_DIR) / "gmfss_fortuna_union_pair.onnx";
  if (!fs::exists(model)) SKIP("no GMFSS pair: " << model.string());
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx_file(model));
  const std::vector<kirari::lower::InputShape> shapes{{.name = "frames", .dims = {1, 6, 192, 256}}};
  require_ok(kirari::lower::infer_shapes(graph, shapes));
  require_ok(vk::net::engine_passes(graph, "gmfss_pair", fp16, rig.target, !fp16));
  // The Casts of a boolean to float16 (metricnet's comparisons) keep their target: in float, the interpreter,
  // which reads the attribute types again, must read float there too.
  for (kirari::lower::Node& node : graph.nodes) {
    auto* cast = std::get_if<kirari::lower::CastAttrs>(&node.attrs);
    if (!fp16 && cast != nullptr && cast->to == kirari::lower::DataType::F16)
      cast->to = kirari::lower::DataType::F32;
  }
  return graph;
}

}  // namespace

TEST_CASE("GMFSS: MatMul with broadcast batches", "[vk_backend][net][gmfss]") {
  {
    ModelBuilder m;
    m.input("x", {2, 3, 5, 7}).weight("w", {3, 7, 4}, weights(84, 31));
    m.node("MatMul", {"x", "w"}, {"y"}).output("y");
    check_model(m, {{"x", {2, 3, 5, 7}}});
  }
  {
    ModelBuilder m;
    m.input("x", {2, 1, 5, 6}).input("z", {1, 3, 6, 4});
    m.node("MatMul", {"x", "z"}, {"y"}).output("y");
    check_model(m, {{"x", {2, 1, 5, 6}}, {"z", {1, 3, 6, 4}}});
  }
  {
    // GMFlow's attention: (batch, tokens, channels) × (batch, channels, tokens).
    ModelBuilder m;
    m.input("q", {2, 48, 32}).input("k", {2, 32, 48});
    m.node("MatMul", {"q", "k"}, {"y"}).output("y");
    check_model(m, {{"q", {2, 48, 32}}, {"k", {2, 32, 48}}});
  }
}

TEST_CASE("GMFSS: MatMul by rows of four, two or one values, in order or by tiles",
          "[vk_backend][net][gmfss]") {
  struct Product {
    std::int64_t rows, terms, columns;
  };
  // A tile holds 16 rows and 16 invocations along them: the first three fill more than one, by 19, 17 and 19.
  for (const Product& p : {Product{37, 8, 76}, {33, 6, 34}, {20, 5, 19}, {3, 8, 76}, {37, 8, 24}}) {
    for (const auto type : {kirari::lower::DataType::F32, kirari::lower::DataType::F16}) {
      INFO(p.rows << " x " << p.terms << " x " << p.columns << ", "
                  << (type == kirari::lower::DataType::F16 ? "float16" : "float32"));
      const bool half = type == kirari::lower::DataType::F16;
      const std::int32_t stored = half ? kirari::lower::onnx::kFloat16 : kirari::lower::onnx::kFloat;
      const Dims a{2, 1, p.rows, p.terms};
      const Dims b{1, 3, p.terms, p.columns};
      ModelBuilder m;
      m.input("x", a, stored).input("z", b, stored).node("MatMul", {"x", "z"}, {"y"}).output("y", stored);
      kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(m.bytes()));
      require_ok(kirari::lower::infer_shapes(graph));
      const std::vector<kirari::lower::NamedValue> values{{"x", test_values(type, a, 51)},
                                                          {"z", test_values(type, b, 52)}};
      NetRig rig = make_net_rig();
      check_graph(rig, graph, values, half ? kFp16 : kFp32);
    }
  }
}

TEST_CASE("MatMul on cooperative matrices: factors that fill no tile, broadcast batches",
          "[vk_backend][net][gmfss][matrix_product]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  struct Product {
    std::int64_t rows, terms, columns;
  };
  for (const Product& p :
       {Product{64, 32, 64}, {112, 192, 112}, {16, 16, 16}, {135, 140, 132}, {70, 36, 20}, {17, 100, 192}}) {
    INFO(p.rows << " x " << p.terms << " x " << p.columns);
    const auto type = kirari::lower::DataType::F16;
    const Dims a{2, 1, p.rows, p.terms}, b{1, 3, p.terms, p.columns};
    ModelBuilder m;
    m.input("x", a, kirari::lower::onnx::kFloat16).input("z", b, kirari::lower::onnx::kFloat16);
    m.node("MatMul", {"x", "z"}, {"y"}).output("y", kirari::lower::onnx::kFloat16);
    kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(m.bytes()));
    require_ok(kirari::lower::infer_shapes(graph));
    const std::vector<vk::net::KernelChoice> options =
        require_value(vk::net::candidates(graph, 0, rig.target));
    if (options.size() < 2) SKIP("no float16 matrices on " << rig.context->caps().device_name);
    CHECK(options[1].variant == vk::net::detail::kMatrixProduct);
    const std::vector<kirari::lower::NamedValue> inputs{{"x", test_values(type, a, 51)},
                                                        {"z", test_values(type, b, 52)}};
    const std::vector<kirari::lower::Value> want = run_reference(graph, inputs);
    vk::net::Program program = require_value(vk::net::lower(graph, std::vector{options[1]}, rig.target));
    const auto got = run_program(rig, graph, std::move(program), inputs, std::chrono::seconds(60));
    REQUIRE(got.size() == want.size());
    require_close(got[0], want[0], kFp16, "product");
  }
  release_pipelines(rig);
}

TEST_CASE("GMFSS: Softmax, LayerNormalization, InstanceNormalization", "[vk_backend][net][gmfss]") {
  // Rows longer than the group (300 > 256), then an inner axis.
  for (const std::int64_t axis : {-1, 1}) {
    ModelBuilder m;
    m.input("x", {2, 3, 4, 300}).node("Softmax", {"x"}, {"y"}, {attr_int("axis", axis)}).output("y");
    check_model(m, {{"x", {2, 3, 4, 300}}}, -4.0F, 4.0F);
    // Beyond 88, exp overflows in float: only the shift by the maximum holds.
    check_model(m, {{"x", {2, 3, 4, 300}}}, -100.0F, 100.0F);
  }
  {
    ModelBuilder m;
    m.input("x", {1, 50, 128}).weight("s", {128}, weights(128, 32)).weight("b", {128}, weights(128, 33));
    m.node("LayerNormalization", {"x", "s", "b"}, {"y"},
           {attr_int("axis", -1), attr_float("epsilon", 1e-5F)});
    m.output("y");
    check_model(m, {{"x", {1, 50, 128}}}, -2.0F, 3.0F);
    // A mean far from zero: E[x²] − E[x]² would lose the variance, two passes keep it. The float input around
    // 1000 is only accurate to 6e-5, that is 7e-5 after division by the standard deviation (0.87): the
    // absolute margin takes it into account, a one-pass variance strays from it by 1e-2 and more.
    check_model(m, {{"x", {1, 50, 128}}}, 1000.0F, 1003.0F, {.rtol = 1e-4F, .atol = 2e-4F});
  }
  {
    // Two axes normalized together, without bias.
    ModelBuilder m;
    m.input("x", {2, 3, 6, 7}).weight("s", {6, 7}, weights(42, 34));
    m.node("LayerNormalization", {"x", "s"}, {"y"}, {attr_int("axis", 2)}).output("y");
    check_model(m, {{"x", {2, 3, 6, 7}}});
  }
  for (const Dims& dims : {Dims{2, 4, 9, 31}, Dims{2, 4, 300}}) {
    ModelBuilder m;
    m.input("x", dims).weight("s", {4}, weights(4, 35)).weight("b", {4}, weights(4, 36));
    m.node("InstanceNormalization", {"x", "s", "b"}, {"y"}, {attr_float("epsilon", 1e-5F)}).output("y");
    check_model(m, {{"x", dims}}, -1.0F, 2.0F);
  }
}

// GMFlow's backbone: Conv, InstanceNormalization, Relu. A Conv's output in Nhwc16 keeps its layout through
// the normalization, up to the next Conv; at 20 channels, the second tile has twelve lanes that nothing
// reads.
TEST_CASE("GMFSS: InstanceNormalization between two Convs, in Nhwc16", "[vk_backend][net][gmfss]") {
  for (const std::int64_t channels : {16, 20}) {
    INFO(channels << " channels");
    const auto count = static_cast<std::size_t>(channels);
    ModelBuilder m;
    m.input("x", {2, 3, 9, 31})
        .weight("w1", {channels, 3, 3, 3}, weights(count * 27, 37))
        .weight("s", {channels}, weights(count, 38))
        .weight("b", {channels}, weights(count, 39))
        .weight("w2", {8, channels, 1, 1}, weights(count * 8, 40))
        .node("Conv", {"x", "w1"}, {"c"}, {attr_ints("pads", {1, 1, 1, 1})})
        .node("InstanceNormalization", {"c", "s", "b"}, {"i"}, {attr_float("epsilon", 1e-5F)})
        .node("Relu", {"i"}, {"r"})
        .node("Conv", {"r", "w2"}, {"y"})
        .output("y");
    kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(m.bytes()));
    require_ok(kirari::lower::infer_shapes(graph));
    (void)require_value(kirari::lower::optimize(graph));
    for (const kirari::lower::Node& node : graph.nodes) {
      if (node.op != kirari::lower::OpKind::InstanceNormalization) continue;
      CHECK(graph.tensors[node.inputs[0]].layout == kirari::lower::Layout::Nhwc16);
      CHECK(graph.tensors[node.outputs[0]].layout == kirari::lower::Layout::Nhwc16);
    }
    check_model(m, {{"x", {2, 3, 9, 31}}});
  }
}

namespace {

// How the block of residual_block ends: the normalization alone, then with what follows it in GMFlow.
enum class BlockEnd { Norm, NormRelu, NormReluAddRelu, NormAddRelu };

// The end of a residual block in float16: a Conv around `bias`, normalized, what the block started from added
// or not.
kirari::lower::Graph residual_block(std::int64_t channels, std::int64_t h, std::int64_t w, BlockEnd end,
                                    float bias) {
  const auto count = static_cast<std::size_t>(channels);
  const std::int32_t half = kirari::lower::onnx::kFloat16;
  ModelBuilder m;
  m.input("x", {2, channels, h, w}, half)
      .initializer(tensor_f16("w1", {channels, channels, 1, 1}, weights(count * count, 41)))
      .initializer(tensor_f16("w2", {channels, channels, 3, 3}, weights(count * count * 9, 42)))
      .initializer(tensor_f16("b2", {channels}, std::vector<float>(count, bias)))
      .initializer(tensor_f16("s", {channels}, weights(count, 43)))
      .initializer(tensor_f16("b", {channels}, weights(count, 44)))
      .initializer(tensor_f16("w3", {8, channels, 1, 1}, weights(count * 8, 45)))
      .node("Conv", {"x", "w1"}, {"r"})
      .node("Conv", {"r", "w2", "b2"}, {"c"}, {attr_ints("pads", {1, 1, 1, 1})})
      .node("InstanceNormalization", {"c", "s", "b"}, {"n"}, {attr_float("epsilon", 1e-5F)});
  std::string_view last = "n";
  if (end == BlockEnd::NormRelu || end == BlockEnd::NormReluAddRelu) {
    m.node("Relu", {last}, {"a"});
    last = "a";
  }
  if (end == BlockEnd::NormReluAddRelu || end == BlockEnd::NormAddRelu) {
    m.node("Add", {"r", last}, {"p"}).node("Relu", {"p"}, {"q"});
    last = "q";
  }
  m.node("Conv", {last, "w3"}, {"y"}).output("y", half);
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(m.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  return graph;
}

}  // namespace

// A pixel of 12 lines (96 channels) does not divide a group of 256; at 20 channels, 12 of the 32 stored are
// padding; a bias of 20 takes the mean far from zero.
TEST_CASE("GMFSS: InstanceNormalization by lines, with the nodes that follow", "[vk_backend][net][gmfss]") {
  const std::int64_t channels = GENERATE(16, 20, 64, 96);
  const BlockEnd end =
      GENERATE(BlockEnd::Norm, BlockEnd::NormRelu, BlockEnd::NormReluAddRelu, BlockEnd::NormAddRelu);
  const float bias = GENERATE(0.0F, 20.0F);
  const std::int64_t width = GENERATE(5, 131);
  INFO(channels << " channels, end " << static_cast<int>(end) << ", bias " << bias << ", width " << width);
  NetRig rig = make_net_rig();
  if (!rig.target.f16_math) SKIP("no float16 arithmetic on this device");
  const kirari::lower::Graph graph = residual_block(channels, 9, width, end, bias);
  const vk::net::Program program = require_value(
      vk::net::lower(graph, require_value(vk::net::default_choices(graph, rig.target)), rig.target));
  std::map<std::string, int> shaders;
  for (const vk::net::Dispatch& d : program.dispatches) ++shaders[d.shader];
  // Small images (runs == 1) use the fused single-pass dispatch (1); larger ones use 3.
  CHECK((shaders["net_instance_norm_f16"] == 1 || shaders["net_instance_norm_f16"] == 3));
  CHECK(shaders["net_unary_f16"] == 0);
  CHECK(shaders["net_binary_f16"] == 0);
  const std::vector<kirari::lower::NamedValue> values{
      {"x", test_values(kirari::lower::DataType::F16, {2, channels, 9, width}, 46)}};
  check_graph(rig, graph, values, kFp16);
}

namespace {

// The flow of GMFlow's matchings over a row of tokens: a softmax weighs positions, minus the token's own.
// neighbours: 0, every position of the row, all in float16 (the global matching); otherwise as many around
// the token, a sum in float behind a softmax in float16 (the local one).
struct Matching {
  ModelBuilder model{17};
  kirari::lower::Value scores;
  std::vector<double> flow;  // in double, on the same scores
};

Matching matching(std::int64_t tokens, std::int64_t neighbours) {
  const bool local = neighbours > 0;
  const std::int64_t count = local ? neighbours : tokens;
  Matching m;
  std::vector<float> positions;
  std::vector<float> own;
  m.scores = {.type = kirari::lower::DataType::F16, .dims = {local ? tokens : 1, local ? 1 : tokens, count}};
  for (std::int64_t t = 0; t < tokens; ++t) {
    const double shift = 5.0 * std::sin(static_cast<double>(t));  // the motion of this token
    double sum = 0.0;
    double weighed = 0.0;
    for (std::int64_t k = 0; k < count; ++k) {
      const std::int64_t position = local ? t + k - count / 2 : k;
      const double away = static_cast<double>(position - t) - shift;
      const float score = kirari::kernels::ref::half_to_float(
          kirari::kernels::ref::float_to_half(static_cast<float>(-0.5 * away * away)));
      m.scores.f.push_back(score);
      sum += std::exp(static_cast<double>(score));
      weighed += std::exp(static_cast<double>(score)) * static_cast<double>(position);
      if (local || t == 0) positions.push_back(static_cast<float>(position));
    }
    own.push_back(static_cast<float>(t));
    m.flow.push_back(weighed / sum - static_cast<double>(t));
  }
  const Dims at{local ? tokens : 1, count, 1};
  const auto weight = [&](std::string_view name, const Dims& dims, const std::vector<float>& values) {
    m.model.initializer(local ? tensor_f32(name, dims, values) : tensor_f16(name, dims, values));
  };
  m.model.input("scores", m.scores.dims, kirari::lower::onnx::kFloat16);
  weight("positions", at, positions);
  weight("own", {1, 1, 1, tokens}, own);
  m.model.ints("shape", {1, 1, tokens, 1}).node("Softmax", {"scores"}, {"half"}, {attr_int("axis", -1)});
  if (local) m.model.node("Cast", {"half"}, {"weights"}, {attr_int("to", kirari::lower::onnx::kFloat)});
  m.model.node("MatMul", {local ? "weights" : "half", "positions"}, {"sum"})
      .node("Reshape", {"sum", "shape"}, {"column"})
      .node("Transpose", {"column"}, {"row"}, {attr_ints("perm", {0, 1, 3, 2})})
      .node("Sub", {"row", "own"}, {"flow"})
      .output("flow");
  return m;
}

}  // namespace

TEST_CASE("GMFSS: a flow stays precise far from the origin", "[vk_backend][net][gmfss]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  struct Row {
    std::int64_t tokens;
    std::int64_t neighbours;
    double before;  // the largest gap, in cells: at least this as exported, at most that after the passes
    double after;
  };
  // A row at 1080p and at 4K for the local matching. The global one keeps its weights in float16: the local
  // one corrects what they lose.
  for (const Row& row : {Row{.tokens = 240, .neighbours = 81, .before = 0.03, .after = 0.001},
                         Row{.tokens = 480, .neighbours = 81, .before = 0.1, .after = 0.001},
                         Row{.tokens = 300, .neighbours = 0, .before = 0.15, .after = 0.1}}) {
    const Matching m = matching(row.tokens, row.neighbours);
    const auto worst = [&](const kirari::lower::Graph& graph) {
      const std::vector<kirari::lower::NamedValue> inputs{{.name = "scores", .value = m.scores}};
      const std::vector<kirari::lower::Value> out = run_on_device(rig, graph, inputs);
      REQUIRE(out.at(0).f.size() == m.flow.size());
      double gap = 0.0;
      for (std::size_t t = 0; t < m.flow.size(); ++t)
        gap = std::max(gap, std::abs(static_cast<double>(out[0].f[t]) - m.flow[t]));
      return gap;
    };
    kirari::lower::Graph plain = require_value(kirari::lower::load_onnx(m.model.bytes()));
    require_ok(kirari::lower::infer_shapes(plain));
    kirari::lower::Graph graph = plain;
    (void)require_value(kirari::lower::optimize(plain));
    require_ok(vk::net::engine_passes(graph, "gmfss_pair", true, rig.target));
    INFO(row.tokens << " tokens, " << row.neighbours << " neighbours");
    CHECK(worst(plain) > row.before);
    CHECK(worst(graph) < row.after);
  }
}

TEST_CASE("GMFSS: Erf", "[vk_backend][net][gmfss]") {
  ModelBuilder m;
  m.input("x", {1, 3, 9, 40}).node("Erf", {"x"}, {"y"}).output("y");
  check_model(m, {{"x", {1, 3, 9, 40}}}, -3.0F, 3.0F);
}

// GMFlow's windows beyond rank 4 (net_strided.comp): partition by rank-6 Reshape and Transpose, unfolding of
// the 3 × 3 neighbourhoods by two Gathers of affine indices, broadcast product and rank-7 sum, Softmax on an
// inner axis of rank 7.
TEST_CASE("GMFSS: ranks 5 to 7 and Gather of affine indices", "[vk_backend][net][gmfss]") {
  {
    ModelBuilder m;
    m.input("x", {1, 8, 6, 8}).ints("six", {1, 8, 2, 3, 2, 4}).ints("four", {4, 8, 3, 4});
    m.node("Reshape", {"x", "six"}, {"r"});
    m.node("Transpose", {"r"}, {"t"}, {attr_ints("perm", {0, 2, 4, 1, 3, 5})});
    m.node("Reshape", {"t", "four"}, {"y"}).output("y");
    check_model(m, {{"x", {1, 8, 6, 8}}});
  }
  {
    // Indices [k][y] = k + y: row y of window k, on an image bordered by 1.
    ModelBuilder m;
    m.input("x", {2, 3, 7, 9});
    std::vector<std::int64_t> rows;
    std::vector<std::int64_t> cols;
    for (std::int64_t k = 0; k < 3; ++k) {
      for (std::int64_t y = 0; y < 5; ++y) rows.push_back(k + y);
      for (std::int64_t x = 0; x < 7; ++x) cols.push_back(k + x);
    }
    m.initializer(tensor_i64("rows", {3, 5}, rows)).initializer(tensor_i64("cols", {3, 7}, cols));
    m.node("Gather", {"x", "rows"}, {"g"}, {attr_int("axis", 2)});  // 2 × 3 × 3 × 5 × 9
    m.node("Gather", {"g", "cols"}, {"y"}, {attr_int("axis", 4)});  // 2 × 3 × 3 × 5 × 3 × 7
    m.output("y");
    check_model(m, {{"x", {2, 3, 7, 9}}});
  }
  {
    ModelBuilder m;
    m.input("x", {2, 1, 9, 2, 2, 3, 4}).input("z", {2, 2, 9, 1, 1, 3, 4}).ints("axes", {2});
    m.node("Softmax", {"x"}, {"s"}, {attr_int("axis", 2)});
    m.node("Mul", {"s", "z"}, {"p"});
    m.node("ReduceSum", {"p", "axes"}, {"y"}, {attr_int("keepdims", 0)}).output("y");
    check_model(m, {{"x", {2, 1, 9, 2, 2, 3, 4}}, {"z", {2, 2, 9, 1, 1, 3, 4}}}, -3.0F, 3.0F);
  }
}

// The Concat of GMFlow's window coordinates, too large for folding from 1080p on: two images stacked on a new
// last axis, then inputs of different lengths on the first, an inner and the last axis of ranks 5 and 6.
TEST_CASE("GMFSS: Concat of ranks 5 and 6", "[vk_backend][net][gmfss]") {
  {
    ModelBuilder m;
    m.input("x", {4, 3, 5, 6}).input("z", {4, 3, 5, 6}).ints("last", {4}).ints("pairs", {12, 30, 2});
    m.node("Unsqueeze", {"x", "last"}, {"x5"}).node("Unsqueeze", {"z", "last"}, {"z5"});
    m.node("Concat", {"x5", "z5"}, {"c"}, {attr_int("axis", -1)});
    m.node("Reshape", {"c", "pairs"}, {"y"}).output("y");
    check_model(m, {{"x", {4, 3, 5, 6}}, {"z", {4, 3, 5, 6}}});
  }
  for (const auto& [base, axis] : {std::pair{Dims{2, 3, 4, 2, 5}, 0}, std::pair{Dims{2, 3, 4, 2, 5}, 2},
                                   std::pair{Dims{2, 3, 4, 2, 5}, 4}, std::pair{Dims{2, 1, 3, 2, 2, 5}, 3}}) {
    INFO("rank " << base.size() << ", axis " << axis);
    ModelBuilder m;
    std::vector<std::pair<std::string, Dims>> inputs;
    std::int64_t length = 0;
    for (const std::int64_t extent : {1, 3, 2}) {
      Dims dims = base;
      dims[static_cast<std::size_t>(axis)] = extent;
      length += extent;
      inputs.emplace_back("x" + std::to_string(extent), dims);
      m.input(inputs.back().first, dims);
      // Written by a node, a contiguous slice goes straight into the output (net/alias.h).
      m.node("Add", {inputs.back().first, inputs.back().first}, {"t" + std::to_string(extent)});
    }
    Dims flat{1};
    for (std::size_t k = 0; k < base.size(); ++k)
      flat[0] *= k == static_cast<std::size_t>(axis) ? length : base[k];
    m.node("Concat", {"t1", "x3", "t2"}, {"c"}, {attr_int("axis", axis)});
    m.ints("flat", flat).node("Reshape", {"c", "flat"}, {"y"}).output("y");
    check_model(m, inputs);
  }
}

// metricnet's threshold (Greater then Cast to a float) and the constant mask of the attention (Where).
TEST_CASE("GMFSS: comparison followed by a Cast, Where of a constant condition", "[vk_backend][net][gmfss]") {
  {
    ModelBuilder m;
    m.input("x", {1, 6, 10}).input("z", {1, 1, 10});
    m.node("Greater", {"x", "z"}, {"g"});
    m.node("Cast", {"g"}, {"y"}, {attr_int("to", kirari::lower::onnx::kFloat)}).output("y");
    check_model(m, {{"x", {1, 6, 10}}, {"z", {1, 1, 10}}});
  }
  for (const bool scalar_first : {true, false}) {
    ModelBuilder m;
    m.input("x", {2, 5, 9});
    std::vector<std::int64_t> cond(45);
    for (std::size_t k = 0; k < cond.size(); ++k) cond[k] = (k % 3 == 0) ? 1 : 0;
    m.initializer(tensor_i64("cond", {5, 9}, cond));
    m.initializer(tensor_f32("fill", {}, std::vector<float>{-100.0F}));
    if (scalar_first) {
      m.node("Where", {"cond", "fill", "x"}, {"y"});
    } else {
      m.node("Where", {"cond", "x", "fill"}, {"y"});
    }
    m.output("y");
    check_model(m, {{"x", {2, 5, 9}}});
  }
}

// A comparison read by a Cast that is not the next node: the comparison writes into the Cast's output, whose
// place must then be reserved from the comparison on. Otherwise the memory plan gives it the place of a
// tensor computed in between (t here), which overwrites the mask before the Mul reads it.
ModelBuilder compare_then_cast_later() {
  ModelBuilder m;
  m.input("x", {1, 4, 8, 8});
  m.initializer(tensor_f32("k", {}, std::vector<float>{0.25F}));
  m.node("Relu", {"x"}, {"a"});
  m.node("Greater", {"a", "k"}, {"g"});
  m.node("Sigmoid", {"x"}, {"t"});
  m.node("Tanh", {"t"}, {"u"});
  m.node("Cast", {"g"}, {"c"}, {attr_int("to", kirari::lower::onnx::kFloat)});
  m.node("Mul", {"c", "u"}, {"y"}).output("y");
  return m;
}

TEST_CASE("GMFSS: comparison read by a later Cast keeps its place in the memory plan",
          "[vk_backend][net][gmfss]") {
  namespace lw = kirari::lower;
  lw::Graph graph = require_value(lw::load_onnx(compare_then_cast_later().bytes()));
  require_ok(lw::infer_shapes(graph));
  (void)require_value(lw::optimize(graph));
  const auto index_of = [&](lw::OpKind op) {
    const auto found = std::ranges::find_if(graph.nodes, [&](const lw::Node& n) { return n.op == op; });
    REQUIRE(found != graph.nodes.end());
    return static_cast<std::size_t>(found - graph.nodes.begin());
  };
  const std::size_t compare = index_of(lw::OpKind::Greater);
  const std::size_t cast = index_of(lw::OpKind::Cast);
  REQUIRE(cast > compare + 1);  // a node in between: the case to cover
  const lw::TensorId mask = graph.nodes[compare].outputs[0];
  const lw::TensorId cast_out = graph.nodes[cast].outputs[0];

  const vk::net::Target target{.storage_alignment = 256};
  const auto choices = require_value(vk::net::default_choices(graph, target));
  const vk::net::Program program = require_value(vk::net::lower(graph, choices, target));
  const lw::MemoryPlan plan = require_value(lw::plan_memory(graph, 256, program.aliases));
  const auto place = [&](lw::TensorId id) {
    return std::ranges::find_if(plan.allocations, [&](const lw::Allocation& a) { return a.tensor == id; });
  };
  // The boolean, never written, has no place of its own; the Cast's output lives from the comparison on.
  CHECK(place(mask) == plan.allocations.end());
  const auto out = place(cast_out);
  REQUIRE(out != plan.allocations.end());
  CHECK(out->first <= compare);
  for (const lw::Allocation& other : plan.allocations) {
    if (other.tensor == cast_out || other.last < compare || other.first > out->last) continue;
    INFO(graph.tensors[other.tensor].name << " shares the place of the Cast's output");
    CHECK((other.offset + other.bytes <= out->offset || out->offset + out->bytes <= other.offset));
  }

  check_model(compare_then_cast_later(), {{"x", {1, 4, 8, 8}}});
}

// The computed attention masks at 1080p: booleans stored as 0 and 1, read by Not, And, Where and Tile.
TEST_CASE("GMFSS: computed booleans read by Not, And, Where and Tile", "[vk_backend][net][gmfss]") {
  namespace onnx = kirari::lower::onnx;
  {
    // The mask of the shifted windows: Equal, Not, Cast to boolean, Where of a scalar.
    ModelBuilder m;
    m.input("x", {2, 6, 10}).input("z", {1, 6, 1});
    m.initializer(tensor_f32("fill", {}, std::vector<float>{-100.0F}));
    m.node("Greater", {"x", "z"}, {"g"});
    m.node("Not", {"g"}, {"n"});
    m.node("Cast", {"n"}, {"c"}, {attr_int("to", onnx::kBool)});
    m.node("Where", {"c", "fill", "x"}, {"y"}).output("y");
    check_model(m, {{"x", {2, 6, 10}}, {"z", {1, 6, 1}}});
  }
  {
    // The borders of the local correlation: two bounds joined by And, then Not and Cast to a float.
    ModelBuilder m;
    m.input("x", {2, 7, 9}).input("lo", {1, 1, 9}).input("hi", {2, 7, 1});
    m.node("GreaterOrEqual", {"x", "lo"}, {"a"});
    m.node("Less", {"x", "hi"}, {"b"});
    m.node("And", {"a", "b"}, {"ab"});
    m.node("Not", {"ab"}, {"n"});
    m.node("Cast", {"n"}, {"y"}, {attr_int("to", onnx::kFloat)}).output("y");
    check_model(m, {{"x", {2, 7, 9}}, {"lo", {1, 1, 9}}, {"hi", {2, 7, 1}}});
  }
  {
    // The mask repeated for each head: Tile of a float, then of a boolean before its Cast.
    ModelBuilder m;
    m.input("x", {3, 4, 5}).input("z", {3, 1, 5}).ints("reps", {2, 1, 3});
    m.node("Tile", {"x", "reps"}, {"t"}).output("t");
    m.node("Equal", {"x", "z"}, {"e"});
    m.node("Tile", {"e", "reps"}, {"te"});
    m.node("Cast", {"te"}, {"y"}, {attr_int("to", onnx::kFloat)}).output("y");
    check_model(m, {{"x", {3, 4, 5}}, {"z", {3, 1, 5}}});
  }
}

TEST_CASE("GMFSS: the pair lowers without a refusal", "[vk_backend][net][gmfss]") {
  NetRig rig = make_net_rig();
  // In float, then in float16 (the Casts between floats stay).
  const bool fp16 = GENERATE(false, true);
  const kirari::lower::Graph graph = pair_graph(rig, fp16);
  // Each refusal, one per operator: the list of what is still missing.
  std::map<std::string, std::string> refused;
  vk::net::Lowerer lowerer(graph, rig.target);
  for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
    const std::string op(kirari::lower::name(graph.nodes[k].op));
    auto options = vk::net::candidates(graph, k, rig.target);
    if (!options) {
      refused.emplace(op, describe(options.error()));
      continue;
    }
    if (auto ok = lowerer.node(k, options->front()); !ok) refused.emplace(op, describe(ok.error()));
  }
  for (const auto& [op, why] : refused) UNSCOPED_INFO(op << ": " << why);
  CHECK(refused.empty());
}

// GMFlow's position encodings: Sin and Cos, the argument outside [-π, π] included.
TEST_CASE("GMFSS: Sin and Cos of the position encodings", "[vk_backend][net][gmfss]") {
  ModelBuilder m;
  m.input("x", {2, 8, 12});
  m.initializer(tensor_f32("k", {}, std::vector<float>{20.0F}));
  m.node("Mul", {"x", "k"}, {"a"});
  m.node("Sin", {"a"}, {"s"}).output("s");
  m.node("Cos", {"a"}, {"c"}).output("c");
  check_model(m, {{"x", {2, 8, 12}}});
}

// The two production graphs at the padded sizes the player asks for (chain_gmfss.cpp), 720p, 1080p, 1440p and
// 4K of work: the attention masks and the window coordinates of GMFlow, folded at 256 × 192, exceed the
// folding bound from 1080p on and must be lowered, the masks as booleans stored as 0 and 1, the coordinates
// as a rank-5 Concat.
TEST_CASE("GMFSS: pair and fusion lower without a refusal at every work size", "[vk_backend][net][gmfss]") {
  NetRig rig = make_net_rig();
  struct Work {
    int width;
    int height;
  };
  const Work work = GENERATE(Work{1280, 720}, Work{1920, 1080}, Work{2560, 1440}, Work{3840, 2160});
  const bool fusion = GENERATE(false, true);
  const auto g = kirari::kernels::rife_geometry(work.width, work.height, kirari::kernels::kGmfssAlign);
  INFO((fusion ? "fusion" : "pair") << " at " << g.padded_width << "x" << g.padded_height);
  const fs::path model = fs::path(KIRARI_GMFSS_MODEL_DIR) /
                         (fusion ? "gmfss_fortuna_union_fusion.onnx" : "gmfss_fortuna_union_pair.onnx");
  if (!fs::exists(model)) SKIP("no GMFSS graph: " << model.string());
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx_file(model));
  std::vector<kirari::lower::InputShape> shapes;
  if (fusion) {
    const std::int64_t h = g.padded_height / 2;
    const std::int64_t w = g.padded_width / 2;
    shapes = {{.name = "half0", .dims = {1, 3, h, w}},
              {.name = "half1", .dims = {1, 3, h, w}},
              {.name = "time", .dims = {1, 1, 1, 1}}};
    for (const std::string side : {"0", "1"}) {
      shapes.push_back({.name = "warped" + side + "_1", .dims = {1, 67, h, w}});
      shapes.push_back({.name = "warped" + side + "_2", .dims = {1, 128, h / 2, w / 2}});
      shapes.push_back({.name = "warped" + side + "_3", .dims = {1, 192, h / 4, w / 4}});
    }
  } else {
    shapes = {{.name = "frames", .dims = {1, 6, g.padded_height, g.padded_width}}};
  }
  require_ok(kirari::lower::infer_shapes(graph, shapes));
  require_ok(vk::net::engine_passes(graph, fusion ? "gmfss_fusion" : "gmfss_pair", true, rig.target));
  std::map<std::string, std::string> refused;
  vk::net::Lowerer lowerer(graph, rig.target);
  for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
    const std::string op(kirari::lower::name(graph.nodes[k].op));
    auto options = vk::net::candidates(graph, k, rig.target);
    if (!options) {
      refused.emplace(op, describe(options.error()));
      continue;
    }
    if (auto ok = lowerer.node(k, options->front()); !ok) refused.emplace(op, describe(ok.error()));
  }
  for (const auto& [op, why] : refused) UNSCOPED_INFO(op << ": " << why);
  CHECK(refused.empty());
}

TEST_CASE("GMFSS: the pair on the device against the interpreter", "[vk_backend][net][.gmfss_pair]") {
  NetRig rig = make_net_rig();
  const kirari::lower::Graph graph = pair_graph(rig, false);
  // Two smooth images, the second shifted by 3 pixels to the right: a motion that GMFlow follows.
  kirari::lower::Value frames{.type = kirari::lower::DataType::F32, .dims = {1, 6, 192, 256}};
  frames.f.resize(std::size_t{6} * 192 * 256);
  for (std::size_t c = 0; c < 6; ++c) {
    const float shift = c < 3 ? 0.0F : 3.0F;
    for (std::size_t y = 0; y < 192; ++y) {
      for (std::size_t x = 0; x < 256; ++x) {
        const float u = static_cast<float>(x) - shift;
        const float v = static_cast<float>(y);
        const float block = u > 90.0F && u < 150.0F && v > 60.0F && v < 120.0F ? 0.15F : 0.0F;
        frames.f[(((c * 192) + y) * 256) + x] =
            0.5F + (0.3F * std::sin((0.05F * u) + static_cast<float>(c % 3)) * std::cos(0.07F * v)) + block;
      }
    }
  }
  const std::vector<kirari::lower::NamedValue> inputs{{"frames", frames}};
  const std::vector<kirari::lower::Value> got =
      run_on_device(rig, graph, inputs, {}, std::chrono::minutes(10));
  const std::vector<kirari::lower::Value> want = run_reference(graph, inputs);
  REQUIRE(got.size() == want.size());
  for (std::size_t k = 0; k < got.size(); ++k) {
    const std::string& name = graph.tensors[graph.outputs[k]].name;
    double sum = 0.0;
    float worst = 0.0F;
    for (std::size_t i = 0; i < got[k].f.size(); ++i) {
      const float e = std::fabs(got[k].f[i] - want[k].f[i]);
      sum += e;
      worst = std::max(worst, e);
    }
    WARN(std::format("{}: mean deviation {:.3g}, max {:.3g}", name,
                     sum / static_cast<double>(got[k].f.size()), worst));
    require_close(got[k], want[k], {.rtol = 1e-3F, .atol = 1e-3F}, name);
  }
}
