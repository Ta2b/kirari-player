// Hostile inputs that get through the decoder: crossed types, constructions valid in ONNX but of uncertain
// meaning, hand-built graphs. Each must be refused with its code, never read outside the buffers or silently
// corrected.
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <string_view>
#include <system_error>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "lower/memory_plan.h"
#include "test_util.h"

using kirari::RefusalCode;
using namespace kirari::lower;
using namespace kirari::lower::test;

namespace {

ModelBuilder conv_with_bias(std::string_view op, const ProtoWriter& bias) {
  ModelBuilder m;
  m.input("x", {1, 2, 3, 3}).weight("w", {2, 2, 1, 1}, {1, 0, 0, 1}).initializer(bias);
  m.node(op, {"x", "w", "b"}, {"y"}).output("y");
  return m;
}

// x [1, 1, 2, 2] -> Relu -> y: the smallest valid graph, to be damaged afterwards.
Graph relu_graph() {
  Graph g;
  g.opset = 17;
  g.tensors.push_back(
      {.name = "x", .kind = TensorKind::Input, .type = DataType::F32, .dims = {1, 1, 2, 2}, .known = true});
  g.tensors.push_back({.name = "y", .type = DataType::F32, .dims = {1, 1, 2, 2}, .known = true});
  g.nodes.push_back({.name = "relu", .op = OpKind::Relu, .inputs = {0}, .outputs = {1}});
  g.inputs = {0};
  g.outputs = {1};
  return g;
}

// All public entry points refuse the graph with the same code.
void check_rejected_everywhere(Graph graph, RefusalCode code) {
  auto valid = validate(graph);
  REQUIRE_FALSE(valid);
  CHECK(valid.error().code == code);
  auto out = run(graph, std::vector<NamedValue>{{.name = "x", .value = random_floats({1, 1, 2, 2})}});
  REQUIRE_FALSE(out);
  CHECK(out.error().code == code);
  auto plan = plan_memory(graph);
  REQUIRE_FALSE(plan);
  CHECK(plan.error().code == code);
  auto shapes = infer_shapes(graph);
  REQUIRE_FALSE(shapes);
  CHECK(shapes.error().code == code);
}

}  // namespace

TEST_CASE("robustesse : biais d'un autre type que l'entrée refusé", "[lower][robust]") {
  // An I64 bias was read as missing floats: a read outside the buffer.
  for (const std::string_view op : {"Conv", "ConvTranspose"}) {
    INFO(op);
    const std::vector<std::int64_t> ints{1, 2};
    CHECK(refusal(conv_with_bias(op, tensor_i64("b", {2}, ints))).code == RefusalCode::GraphInvalid);
    const std::vector<float> halves{0.5F, -0.5F};
    CHECK(refusal(conv_with_bias(op, tensor_f16("b", {2}, halves))).code == RefusalCode::GraphInvalid);
    const std::vector<float> same{0.5F, -0.5F};
    CHECK(load_onnx(conv_with_bias(op, tensor_f32("b", {2}, same)).bytes()).has_value());
  }
}

TEST_CASE("robustesse : AveragePool SAME au pas plus grand que le noyau refusé", "[lower][robust]") {
  // Negative SAME pad: ONNX Runtime shifts the window, the reference does not. Conv brings it back to 0.
  auto model = [](std::string_view op) {
    ModelBuilder m;
    m.input("x", {1, 1, 5, 5}).weight("w", {1, 1, 1, 1}, {1});
    const std::initializer_list<ProtoWriter> attrs{attr_string("auto_pad", "SAME_UPPER"),
                                                   attr_ints("strides", {3, 3}),
                                                   attr_ints("kernel_shape", {1, 1})};
    if (op == "Conv") {
      m.node(op, {"x", "w"}, {"y"}, attrs);
    } else {
      m.node(op, {"x"}, {"y"}, attrs);
    }
    return m.output("y");
  };
  CHECK(refusal(model("AveragePool")).code == RefusalCode::OnnxUnsupported);
  const Value x = floats({1, 1, 5, 5}, sequence(25, 0, 25));
  const Value y = execute1(build(model("Conv")), {{.name = "x", .value = x}});
  REQUIRE(y.dims == Dims{1, 1, 2, 2});
  CHECK(y.f == std::vector<float>{x.f[0], x.f[3], x.f[15], x.f[18]});
}

TEST_CASE("robustesse : Slice à rebours jusqu'à INT_MAX refusé, INT_MIN accepté", "[lower][robust]") {
  auto model = [](std::int64_t end) {
    ModelBuilder m;
    m.input("x", {1, 4}).ints("starts", {-1}).ints("ends", {end}).ints("axes", {1}).ints("steps", {-1});
    return m.node("Slice", {"x", "starts", "ends", "axes", "steps"}, {"y"}).output("y");
  };
  CHECK(refusal(model(std::numeric_limits<std::int64_t>::max())).code == RefusalCode::OnnxUnsupported);
  CHECK(refusal(model(std::numeric_limits<std::int32_t>::max())).code == RefusalCode::OnnxUnsupported);
  const Value x = floats({1, 4}, {1, 2, 3, 4});
  const Value y =
      execute1(build(model(std::numeric_limits<std::int64_t>::min())), {{.name = "x", .value = x}});
  CHECK(y.f == std::vector<float>{4, 3, 2, 1});
}

TEST_CASE("robustesse : Pad à l'axe répété refusé", "[lower][robust]") {
  ModelBuilder m(18);
  m.input("x", {1, 1, 2, 2}).ints("pads", {1, 1, 1, 1}).ints("axes", {3, -1});
  m.node("Pad", {"x", "pads", "", "axes"}, {"y"}).output("y");
  CHECK(refusal(m).code == RefusalCode::GraphInvalid);
}

TEST_CASE("robustesse : règles de Split selon l'opset", "[lower][robust]") {
  auto model = [](std::int64_t opset, std::int64_t extent, std::initializer_list<ProtoWriter> attrs) {
    ModelBuilder m(opset);
    m.input("x", {1, extent}).node("Split", {"x"}, {"a", "b"}, attrs).output("a").output("b");
    return m;
  };
  const ProtoWriter axis = attr_int("axis", 1);
  // Before opset 18, without sizes, the parts are strictly equal.
  CHECK(refusal(model(13, 5, {axis})).code == RefusalCode::ShapeInvalid);
  Graph even = build(model(13, 6, {axis}));
  CHECK(even.tensors[even.outputs[1]].dims == Dims{1, 3});
  // Opset 18: num_outputs rounds up, the last part is smaller.
  Graph ceil = build(model(18, 5, {axis, attr_int("num_outputs", 2)}));
  CHECK(ceil.tensors[ceil.outputs[0]].dims == Dims{1, 3});
  CHECK(ceil.tensors[ceil.outputs[1]].dims == Dims{1, 2});
  CHECK(refusal(model(18, 5, {axis, attr_int("num_outputs", 3)})).code == RefusalCode::GraphInvalid);

  ModelBuilder both(18);
  both.input("x", {1, 5}).ints("split", {3, 2});
  both.node("Split", {"x", "split"}, {"a", "b"}, {axis, attr_int("num_outputs", 2)}).output("a").output("b");
  CHECK(refusal(both).code == RefusalCode::GraphInvalid);
}

TEST_CASE("robustesse : GridSample absent avant l'opset 16", "[lower][robust]") {
  auto model = [](std::int64_t opset) {
    ModelBuilder m(opset);
    m.input("x", {1, 1, 2, 2}).input("grid", {1, 1, 1, 2});
    return m.node("GridSample", {"x", "grid"}, {"y"}).output("y");
  };
  CHECK(refusal(model(15)).code == RefusalCode::OnnxUnsupported);
  CHECK(load_onnx(model(16).bytes()).has_value());
}

TEST_CASE("robustesse : attribut de Constant au type contraire à son nom", "[lower][robust]") {
  // value_float declared as Ints: the float read would silently be 0.
  auto model = [](const ProtoWriter& attr) {
    ModelBuilder m;
    m.input("x", {1}).node("Constant", {}, {"k"}, {attr}).node("Mul", {"x", "k"}, {"y"}).output("y");
    return m;
  };
  CHECK(refusal(model(attr_ints("value_float", {3}))).code == RefusalCode::GraphInvalid);
  CHECK(refusal(model(attr_float("value_ints", 3))).code == RefusalCode::GraphInvalid);
  CHECK(refusal(model(attr_int("value", 3))).code == RefusalCode::GraphInvalid);
  const Value y =
      execute1(build(model(attr_float("value_float", 3))), {{.name = "x", .value = floats({1}, {2})}});
  CHECK(y.f == std::vector<float>{6});
}

TEST_CASE("robustesse : graphe construit à la main et incohérent", "[lower][robust]") {
  REQUIRE(validate(relu_graph()));
  REQUIRE(plan_memory(relu_graph()));

  Graph outside = relu_graph();
  outside.inputs = {7};
  check_rejected_everywhere(outside, RefusalCode::GraphInvalid);

  Graph read_outside = relu_graph();
  read_outside.nodes[0].inputs = {9};
  check_rejected_everywhere(read_outside, RefusalCode::GraphInvalid);

  // Constant declared [1, 1, 2, 2] but carrying a single element.
  Graph short_constant = relu_graph();
  short_constant.tensors.push_back({.name = "k",
                                    .kind = TensorKind::Constant,
                                    .dims = {1, 1, 2, 2},
                                    .known = true,
                                    .value = floats({1, 1, 2, 2}, {1})});
  short_constant.nodes[0].inputs = {2};
  check_rejected_everywhere(short_constant, RefusalCode::GraphInvalid);

  Graph wrong_type = relu_graph();
  wrong_type.tensors.push_back({.name = "k",
                                .kind = TensorKind::Constant,
                                .dims = {2},
                                .known = true,
                                .value = Value{.type = DataType::I64, .dims = {2}, .i = {1, 2}}});
  check_rejected_everywhere(wrong_type, RefusalCode::GraphInvalid);

  // Input outside the interface: never provided, never shaped.
  Graph hidden_input = relu_graph();
  hidden_input.tensors.push_back(
      {.name = "z", .kind = TensorKind::Input, .dims = {1, 1, 2, 2}, .known = true});
  check_rejected_everywhere(hidden_input, RefusalCode::GraphInvalid);

  Graph written_twice = relu_graph();
  written_twice.nodes.push_back(written_twice.nodes[0]);
  check_rejected_everywhere(written_twice, RefusalCode::GraphInvalid);
}

TEST_CASE("robustesse : plan mémoire sans formes connues refusé", "[lower][robust]") {
  ModelBuilder m;
  m.input("x", {1, 3, -1, -1}).node("Relu", {"x"}, {"y"}).output("y");
  auto graph = load_onnx(m.bytes());
  REQUIRE(graph);
  auto plan = plan_memory(*graph);
  REQUIRE_FALSE(plan);
  CHECK(plan.error().code == RefusalCode::ShapeInvalid);
}

TEST_CASE("robustesse : entrée donnée hors de la forme déclarée", "[lower][robust]") {
  ModelBuilder m;
  m.input("x", {1, 3, -1, -1}).node("Relu", {"x"}, {"y"}).output("y");
  auto graph = load_onnx(m.bytes());
  REQUIRE(graph);
  auto ok = run(*graph, std::vector<NamedValue>{{.name = "x", .value = random_floats({1, 3, 2, 5})}});
  CHECK(ok.has_value());
  // Four channels for three declared: the known dimension must be respected.
  auto channels = run(*graph, std::vector<NamedValue>{{.name = "x", .value = random_floats({1, 4, 2, 2})}});
  REQUIRE_FALSE(channels);
  CHECK(channels.error().code == RefusalCode::ShapeInvalid);

  // Unknown rank: (2^24)^4 elements announced without data. The product overflows to 0 and equaled the size
  // of the empty data; the bound refuses it before any computation.
  ModelBuilder free_rank;
  free_rank.graph().message(11, value_info("x", onnx::kFloat, {}, false));
  free_rank.node("Relu", {"x"}, {"y"}).output("y");
  auto unranked = load_onnx(free_rank.bytes());
  REQUIRE(unranked);
  constexpr std::int64_t kHuge = std::int64_t{1} << 24;
  auto huge = run(*unranked,
                  std::vector<NamedValue>{{.name = "x", .value = floats({kHuge, kHuge, kHuge, kHuge}, {})}});
  REQUIRE_FALSE(huge);
  CHECK(huge.error().code == RefusalCode::GraphInvalid);
}

TEST_CASE("robustesse : lecture d'un modèle sur disque", "[lower][robust]") {
  const std::filesystem::path dir = kirari::test::scratch_root();
  const std::filesystem::path path = dir / "kirari_gpu_ir_robustness_model.onnx";
  ModelBuilder m;
  m.input("x", {1, 1, 2, 2}).node("Relu", {"x"}, {"y"}).output("y");
  const std::vector<std::byte> bytes = m.bytes();
  {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    REQUIRE(file.good());
  }
  auto graph = load_onnx_file(path);
  std::error_code ignored;
  std::filesystem::remove(path, ignored);
  REQUIRE(graph);
  CHECK(graph->nodes.size() == 1);

  auto missing = load_onnx_file(dir / "kirari_gpu_ir_modele_absent.onnx");
  REQUIRE_FALSE(missing);
  CHECK(missing.error().code == RefusalCode::OnnxMalformed);
  CHECK_FALSE(load_onnx_file(dir).has_value());  // a folder is not a model
}

// An excessive TensorProto.dims is refused before being read in full.
TEST_CASE("onnx : dims de tenseur au-delà du plafond refusées d'emblée", "[lower][robust]") {
  ProtoWriter t;
  t.bytes(1, std::string((std::size_t{1} << 24U) + 1U, '\x01')).varint(2, onnx::kFloat).bytes(8, "w");
  ModelBuilder m;
  m.input("x", {1, 1}).initializer(t).node("Relu", {"x"}, {"y"}).output("y");
  const kirari::Refusal r = refusal(m);
  CHECK(r.code == RefusalCode::OnnxMalformed);
  CHECK(r.detail.find("trop de valeurs dans dims") != std::string::npos);
}

TEST_CASE("onnx : dims de tenseur non empaquetées au-delà du rang maximal refusées", "[lower][robust]") {
  ProtoWriter t;
  for (std::size_t k = 0; k <= kMaxRank; ++k) t.varint(1, 1);
  t.varint(2, onnx::kFloat).bytes(8, "w");
  ModelBuilder m;
  m.input("x", {1, 1}).initializer(t).node("Relu", {"x"}, {"y"}).output("y");
  const kirari::Refusal r = refusal(m);
  CHECK(r.code == RefusalCode::OnnxMalformed);
  CHECK(r.detail.find("trop de valeurs dans dims") != std::string::npos);
}

// The tensors of an attribute do not accumulate without a cap.
TEST_CASE("onnx : tenseurs d'attribut non lus, pas accumulés", "[lower][robust]") {
  ProtoWriter empty;
  empty.varint(1, 0).varint(2, onnx::kFloat);
  ProtoWriter attr;
  attr.bytes(1, "ts").varint(20, 9);
  for (int k = 0; k < 1000; ++k) attr.message(10, empty);
  ProtoWriter node;
  node.bytes(1, "x").bytes(2, "y").bytes(4, "Relu").message(5, attr);
  ModelBuilder m;
  m.input("x", {1, 1});
  m.graph().message(1, node);
  m.output("y");
  auto model = onnx::read_onnx(m.bytes());
  REQUIRE(model);
  CHECK(model->graph.nodes[0].attributes[0].tensors.empty());
}

// exclude_outside = 1 is not silently ignored.
TEST_CASE("robustesse : Resize avec exclude_outside refusé", "[lower][robust]") {
  const auto resize = [](std::int64_t exclude) {
    ModelBuilder m(18);
    m.input("x", {1, 1, 4, 4})
        .weight("scales", {4}, {1, 1, 2, 2})
        .initializer(tensor_f32("roi", {0}, {}))
        .node("Resize", {"x", "roi", "scales"}, {"y"},
              {attr_string("mode", "linear"), attr_int("exclude_outside", exclude)})
        .output("y");
    return m;
  };
  CHECK(refusal(resize(1)).code == RefusalCode::OnnxUnsupported);
  CHECK_NOTHROW(build(resize(0)));
}

// An OpKind outside the table is not taken for an Identity.
TEST_CASE("ops : un OpKind hors de la table est refusé", "[lower][robust]") {
  Graph g = relu_graph();
  g.nodes[0].op = static_cast<OpKind>(250);
  const kirari::Refusal r = [&] {
    auto ok = infer_shapes(g, {});
    return ok ? kirari::Refusal{} : ok.error();
  }();
  CHECK(r.code == RefusalCode::GraphInvalid);
}
