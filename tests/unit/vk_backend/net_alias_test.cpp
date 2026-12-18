// Copies and conversions that the network engine avoids. Copy-free tensors (net/alias.h): Concat written in
// place by its producers, Split and Reshape read in their source, graph output as a root; each case is
// compared with the interpreter, then redone with an alignment that nothing satisfies, where the copies come
// back and the result does not change. Casts removed (fold_float_casts): the device on the graph without
// them, against the interpreter on the original graph.
#include <algorithm>
#include <cstdint>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../lower/onnx_builder.h"
#include "gpu/vulkan/backend/net/alias.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "lower/import.h"
#include "lower/passes.h"
#include "lower/shape.h"
#include "net_rig.h"
#include "test_models.h"

using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;
using kirari::lower::test::attr_float;
using kirari::lower::test::attr_int;
using kirari::lower::test::attr_ints;
using kirari::lower::test::attr_string;
using kirari::lower::test::ModelBuilder;

namespace {

// x → Relu, Sigmoid → Concat → Split (2, 4) → Tanh and Reshape → LeakyRelu; concat_out: the Concat is also a
// graph output, the root of its inputs and of the Split's outputs.
ModelBuilder copies(std::int32_t type, bool concat_out) {
  ModelBuilder m;
  m.input("x", {1, 3, 16, 16}, type);
  m.ints("split", {2, 4}).ints("shape", {1, 4, 256});
  m.node("Relu", {"x"}, {"r1"}).node("Sigmoid", {"x"}, {"r2"});
  m.node("Concat", {"r1", "r2"}, {"cat"}, {attr_int("axis", 1)});
  m.node("Split", {"cat", "split"}, {"s1", "s2"}, {attr_int("axis", 1)});
  m.node("Tanh", {"s1"}, {"y1"});
  m.node("Reshape", {"s2", "shape"}, {"flat"});
  m.node("LeakyRelu", {"flat"}, {"y2"}, {attr_float("alpha", 0.5F)});
  m.output("y1", type).output("y2", type);
  if (concat_out) {
    // The Transpose keeps r2 in Nchw, and the Concat couples r1 to it there: otherwise, the graph output
    // being alone in Nchw, its inputs would go to Nhwc16 and would have to be copied.
    m.node("Transpose", {"r2"}, {"t"}, {kirari::lower::test::attr_ints("perm", {0, 1, 3, 2})});
    m.output("cat", type).output("t", type);
  }
  return m;
}

kirari::lower::Graph build(const ModelBuilder& model) {
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(model.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  return graph;
}

std::size_t copy_dispatches(const kirari::lower::Graph& graph, const vk::net::Target& target) {
  const auto choices = require_value(vk::net::default_choices(graph, target));
  const vk::net::Program program = require_value(vk::net::lower(graph, choices, target));
  return static_cast<std::size_t>(std::ranges::count_if(program.dispatches, [&](const vk::net::Dispatch& d) {
    const kirari::lower::OpKind op = graph.nodes[d.node].op;
    return op == kirari::lower::OpKind::Concat || op == kirari::lower::OpKind::Split ||
           op == kirari::lower::OpKind::Slice || op == kirari::lower::OpKind::Reshape;
  }));
}

void check_copies(NetRig& rig, kirari::lower::DataType type, bool concat_out) {
  const std::int32_t onnx =
      type == kirari::lower::DataType::F16 ? kirari::lower::onnx::kFloat16 : kirari::lower::onnx::kFloat;
  const kirari::lower::Graph graph = build(copies(onnx, concat_out));
  const std::vector<kirari::lower::NamedValue> inputs{
      {"x", test_values(type, {1, 3, 16, 16}, 5, -3.0F, 3.0F)}};
  const Tolerance tolerance = type == kirari::lower::DataType::F16 ? kFp16 : kFp32;
  INFO((concat_out ? "Concat en sortie" : "Concat interne")
       << ", alignement " << rig.target.storage_alignment);
  // A float16 channel is 512 bytes: each slice lands on an offset the device can bind.
  if (rig.target.storage_alignment <= 512) CHECK(copy_dispatches(graph, rig.target) == 0);
  check_graph(rig, graph, inputs, tolerance);

  // Only the slices at offset 0 stay views: r2 and s2 are copied.
  const std::uint32_t kept = rig.target.storage_alignment;
  rig.target.storage_alignment = 1U << 20;
  CHECK(copy_dispatches(graph, rig.target) == 2);
  check_graph(rig, graph, inputs, tolerance);
  rig.target.storage_alignment = kept;
}

// x → three 3 × 3 Convs (16, 16 and 8 channels, Relu fused into the first) → Concat on the channels → 1 × 1
// Conv: the three inputs are in Nhwc16, read by the Concat alone, their offsets (0, 16, 32) are multiples of
// 16 channels.
ModelBuilder conv_concat(bool half) {
  ModelBuilder m;
  const std::int32_t type = half ? kirari::lower::onnx::kFloat16 : kirari::lower::onnx::kFloat;
  m.input("x", {1, 5, 13, 17}, type);
  const auto same = attr_ints("pads", {1, 1, 1, 1});
  std::int64_t out = 16;
  for (const char* name : {"a", "b", "c"}) {
    if (name[0] == 'c') out = 8;
    const std::string w = std::string("w") + name;
    const std::string b = std::string("b") + name;
    add_weight(m, w, {out, 5, 3, 3}, half, 41 + static_cast<std::size_t>(name[0]));
    add_weight(m, b, {out}, half, 61 + static_cast<std::size_t>(name[0]));
    m.node("Conv", {"x", w, b}, {std::string("c") + name}, {same});
  }
  m.node("Relu", {"ca"}, {"ra"});
  m.node("Concat", {"ra", "cb", "cc"}, {"cat"}, {attr_int("axis", 1)});
  add_weight(m, "wo", {8, 40, 1, 1}, half, 77);
  add_weight(m, "bo", {8}, half, 78);
  m.node("Conv", {"cat", "wo", "bo"}, {"y"}).output("y", type);
  return m;
}

// x → Conv (5 to 32 channels) → Split (16, 16) → Relu and 1 × 1 Conv on the first slice, Sigmoid on the
// second: the two outputs of the Split are read in their input, at its pixel stride.
ModelBuilder split_views(bool half) {
  ModelBuilder m;
  const std::int32_t type = half ? kirari::lower::onnx::kFloat16 : kirari::lower::onnx::kFloat;
  m.input("x", {1, 5, 13, 17}, type);
  add_weight(m, "w", {32, 5, 3, 3}, half, 31);
  add_weight(m, "b", {32}, half, 32);
  m.node("Conv", {"x", "w", "b"}, {"c"}, {attr_ints("pads", {1, 1, 1, 1})});
  m.ints("split", {16, 16}).ints("starts", {0, 16, 0, 0}).ints("ends", {1, 32, 13, 17});
  m.node("Slice", {"c", "starts", "ends"}, {"sl"});
  m.node("Tanh", {"sl"}, {"r3"});
  m.output("r3", type);
  m.node("Split", {"c", "split"}, {"s1", "s2"}, {attr_int("axis", 1)});
  add_weight(m, "wo", {16, 16, 1, 1}, half, 33);
  add_weight(m, "bo", {16}, half, 34);
  m.node("Conv", {"s1", "wo", "bo"}, {"y1"}).node("Relu", {"y1"}, {"r1"});
  m.node("Sigmoid", {"s2"}, {"r2"});
  m.output("r1", type).output("r2", type);
  return m;
}

// Concat of outputs of Sigmoid, Add, Resize and Conv: each producer writes into its slice.
ModelBuilder producers_concat(bool half) {
  ModelBuilder m;
  const std::int32_t type = half ? kirari::lower::onnx::kFloat16 : kirari::lower::onnx::kFloat;
  m.input("x", {1, 5, 13, 17}, type);
  const auto same = attr_ints("pads", {1, 1, 1, 1});
  for (const char* name : {"p", "q", "r", "t"}) {
    const std::string w = std::string("w") + name;
    const std::string b = std::string("b") + name;
    add_weight(m, w, {16, 5, 3, 3}, half, 81 + static_cast<std::size_t>(name[0]));
    add_weight(m, b, {16}, half, 91 + static_cast<std::size_t>(name[0]));
    m.node("Conv", {"x", w, b}, {name}, {same});
  }
  m.node("Sigmoid", {"p"}, {"sp"});
  m.node("Add", {"p", "q"}, {"sum"});
  m.node("Relu", {"r"}, {"rr"}).node("Tanh", {"rr"}, {"tr"});
  m.node("Concat", {"sp", "sum", "tr", "t"}, {"cat"}, {attr_int("axis", 1)});
  add_weight(m, "wo", {8, 64, 1, 1}, half, 97);
  add_weight(m, "bo", {8}, half, 98);
  m.node("Conv", {"cat", "wo", "bo"}, {"y"}).output("y", type);
  return m;
}

}  // namespace

TEST_CASE("Réseau : Concat des Conv Nhwc16 écrites dans leur tranche de canaux", "[vk_backend][net][alias]") {
  NetRig rig = make_net_rig();
  const kirari::lower::Graph graph = build(conv_concat(false));
  const auto id = [&](std::string_view name) {
    return static_cast<kirari::lower::TensorId>(
        std::ranges::find(graph.tensors, name, &kirari::lower::Tensor::name) - graph.tensors.begin());
  };
  const std::vector<kirari::lower::Alias> aliases = vk::net::plan_aliases(graph, 16);
  const std::uint64_t channel = 4;
  CHECK(vk::net::channel_slab_of(aliases, id("ra"), id("cat"), 0));
  CHECK(vk::net::channel_slab_of(aliases, id("cb"), id("cat"), 16 * channel));
  CHECK(vk::net::channel_slab_of(aliases, id("cc"), id("cat"), 32 * channel));
  // Fallback setting: without it, or with an alignment the offset does not satisfy, nothing is stored.
  for (const kirari::lower::Alias& a : vk::net::plan_aliases(graph, 16, false))
    CHECK(a.parent == kirari::lower::kNoTensor);
  CHECK(vk::net::plan_aliases(graph, 1U << 20)[id("cb")].parent == kirari::lower::kNoTensor);

  rig.target.storage_alignment = 16;
  const auto concat_dispatches = [&](bool in_place) {
    rig.target.concat_in_place = in_place;
    return copy_dispatches(graph, rig.target);
  };
  CHECK(concat_dispatches(true) == 0);
  CHECK(concat_dispatches(false) == 1);  // the three slices in one pass (net_concat.comp)

  const std::vector<kirari::lower::NamedValue> inputs{
      {"x", test_values(kirari::lower::DataType::F32, {1, 5, 13, 17}, 9)}};
  rig.target.concat_in_place = true;
  const std::vector<kirari::lower::Value> in_place = run_on_device(rig, graph, inputs);
  rig.target.concat_in_place = false;
  const std::vector<kirari::lower::Value> copied = run_on_device(rig, graph, inputs);
  REQUIRE(in_place.size() == copied.size());
  // Same kernels, same values: only the destination changes, the result is bit-identical.
  for (std::size_t k = 0; k < in_place.size(); ++k) CHECK(in_place[k].f == copied[k].f);
  rig.target.concat_in_place = true;
  check_graph(rig, graph, inputs, kFp32);
  // Each variant of each Conv (direct, Winograd, cooperative matrices) writes into its slice.
  const std::vector<vk::net::KernelChoice> defaults =
      require_value(vk::net::default_choices(graph, rig.target));
  for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
    const auto options = require_value(vk::net::candidates(graph, k, rig.target));
    for (std::size_t c = 1; c < options.size(); ++c) {
      std::vector<vk::net::KernelChoice> choices = defaults;
      choices[k] = options[c];
      INFO("nœud " << k << " : " << options[c].variant);
      check_graph(rig, graph, inputs, kFp32, choices);
    }
  }
  require_f16(rig);
  const kirari::lower::Graph half = build(conv_concat(true));
  const std::vector<kirari::lower::NamedValue> half_inputs{
      {"x", test_values(kirari::lower::DataType::F16, {1, 5, 13, 17}, 9)}};
  check_graph(rig, half, half_inputs, kFp16);
}

TEST_CASE("Réseau : Concat, Split et Reshape sans copie", "[vk_backend][net][alias]") {
  NetRig rig = make_net_rig();
  for (const bool concat_out : {false, true}) check_copies(rig, kirari::lower::DataType::F32, concat_out);
  require_f16(rig);
  for (const bool concat_out : {false, true}) check_copies(rig, kirari::lower::DataType::F16, concat_out);
}

TEST_CASE("Réseau : plan des alias", "[vk_backend][net][alias]") {
  const kirari::lower::Graph graph = build(copies(kirari::lower::onnx::kFloat, false));
  const auto id = [&](std::string_view name) {
    return static_cast<kirari::lower::TensorId>(
        std::ranges::find(graph.tensors, name, &kirari::lower::Tensor::name) - graph.tensors.begin());
  };
  const std::vector<kirari::lower::Alias> aliases = vk::net::plan_aliases(graph, 16);
  const std::uint64_t channel = 16 * 16 * 4;
  CHECK(vk::net::aliased(aliases, id("r1"), id("cat"), 0));
  CHECK(vk::net::aliased(aliases, id("r2"), id("cat"), 3 * channel));
  CHECK(vk::net::aliased(aliases, id("s1"), id("cat"), 0));
  CHECK(vk::net::aliased(aliases, id("s2"), id("cat"), 2 * channel));
  CHECK(vk::net::aliased(aliases, id("flat"), id("s2"), 0));
  // The outputs and the input of the graph keep their own buffer.
  for (const kirari::lower::TensorId k : {id("x"), id("y1"), id("y2"), id("cat")})
    CHECK(aliases[k].parent == kirari::lower::kNoTensor);

  // The whole family has one place, reserved from the first producer to the last reader.
  const kirari::lower::MemoryPlan plan = require_value(kirari::lower::plan_memory(graph, 256, aliases));
  REQUIRE(plan.allocations.size() == 1);
  CHECK(plan.allocations[0].tensor == id("cat"));
  CHECK(plan.allocations[0].first == 0);
  CHECK(plan.allocations[0].last == graph.nodes.size() - 1);
}

TEST_CASE("Réseau : Cast autour d'un Resize retirés", "[vk_backend][net][alias]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  ModelBuilder m;
  m.input("x", {1, 3, 8, 8}, kirari::lower::onnx::kFloat16).weight("scales", {4}, {1.0F, 1.0F, 2.0F, 2.0F});
  m.node("Relu", {"x"}, {"h"});
  m.node("Cast", {"h"}, {"a"}, {attr_int("to", kirari::lower::onnx::kFloat)});
  m.node("Resize", {"a", "", "scales"}, {"r"}, {attr_string("mode", "linear")});
  m.node("Cast", {"r"}, {"rh"}, {attr_int("to", kirari::lower::onnx::kFloat16)});
  m.node("Sigmoid", {"rh"}, {"y"});
  m.output("y", kirari::lower::onnx::kFloat16);
  const kirari::lower::Graph before = build(m);
  kirari::lower::Graph after = before;
  CHECK(kirari::lower::fold_float_casts(after) == 2);
  CHECK(std::ranges::none_of(
      after.nodes, [](const kirari::lower::Node& n) { return n.op == kirari::lower::OpKind::Cast; }));
  const std::vector<kirari::lower::NamedValue> inputs{
      {"x", test_values(kirari::lower::DataType::F16, {1, 3, 8, 8}, 6, -2.0F, 2.0F)}};
  const std::vector<kirari::lower::Value> want = run_reference(before, inputs);
  const std::vector<kirari::lower::Value> got = run_on_device(rig, after, inputs);
  REQUIRE(got.size() == 1);
  require_close(got[0], want[0], kFp16, "y");
}

namespace {

// The graph with and without the setting, bit-identical output, then each variant against the interpreter.
void check_in_place(NetRig& rig, const kirari::lower::Graph& graph,
                    const std::vector<kirari::lower::NamedValue>& inputs, bool vary_concat, bool vary_split) {
  rig.target.storage_alignment = 16;
  rig.target.concat_in_place = vary_concat;
  rig.target.split_views = vary_split;
  const std::vector<kirari::lower::Value> in_place = run_on_device(rig, graph, inputs);
  check_graph(rig, graph, inputs, kFp32);
  rig.target.concat_in_place = false;
  rig.target.split_views = false;
  const std::vector<kirari::lower::Value> copied = run_on_device(rig, graph, inputs);
  REQUIRE(in_place.size() == copied.size());
  for (std::size_t k = 0; k < in_place.size(); ++k) CHECK(in_place[k].f == copied[k].f);
  rig.target.concat_in_place = vary_concat;
  rig.target.split_views = vary_split;
  const std::vector<vk::net::KernelChoice> defaults =
      require_value(vk::net::default_choices(graph, rig.target));
  for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
    const auto options = require_value(vk::net::candidates(graph, k, rig.target));
    for (std::size_t c = 1; c < options.size(); ++c) {
      std::vector<vk::net::KernelChoice> choices = defaults;
      choices[k] = options[c];
      INFO("nœud " << k << " : " << options[c].variant);
      check_graph(rig, graph, inputs, kFp32, choices);
    }
  }
  rig.target.concat_in_place = true;
  rig.target.split_views = true;
}

}  // namespace

TEST_CASE("Réseau : Split Nhwc16 lu dans son entrée, sans copie", "[vk_backend][net][alias]") {
  NetRig rig = make_net_rig();
  const kirari::lower::Graph graph = build(split_views(false));
  const auto id = [&](std::string_view name) {
    return static_cast<kirari::lower::TensorId>(
        std::ranges::find(graph.tensors, name, &kirari::lower::Tensor::name) - graph.tensors.begin());
  };
  const std::vector<kirari::lower::Alias> aliases = vk::net::plan_aliases(graph, 16);
  CHECK(vk::net::channel_slab_of(aliases, id("s1"), id("c"), 0));
  CHECK(vk::net::channel_slab_of(aliases, id("s2"), id("c"), 16 * 4));
  CHECK(vk::net::channel_slab_of(aliases, id("sl"), id("c"), 16 * 4));
  for (const kirari::lower::Alias& a : vk::net::plan_aliases(graph, 16, true, false))
    CHECK(a.parent == kirari::lower::kNoTensor);
  rig.target.storage_alignment = 16;
  CHECK(copy_dispatches(graph, rig.target) == 0);
  rig.target.split_views = false;
  CHECK(copy_dispatches(graph, rig.target) == 3);
  rig.target.split_views = true;
  const std::vector<kirari::lower::NamedValue> inputs{
      {"x", test_values(kirari::lower::DataType::F32, {1, 5, 13, 17}, 12)}};
  check_in_place(rig, graph, inputs, true, true);
  require_f16(rig);
  const kirari::lower::Graph half = build(split_views(true));
  const std::vector<kirari::lower::NamedValue> half_inputs{
      {"x", test_values(kirari::lower::DataType::F16, {1, 5, 13, 17}, 12)}};
  check_graph(rig, half, half_inputs, kFp16);
}

TEST_CASE("Réseau : Concat de sorties Sigmoid, Add, Tanh et Conv écrites dans leur tranche",
          "[vk_backend][net][alias]") {
  NetRig rig = make_net_rig();
  const kirari::lower::Graph graph = build(producers_concat(false));
  const auto id = [&](std::string_view name) {
    return static_cast<kirari::lower::TensorId>(
        std::ranges::find(graph.tensors, name, &kirari::lower::Tensor::name) - graph.tensors.begin());
  };
  const std::vector<kirari::lower::Alias> aliases = vk::net::plan_aliases(graph, 16);
  CHECK(vk::net::channel_slab_of(aliases, id("sp"), id("cat"), 0));
  CHECK(vk::net::channel_slab_of(aliases, id("sum"), id("cat"), 16 * 4));
  CHECK(vk::net::channel_slab_of(aliases, id("tr"), id("cat"), 32 * 4));
  CHECK(vk::net::channel_slab_of(aliases, id("t"), id("cat"), 48 * 4));
  rig.target.storage_alignment = 16;
  CHECK(copy_dispatches(graph, rig.target) == 0);
  const std::vector<kirari::lower::NamedValue> inputs{
      {"x", test_values(kirari::lower::DataType::F32, {1, 5, 13, 17}, 13)}};
  check_in_place(rig, graph, inputs, true, true);
  require_f16(rig);
  const kirari::lower::Graph half = build(producers_concat(true));
  const std::vector<kirari::lower::NamedValue> half_inputs{
      {"x", test_values(kirari::lower::DataType::F16, {1, 5, 13, 17}, 13)}};
  check_graph(rig, half, half_inputs, kFp16);
}

namespace {

// SPAN in small: x → Conv 5 → 16 (feat) → 3 × 3 Conv and Relu (r1) → 3 × 3 Conv plus feat (s2) → Concat
// (feat, r1, s2) → 1 × 1 Conv. feat and r1 have readers other than the Concat (a Conv, the Add or the fused
// residual): they are written into their slice and read at the Concat's pixel stride. shared: a second Concat
// also reads feat and r1, without reading through a descriptor; both are then copied.
ModelBuilder span_concat(bool half, bool shared) {
  ModelBuilder m;
  const std::int32_t type = half ? kirari::lower::onnx::kFloat16 : kirari::lower::onnx::kFloat;
  m.input("x", {1, 5, 13, 17}, type);
  const auto same = attr_ints("pads", {1, 1, 1, 1});
  add_weight(m, "wf", {16, 5, 3, 3}, half, 101);
  add_weight(m, "bf", {16}, half, 102);
  m.node("Conv", {"x", "wf", "bf"}, {"feat"}, {same});
  add_weight(m, "w1", {16, 16, 3, 3}, half, 103);
  add_weight(m, "b1", {16}, half, 104);
  m.node("Conv", {"feat", "w1", "b1"}, {"c1"}, {same}).node("Relu", {"c1"}, {"r1"});
  add_weight(m, "w2", {16, 16, 3, 3}, half, 105);
  add_weight(m, "b2", {16}, half, 106);
  m.node("Conv", {"r1", "w2", "b2"}, {"c2"}, {same}).node("Add", {"c2", "feat"}, {"s2"});
  m.node("Concat", {"feat", "r1", "s2"}, {"cat"}, {attr_int("axis", 1)});
  add_weight(m, "wo", {8, 48, 1, 1}, half, 107);
  add_weight(m, "bo", {8}, half, 108);
  m.node("Conv", {"cat", "wo", "bo"}, {"y"}).output("y", type);
  if (shared) {
    m.node("Concat", {"r1", "feat"}, {"cat2"}, {attr_int("axis", 1)});
    add_weight(m, "wt", {4, 32, 1, 1}, half, 109);
    add_weight(m, "bt", {4}, half, 110);
    m.node("Conv", {"cat2", "wt", "bt"}, {"y2"}).output("y2", type);
  }
  return m;
}

}  // namespace

TEST_CASE("Réseau : Concat dont les entrées ont d'autres lecteurs, rangé en place",
          "[vk_backend][net][alias]") {
  NetRig rig = make_net_rig();
  const kirari::lower::Graph graph = build(span_concat(false, false));
  const auto id = [&](const kirari::lower::Graph& g, std::string_view name) {
    return static_cast<kirari::lower::TensorId>(
        std::ranges::find(g.tensors, name, &kirari::lower::Tensor::name) - g.tensors.begin());
  };
  const std::vector<kirari::lower::Alias> aliases = vk::net::plan_aliases(graph, 16);
  CHECK(vk::net::channel_slab_of(aliases, id(graph, "feat"), id(graph, "cat"), 0));
  CHECK(vk::net::channel_slab_of(aliases, id(graph, "r1"), id(graph, "cat"), 16 * 4));
  CHECK(vk::net::channel_slab_of(aliases, id(graph, "s2"), id(graph, "cat"), 32 * 4));
  rig.target.storage_alignment = 16;
  CHECK(copy_dispatches(graph, rig.target) == 0);
  const std::vector<kirari::lower::NamedValue> inputs{
      {"x", test_values(kirari::lower::DataType::F32, {1, 5, 13, 17}, 14)}};
  check_in_place(rig, graph, inputs, true, true);

  // A reader that does not read through a descriptor (another Concat): feat and r1 stay apart.
  const kirari::lower::Graph both = build(span_concat(false, true));
  const std::vector<kirari::lower::Alias> kept = vk::net::plan_aliases(both, 16);
  CHECK(kept[id(both, "feat")].parent == kirari::lower::kNoTensor);
  CHECK(kept[id(both, "r1")].parent == kirari::lower::kNoTensor);
  CHECK(vk::net::channel_slab_of(kept, id(both, "s2"), id(both, "cat"), 32 * 4));
  check_graph(rig, both, inputs, kFp32);

  // Cooperative matrices on a slice (lowering only, in float16): K follows the 16 channels of r1, not the 48
  // of the Concat's pixel stride.
  const kirari::lower::Graph half = build(span_concat(true, false));
  vk::net::Target target = rig.target;
  target.f16_storage = true;
  target.f16_math = true;
  target.matrix_units = true;
  target.matrix_first = true;
  if (target.subgroup_size == 0) target.subgroup_size = 32;
  const auto choices = require_value(vk::net::default_choices(half, target));
  const vk::net::Program program = require_value(vk::net::lower(half, choices, target));
  const auto reads_r1 = std::ranges::find_if(program.dispatches, [&](const vk::net::Dispatch& d) {
    const kirari::lower::Node& node = half.nodes[d.node];
    return node.op == kirari::lower::OpKind::Conv && node.inputs[0] == id(half, "r1");
  });
  REQUIRE(reads_r1 != program.dispatches.end());
  CHECK(reads_r1->shader.starts_with("net_conv_coopmat"));
  CHECK(reads_r1->constants[6] == 48U);   // CXP: the Concat's pixel stride
  CHECK(reads_r1->constants[33] == 16U);  // KC
  REQUIRE(reads_r1->bindings[1].kind == vk::net::BindingKind::Blob);
  CHECK(program.blobs[reads_r1->bindings[1].index].size() == std::size_t{9} * 16 * 16 * 2);

  require_f16(rig);
  const std::vector<kirari::lower::NamedValue> half_inputs{
      {"x", test_values(kirari::lower::DataType::F16, {1, 5, 13, 17}, 14)}};
  check_graph(rig, half, half_inputs, kFp16);
}
