// The contract is in relay_rig.h.
#include "relay_rig.h"

#include <algorithm>
#include <span>
#include <string>
#include <utility>
#include <variant>

#include <catch2/catch_test_macros.hpp>

#include "../lower/onnx_builder.h"
#include "conv_layer.h"
#include "gpu/vulkan/backend/device/profile.h"
#include "gpu/vulkan/backend/net/conv_ends.h"
#include "gpu/vulkan/backend/net/conv_relay.h"
#include "lower/import.h"
#include "lower/passes.h"
#include "lower/shape.h"
#include "test_models.h"

namespace kirari::gpu::vk::test {

using lower::test::attr_int;
using lower::test::attr_ints;
using lower::test::attr_string;
using lower::test::ModelBuilder;

net::Target relay_target(std::uint32_t units) {
  return {.f16_storage = true,
          .f16_math = true,
          .matrix_units = true,
          .matrix_first = true,
          .matrix_f16_acc = true,
          .relay = true,
          .subgroup_size = 32,
          .subgroup_min = 32,
          .subgroup_max = 32,
          .max_shared_memory = 49152,
          .compute_units = units,
          .max_workgroup_invocations = 1024,
          .storage_alignment = 16};
}

bool relay_kernel(const net::KernelChoice& c) {
  return c.variant == net::detail::kRelay || c.variant == net::detail::kBlockEnd;
}

std::optional<net::KernelChoice> relay_offer(const lower::Graph& graph, std::size_t node,
                                             const net::Target& target) {
  const std::vector<net::KernelChoice> all = require_value(net::candidates(graph, node, target));
  REQUIRE_FALSE(all.empty());
  CHECK_FALSE(relay_kernel(all.front()));
  const auto it = std::ranges::find_if(all, relay_kernel);
  return it == all.end() ? std::nullopt : std::optional(*it);
}

namespace {

// SPAN's layers, one after the other.
struct SpanBuilder {
  ModelBuilder m{};
  std::int64_t channels = 0;
  std::size_t seed = 80;

  void conv(const std::string& in, const std::string& out, std::int64_t cin, std::int64_t cout,
            std::int64_t side, float scale, std::int64_t stride = 1) {
    add_weight(m, "w_" + out, {cout, cin, side, side}, true, ++seed, scale);
    add_weight(m, "b_" + out, {cout}, true, ++seed, 0.5F);
    m.node("Conv", {in, "w_" + out, "b_" + out}, {out},
           {attr_ints("pads", {side / 2, side / 2, side / 2, side / 2}),
            attr_ints("strides", {stride, stride})});
  }
  // Two layers, to the output "s" + at: the second one adds what the first gives.
  void added(const std::string& in, const std::string& at, std::int64_t cin) {
    conv(in, "1" + at, cin, 64, 3, 0.1F);
    m.node("Relu", {"1" + at}, {"r" + at});
    conv(cin == 64 ? "r" + at : in, "2" + at, cin, 64, 3, 0.1F);
    m.node("Add", {"2" + at, "r" + at}, {"s" + at});
  }
  // The blocks after the tensor start, and what the 1 × 1 behind them reads.
  void blocks(int count, const std::string& joined) {
    std::string last = "start";
    std::string first_of_last;
    for (int b = 0; b < count; ++b) {
      const std::string at = std::to_string(b);
      conv(last, "c1" + at, channels, channels, 3, 0.1F);
      m.node("Relu", {"c1" + at}, {"r1" + at});
      conv("r1" + at, "c2" + at, channels, channels, 3, 0.1F);
      m.node("Relu", {"c2" + at}, {"r2" + at});
      conv("r2" + at, "c3" + at, channels, channels, 3, 0.1F);
      conv("c3" + at, "c4" + at, channels, channels, 1, 0.2F);
      m.node("Tanh", {"c4" + at}, {"a" + at}).node("Add", {"c3" + at, last}, {"s" + at});
      m.node("Mul", {"s" + at, "a" + at}, {"e" + at});
      last = "e" + at;
      first_of_last = "r1" + at;
    }
    m.node("Concat", {"start", last, "e0", first_of_last}, {joined}, {attr_int("axis", 1)});
  }
  lower::Graph graph() const {
    lower::Graph out = require_value(lower::load_onnx(m.bytes()));
    require_ok(lower::infer_shapes(out));
    return out;
  }
};

}  // namespace

lower::Graph span_trunk(std::int64_t channels, int blocks, std::int64_t height, std::int64_t width) {
  SpanBuilder span{.channels = channels};
  span.m.input("x", {1, kLayerInputs, height, width}, lower::onnx::kFloat16);
  span.conv("x", "start", kLayerInputs, channels, 1, 0.3F);
  span.blocks(blocks, "joined");
  span.conv("joined", "y", 4 * channels, 12, 1, 0.1F);
  span.m.output("y", lower::onnx::kFloat16);
  lower::Graph graph = span.graph();
  (void)require_value(lower::optimize(graph));
  return graph;
}

lower::Graph small_span(std::int64_t channels, int blocks, std::int64_t height, std::int64_t width,
                        lower::BlockMode cells) {
  SpanBuilder span{.channels = channels};
  span.m.input("x", {1, 3, 2 * height, 2 * width}, lower::onnx::kFloat16);
  span.m.node("SpaceToDepth", {"x"}, {"cells"}, {attr_int("blocksize", 2)});
  span.conv("cells", "start", 12, channels, 3, 0.2F);
  span.blocks(blocks, "joined");
  span.conv("joined", "closed", 4 * channels, channels, 1, 0.1F);
  span.conv("closed", "pixels", channels, 48, 3, 0.1F);
  span.m.node("DepthToSpace", {"pixels"}, {"y"}, {attr_int("blocksize", 4), attr_string("mode", "CRD")});
  span.m.output("y", lower::onnx::kFloat16);
  lower::Graph graph = span.graph();
  // ONNX has a single order for this node; the models have the other one, in several nodes that become this
  // one.
  for (lower::Node& n : graph.nodes)
    if (n.op == lower::OpKind::SpaceToDepth) std::get<lower::BlockAttrs>(n.attrs).mode = cells;
  (void)require_value(lower::optimize(graph));
  return graph;
}

lower::Graph three_chains(std::int64_t height, std::int64_t width) {
  SpanBuilder net{.channels = 64};
  net.m.input("x", {1, kLayerInputs, height, width}, lower::onnx::kFloat16);
  net.conv("x", "start", kLayerInputs, 64, 1, 0.3F);
  net.added("start", "a", 64);
  net.conv("sa", "wide", 64, 128, 3, 0.1F);
  net.added("wide", "b", 128);
  net.conv("sb", "last", 64, 64, 3, 0.1F);
  net.conv("last", "half", 64, 64, 3, 0.1F, 2);
  net.added("half", "c", 64);
  net.conv("sc", "y", 64, 12, 1, 0.1F);
  net.m.output("y", lower::onnx::kFloat16);
  lower::Graph graph = net.graph();
  (void)require_value(lower::optimize(graph));
  return graph;
}

std::vector<net::KernelChoice> relay_choices(const lower::Graph& graph, const net::Target& target) {
  net::Target plain = target;
  plain.matrix_units = plain.matrix_first = plain.matrix_f16_acc = plain.relay = false;
  std::vector<net::KernelChoice> choices = require_value(net::default_choices(graph, plain));
  lower::GraphIndex nodes(graph);
  for (std::size_t n = 0; n < graph.nodes.size(); ++n) {
    if (graph.nodes[n].op != lower::OpKind::Conv) continue;
    if (const auto choice = relay_offer(graph, n, target)) choices[n] = *choice;
    if (const auto ends = net::detail::ends_layer(graph, nodes, n, target))
      choices[n] = net::detail::ends_choice(*ends, n);
  }
  return choices;
}

net::Program lower_waves(const lower::Graph& graph, const std::vector<net::KernelChoice>& choices,
                         const net::Target& target, std::uint32_t waves) {
  net::BandProgram whole = require_value(net::lower_by_bands(graph, choices, target));
  if (waves == 1) return std::move(whole.program);
  const auto one_chain = [&](std::span<const net::CutLayer> run,
                             std::uint32_t) -> std::vector<net::WaveChain> {
    return {{.first = 0, .last = run.size(), .waves = waves}};
  };
  return require_value(net::in_waves(graph, whole, one_chain));
}

std::vector<RelayForm> relay_forms(NetRig& rig, std::uint32_t units) {
  require_f16(rig);
  if (!rig.target.f16_math) SKIP("no float16 compute on " << rig.context->caps().device_name);
  DeviceProfile card = profile_device(*rig.context);
  const bool taken = take_relay(card);
  std::vector<RelayForm> out;
  for (const net::MatrixForm form : matrix_forms(rig)) {
    // The products of sixteen inputs are wrong on the cards that ask for eight.
    const bool shipped = taken && (form == net::MatrixForm::ByEight || !rig.target.matrix_by_eight);
    if (form != net::MatrixForm::Emulated && !shipped) continue;
    RelayForm& f = out.emplace_back(RelayForm{.form = form, .target = target_in(rig, form)});
    f.target.relay = true;
    f.target.compute_units = units;
  }
  return out;
}

}  // namespace kirari::gpu::vk::test
