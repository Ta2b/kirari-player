// The first Conv of a network split on its input's channels (net/head_split.h, split_head): with the
// interpreter, the fixed part and the remainder give back the whole network, padding channels included; and
// after the passes, one writes and the other reads the fixed sums by packs of sixteen channels.
#include <cstddef>
#include <cstdint>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../lower/onnx_builder.h"
#include "gpu/vulkan/backend/net/head_split.h"
#include "lower/graph.h"
#include "lower/import.h"
#include "lower/passes.h"
#include "lower/shape.h"
#include "net_rig.h"
#include "test_models.h"

using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;
using kirari::lower::test::attr_float;
using kirari::lower::test::attr_ints;
using kirari::lower::test::ModelBuilder;

namespace {

constexpr std::int64_t kIn = 40;
constexpr std::int64_t kFixed = 13;
constexpr std::int64_t kPadded = 32;  // the 27 others, by packs of sixteen
constexpr std::int64_t kOut = 48;
constexpr std::int64_t kH = 6;
constexpr std::int64_t kW = 10;

std::vector<float> ramp(std::int64_t count, float step) {
  std::vector<float> v(static_cast<std::size_t>(count));
  for (std::size_t i = 0; i < v.size(); ++i) v[i] = (static_cast<float>(i % 29) - 14.0F) * step;
  return v;
}

// A Conv of stride 2 and its LeakyRelu, like the head of a block of DistilDRBA.
kirari::lower::Graph whole_head() {
  ModelBuilder m;
  m.input("x", {1, kIn, kH, kW});
  m.weight("w", {kOut, kIn, 3, 3}, ramp(kOut * kIn * 9, 0.004F));
  m.weight("b", {kOut}, ramp(kOut, 0.03F));
  m.node("Conv", {"x", "w", "b"}, {"c"},
         {attr_ints("kernel_shape", {3, 3}), attr_ints("strides", {2, 2}), attr_ints("pads", {1, 1, 1, 1})});
  m.node("LeakyRelu", {"c"}, {"y"}, {attr_float("alpha", 0.2F)});
  m.output("y");
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(m.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  return graph;
}

// Channels [first, first + count) of the whole input, then zeros up to channels.
kirari::lower::Value channels_of(const kirari::lower::Value& x, std::int64_t first, std::int64_t count,
                                 std::int64_t channels) {
  kirari::lower::Value out = x;
  out.dims[1] = channels;
  const auto from = x.f.begin() + static_cast<std::ptrdiff_t>(first * kH * kW);
  out.f.assign(from, from + static_cast<std::ptrdiff_t>(count * kH * kW));
  out.f.resize(static_cast<std::size_t>(channels * kH * kW), 0.0F);
  return out;
}

}  // namespace

TEST_CASE("Network: a head split on its input's channels", "[vk_backend][net][head_split][no_device]") {
  const kirari::lower::Graph whole = whole_head();
  kirari::lower::Graph fixed = whole;
  kirari::lower::Graph rest = whole;
  require_ok(vk::net::split_head(fixed, static_cast<int>(kFixed), true, true));
  require_ok(vk::net::split_head(rest, static_cast<int>(kFixed), false, true));
  const kirari::lower::Value x = test_values(kirari::lower::DataType::F32, {1, kIn, kH, kW}, 11, -1.0F, 1.0F);

  SECTION("the interpreter's values") {
    using Inputs = std::vector<kirari::lower::NamedValue>;
    const auto want = run_reference(whole, Inputs{{"x", x}});
    const auto sums = run_reference(fixed, Inputs{{"x", channels_of(x, 0, kFixed, kFixed)}});
    REQUIRE(sums.size() == 1);
    const auto got =
        run_reference(rest, Inputs{{"x", channels_of(x, kFixed, kIn - kFixed, kPadded)}, {"fixed", sums[0]}});
    REQUIRE(got.size() == want.size());
    require_close(got[0], want[0], kFp32, "y");
  }
  SECTION("the layout of the fixed sums") {
    const kirari::lower::OptimizeOptions options{
        .input_nhwc = true, .input_nhwc_external = true, .output_nhwc_external = true};
    REQUIRE(kirari::lower::optimize(fixed, options).has_value());
    REQUIRE(kirari::lower::optimize(rest, options).has_value());
    vk::net::fixed_part_as_nhwc(rest);
    CHECK(fixed.tensors[fixed.outputs[0]].layout == kirari::lower::Layout::Nhwc16);
    REQUIRE(rest.inputs.size() == 2);
    REQUIRE(rest.nodes.size() == 1);
    CHECK(rest.tensors[rest.inputs[1]].layout == kirari::lower::Layout::Nhwc16);
    CHECK(rest.tensors[rest.inputs[1]].dims == fixed.tensors[fixed.outputs[0]].dims);
  }
}
