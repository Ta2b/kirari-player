// The 3 × 3 Convs that keep their sums in registers (net/conv_held_sums.h): each setting gives back the
// interpreter, whatever the strips, the shares, the steps and the stride. A device without 16 × 16 × 16
// matrices (a CPU driver) runs the same shader with its products written out, and its subgroups in step.
#include <array>
#include <chrono>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "conv_layer.h"
#include "gpu/vulkan/backend/net/conv_held_sums.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/tune/query.h"
#include "lower/graph.h"
#include "net_rig.h"

using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;

namespace {

struct Case {
  Layer layer;
  std::vector<std::uint32_t> tuning;  // shares, slots, team, movers, depth, groups
};

void check(NetRig& rig, const Case& c) {
  const Layer& layer = c.layer;
  const kirari::lower::Graph graph = conv_layer(layer);
  const std::size_t node = tested_node(graph);
  const std::vector<kirari::lower::NamedValue> inputs{
      {"x", test_values(kirari::lower::DataType::F16, {layer.n, kLayerInputs, layer.h, layer.w}, 67)}};
  const std::vector<kirari::lower::Value> want = run_reference(graph, inputs);
  vk::net::Target plain = rig.target;
  plain.matrix_units = plain.matrix_first = plain.matrix_f16_acc = false;
  std::vector<vk::net::KernelChoice> choices = require_value(vk::net::default_choices(graph, plain));
  choices[node] = {.variant = std::string(vk::net::detail::kHeldSums), .tuning = c.tuning};
  for (const vk::net::MatrixForm form : matrix_forms(rig)) {
    INFO(layer.cin << " → " << layer.cout << " / " << layer.stride << ", end " << static_cast<int>(layer.end)
                   << ", " << layer.n << " × " << layer.h << " × " << layer.w << ": "
                   << vk::net::tuning_text(choices[node]) << ", " << form_name(form));
    vk::net::Program program = require_value(vk::net::lower(graph, choices, target_in(rig, form)));
    const auto got = run_program(rig, graph, std::move(program), inputs, std::chrono::seconds(120));
    REQUIRE(got.size() == want.size());
    require_close(got[0], want[0], kFp16, "output");
  }
}

void check_all(std::span<const Case> cases) {
  NetRig rig = make_net_rig();
  require_f16(rig);
  if (!rig.target.f16_math) SKIP("no float16 compute on " << rig.context->caps().device_name);
  for (const Case& c : cases) check(rig, c);
  release_pipelines(rig);
}

}  // namespace

TEST_CASE("Held sums: the residual layers of the interpolation networks",
          "[vk_backend][net][conv][held_sums]") {
  const std::array<Case, 8> cases{{
      // Inputs that do not fill their last sixteen.
      {.layer = {.cin = 100, .cout = 96, .end = End::Leaky, .n = 2, .h = 9, .w = 28},
       .tuning = {3, 2, 2, 2, 1, 5}},
      {.layer = {.cin = 192, .cout = 192, .end = End::Same, .h = 5, .w = 30}, .tuning = {2, 2, 1, 2, 2, 2}},
      {.layer = {.cin = 128, .cout = 128, .end = End::Same, .h = 9, .w = 28}, .tuning = {2, 2, 2, 2, 2, 7}},
      {.layer = {.cin = 96, .cout = 96, .end = End::Same, .h = 17, .w = 50}, .tuning = {3, 2, 2, 4, 1, 5}},
      {.layer = {.cin = 64, .cout = 64, .end = End::Same, .h = 7, .w = 33}, .tuning = {1, 2, 1, 3, 2, 3}},
      {.layer = {.cin = 32, .cout = 32, .end = End::Same, .n = 2, .h = 6, .w = 20},
       .tuning = {1, 2, 1, 2, 1, 24}},
      {.layer = {.cin = 32, .cout = 32, .end = End::Same, .h = 1, .w = 40}, .tuning = {2, 2, 2, 2, 2, 1}},
      {.layer = {.cin = 48, .cout = 48, .end = End::Relu, .h = 12, .w = 16}, .tuning = {3, 3, 1, 1, 1, 4}},
  }};
  check_all(cases);
}

TEST_CASE("Held sums: the Convs of stride 2 before them", "[vk_backend][net][conv][held_sums]") {
  const std::array<Case, 5> cases{{
      {.layer = {.cin = 96, .cout = 192, .end = End::Leaky, .h = 14, .w = 60, .stride = 2},
       .tuning = {2, 2, 1, 2, 1, 4}},
      {.layer = {.cin = 64, .cout = 128, .end = End::Leaky, .h = 18, .w = 64, .stride = 2},
       .tuning = {2, 2, 2, 2, 1, 5}},
      {.layer = {.cin = 48, .cout = 96, .end = End::Leaky, .h = 11, .w = 37, .stride = 2},
       .tuning = {3, 2, 1, 2, 1, 3}},
      {.layer = {.cin = 16, .cout = 32, .end = End::Leaky, .n = 2, .h = 12, .w = 40, .stride = 2},
       .tuning = {1, 2, 1, 1, 1, 9}},
      {.layer = {.cin = 32, .cout = 16, .end = End::Relu, .h = 2, .w = 2, .stride = 2},
       .tuning = {1, 2, 2, 2, 2, 1}},
  }};
  check_all(cases);
}
