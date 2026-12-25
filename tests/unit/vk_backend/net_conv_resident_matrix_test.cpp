// The Convs whose weights stay in the registers of the subgroups (net/conv_resident_matrix.h): each setting
// gives back the interpreter, whatever the strip, the shares and the epilogue. A device without 16 × 16 × 16
// matrices (a CPU driver) runs the same shader with its products written out.
#include <array>
#include <chrono>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "conv_layer.h"
#include "gpu/vulkan/backend/net/conv_matrix.h"
#include "gpu/vulkan/backend/net/conv_resident_matrix.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/tune/query.h"
#include "lower/graph.h"
#include "net_rig.h"

using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;

namespace {

struct Case {
  Layer layer;
  std::vector<std::uint32_t> tuning;  // tm, outs, parts, shares, columns, groups, weights in columns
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
  for (const vk::net::MatrixForm form : matrix_forms(rig)) {
    for (const std::string_view variant : {"matrix_resident", "matrix_resident_acc16"}) {
      choices[node] = {.variant = std::string(variant), .tuning = c.tuning};
      INFO(layer.cin << " → " << layer.cout << ", " << layer.kh << " × " << layer.kw << " / " << layer.stride
                     << ", end " << static_cast<int>(layer.end) << ", " << layer.n << " × " << layer.h
                     << " × " << layer.w << ": " << variant << " " << vk::net::tuning_text(choices[node])
                     << ", " << form_name(form));
      vk::net::Program program = require_value(vk::net::lower(graph, choices, target_in(rig, form)));
      const auto got = run_program(rig, graph, std::move(program), inputs, std::chrono::seconds(120));
      REQUIRE(got.size() == want.size());
      require_close(got[0], want[0], variant.ends_with("_acc16") ? kReducedSums : kFp16, "output");
    }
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

TEST_CASE("Resident matrices: the residual chains of RIFE", "[vk_backend][net][conv][matrix_resident]") {
  const std::array<Case, 6> cases{
      {{{.cin = 64, .cout = 64, .end = End::Same, .h = 19, .w = 50}, {1, 1, 1, 4, 2, 3, 0}},
       {{.cin = 32, .cout = 32, .end = End::Same, .h = 9, .w = 64}, {1, 2, 1, 1, 4, 1, 0}},
       {{.cin = 32, .cout = 32, .end = End::Same, .h = 9, .w = 70}, {2, 1, 1, 2, 1, 5, 1}},
       {{.cin = 96, .cout = 96, .end = End::Same, .h = 11, .w = 30}, {1, 1, 2, 3, 1, 40, 0}},
       {{.cin = 48, .cout = 48, .end = End::Same, .h = 7, .w = 32}, {1, 1, 3, 1, 2, 2, 0}},
       {{.cin = 64, .cout = 64, .end = End::Same, .n = 2, .h = 8, .w = 33}, {1, 2, 4, 1, 1, 7, 1}}}};
  check_all(cases);
}

TEST_CASE("Resident matrices: other windows", "[vk_backend][net][conv][matrix_resident]") {
  const std::array<Case, 6> cases{
      {{{.cin = 28, .cout = 48, .end = End::Leaky, .h = 23, .w = 77, .stride = 2}, {1, 3, 1, 1, 2, 4, 0}},
       {{.cin = 15, .cout = 32, .end = End::Leaky, .h = 24, .w = 64, .stride = 2}, {2, 1, 1, 2, 1, 1, 0}},
       {{.cin = 32, .cout = 32, .end = End::Relu, .n = 2, .h = 17, .w = 35, .stride = 2},
        {1, 1, 2, 2, 1, 6, 0}},
       {{.cin = 48, .cout = 64, .kh = 1, .kw = 1, .end = End::Plain, .h = 9, .w = 40}, {1, 2, 1, 2, 2, 3, 0}},
       {{.cin = 20, .cout = 16, .kh = 5, .kw = 3, .end = End::Relu, .h = 13, .w = 20}, {1, 1, 2, 1, 1, 2, 0}},
       {{.cin = 16, .cout = 16, .end = End::Leaky, .h = 6, .w = 130}, {4, 1, 1, 1, 2, 9, 0}}}};
  check_all(cases);
}

TEST_CASE("Resident matrices: an activation of the input", "[vk_backend][net][conv][matrix_resident]") {
  const std::array<Case, 3> cases{
      {{{.cin = 32, .cout = 32, .end = End::Leaky, .h = 9, .w = 40, .leaky_input = true},
        {1, 1, 1, 2, 1, 3, 0}},
       {{.cin = 32, .cout = 32, .end = End::Same, .h = 9, .w = 32, .leaky_input = true},
        {1, 2, 1, 1, 2, 2, 0}},
       {{.cin = 20, .cout = 48, .end = End::Leaky, .h = 13, .w = 40, .stride = 2, .leaky_input = true},
        {1, 1, 2, 3, 1, 4, 1}}}};
  check_all(cases);
}

TEST_CASE("Resident matrices: outputs stored value by value", "[vk_backend][net][conv][matrix_resident]") {
  const std::array<Case, 6> cases{
      {{{.cin = 32, .cout = 40, .end = End::Output, .h = 9, .w = 37}, {1, 1, 1, 3, 1, 5, 0}},
       {{.cin = 32, .cout = 32, .end = End::Residual, .h = 9, .w = 37}, {1, 1, 1, 2, 2, 1, 0}},
       {{.cin = 32, .cout = 32, .end = End::Residual, .h = 9, .w = 32}, {1, 1, 2, 1, 1, 3, 0}},
       {{.cin = 48, .cout = 48, .end = End::PRelu, .h = 9, .w = 20}, {1, 1, 1, 3, 1, 2, 0}},
       {{.cin = 32, .cout = 32, .end = End::Gate, .h = 9, .w = 20}, {1, 1, 1, 2, 1, 4, 0}},
       {{.cin = 32, .cout = 48, .end = End::SpaceCrd, .h = 9, .w = 20}, {1, 1, 2, 3, 1, 60, 0}}}};
  check_all(cases);
}
