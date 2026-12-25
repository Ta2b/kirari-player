// The Winograd Convs whose weights stay in the registers of the subgroups (net/conv_resident_wino.h): each
// setting gives back the interpreter, whatever the size, the shares and the epilogue. A device without
// 16 × 16 × 16 matrices (a CPU driver) runs the same shader with its products written out.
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
#include "gpu/vulkan/backend/net/conv_resident_wino.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/tune/query.h"
#include "lower/graph.h"
#include "net_rig.h"

using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;

namespace {

struct Case {
  Layer layer;
  std::vector<std::uint32_t> tuning;  // outs, parts, chunk, groups, weights in columns
};

// Whether the device has the shared memory of the setting, and of the matrices of the products written out.
bool fits(const NetRig& rig, const Case& c, vk::net::MatrixForm form) {
  const vk::net::detail::ResidentWinoShape shape{.cin = static_cast<std::uint32_t>(c.layer.cin),
                                                 .cout = static_cast<std::uint32_t>(c.layer.cout),
                                                 .outs = c.tuning[0],
                                                 .parts = c.tuning[1],
                                                 .chunk = c.tuning[2]};
  const std::uint32_t written_out = form == vk::net::MatrixForm::Emulated ? 4096 : 0;
  return shape.shared_bytes() + written_out <= rig.target.max_shared_memory;
}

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
  REQUIRE(vk::net::detail::resident_wino_suits(graph, graph.nodes[node]));
  for (const vk::net::MatrixForm form : matrix_forms(rig)) {
    if (!fits(rig, c, form)) continue;
    for (const std::string_view variant : {"wino_resident", "wino_resident_acc16"}) {
      choices[node] = {.variant = std::string(variant), .tuning = c.tuning};
      INFO(layer.cin << " → " << layer.cout << ", end " << static_cast<int>(layer.end) << ", " << layer.n
                     << " × " << layer.h << " × " << layer.w << ": " << variant << " "
                     << vk::net::tuning_text(choices[node]) << ", " << form_name(form));
      vk::net::Program program = require_value(vk::net::lower(graph, choices, target_in(rig, form)));
      const auto got = run_program(rig, graph, std::move(program), inputs, std::chrono::seconds(120));
      REQUIRE(got.size() == want.size());
      require_close(got[0], want[0], variant.ends_with("_acc16") ? kReducedSums : kFp16, "output");
    }
  }
}

}  // namespace

TEST_CASE("Resident Winograd: the interpreter's outputs", "[vk_backend][net][conv][wino_resident]") {
  // One strip or several, whole or not, an odd number of rows, more groups than units.
  const std::array<Case, 13> cases{
      {{{.cin = 32, .cout = 32, .end = End::Same, .h = 9, .w = 70}, {1, 1, 2, 3, 0}},
       {{.cin = 32, .cout = 32, .end = End::Same, .h = 8, .w = 60}, {2, 1, 1, 5, 1}},
       {{.cin = 64, .cout = 64, .end = End::Same, .h = 11, .w = 31}, {2, 1, 2, 2, 0}},
       {{.cin = 64, .cout = 64, .end = End::Same, .h = 6, .w = 30}, {1, 2, 2, 4, 1}},
       {{.cin = 96, .cout = 96, .end = End::Same, .h = 5, .w = 40}, {1, 2, 2, 1, 0}},
       {{.cin = 48, .cout = 48, .end = End::Leaky, .h = 7, .w = 29}, {1, 1, 1, 9, 0}},
       {{.cin = 32, .cout = 32, .end = End::Leaky, .h = 9, .w = 60, .leaky_input = true}, {1, 1, 2, 3, 0}},
       {{.cin = 32, .cout = 32, .end = End::Same, .h = 8, .w = 45, .leaky_input = true}, {2, 1, 1, 2, 1}},
       {{.cin = 48, .cout = 16, .end = End::Relu, .n = 2, .h = 7, .w = 33}, {1, 1, 1, 3, 0}},
       {{.cin = 16, .cout = 32, .end = End::Plain, .h = 4, .w = 90}, {2, 1, 1, 2, 0}},
       {{.cin = 32, .cout = 32, .end = End::Residual, .h = 10, .w = 45}, {1, 1, 2, 2, 0}},
       {{.cin = 96, .cout = 96, .end = End::Same, .n = 2, .h = 7, .w = 33}, {1, 1, 2, 3, 1}},
       {{.cin = 128, .cout = 128, .end = End::Same, .h = 6, .w = 31}, {1, 2, 4, 1, 0}}}};
  NetRig rig = make_net_rig();
  require_f16(rig);
  if (!rig.target.f16_math) SKIP("no float16 compute on " << rig.context->caps().device_name);
  for (const Case& c : cases) check(rig, c);
  release_pipelines(rig);
}
