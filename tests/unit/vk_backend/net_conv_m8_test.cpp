// The Convs on matrices of eight rows, those of Intel's XMX (net/conv_m8.h): their tiles read in the driver's
// properties; offered by driver, under Target::matrix_m8 only, behind the direct kernel; lowered with their
// constants, their grid and their subgroup required; the pairs of weights in the order in which the lanes
// hold a matrix; each setting gives back the interpreter: 3 × 3, 1 × 1 and narrow windows, strides and
// dilations, channels that fill their tiles or not, each epilogue, several images. A device without these
// matrices (a CPU driver) runs the same shader with its products written out (KIRARI_M8_EMULATED, module of
// this executable).
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <string>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "conv_layer.h"
#include "gpu/vulkan/backend/device/profile.h"
#include "gpu/vulkan/backend/net/conv_m8.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/tune/autotune.h"
#include "gpu/vulkan/backend/tune/deduced.h"
#include "gpu/vulkan/backend/tune/query.h"
#include "kernels/ref/half.h"
#include "kirari_vk_backend_spirv.h"
#include "kirari_vk_backend_tests_spirv.h"
#include "lower/graph.h"
#include "net_rig.h"
#include "spirv_shared.h"

using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;
using kirari::RefusalCode;

namespace {

// An Intel card, without a GPU: Xe2 (16 lanes) or Arc A (8).
vk::net::Target xmx_target(std::uint32_t lanes = 16) {
  return {.f16_storage = true,
          .f16_math = true,
          .matrix_m8 = lanes,
          .subgroup_size = 32,
          .subgroup_min = lanes,
          .subgroup_max = 32,
          .max_shared_memory = 49152,
          .max_workgroup_invocations = 1024};
}
// The same card, its matrices not offered.
vk::net::Target plain_target() {
  vk::net::Target target = xmx_target();
  target.matrix_m8 = 0;
  return target;
}

std::vector<vk::net::KernelChoice> m8_candidates(const Layer& layer, const vk::net::Target& target) {
  const kirari::lower::Graph graph = conv_layer(layer);
  std::vector<vk::net::KernelChoice> out =
      require_value(vk::net::candidates(graph, tested_node(graph), target));
  std::erase_if(out, [](const vk::net::KernelChoice& c) { return c.variant != "coopmat_m8"; });
  return out;
}

vk::net::KernelChoice m8(std::uint32_t rows, std::uint32_t outs) {
  return {.variant = "coopmat_m8", .tuning = {rows, outs}};
}

VkCooperativeMatrixPropertiesKHR tile(std::uint32_t m, std::uint32_t n, std::uint32_t k,
                                      VkComponentTypeKHR in, VkComponentTypeKHR out,
                                      VkScopeKHR scope = VK_SCOPE_SUBGROUP_KHR) {
  return {.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR,
          .MSize = m,
          .NSize = n,
          .KSize = k,
          .AType = in,
          .BType = in,
          .CType = out,
          .ResultType = out,
          .saturatingAccumulation = VK_FALSE,
          .scope = scope};
}

struct M8Rig {
  NetRig rig;
  bool as_shipped = false;  // the device has the matrices of the shipped module, in this many lanes
};

M8Rig m8_rig(std::uint32_t lanes) {
  M8Rig m{.rig = make_net_rig()};
  vk::net::Target& t = m.rig.target;
  require_f16(m.rig);
  m.as_shipped = vk::profile_device(*m.rig.context).matrix_m8_lanes == lanes;
  t.matrix_units = t.matrix_first = false;
  t.matrix_m8 = lanes;
  return m;
}

// The module of the program replaced by the one that writes its products out: the cache keeps the first
// module loaded under a name.
void emulate(NetRig& rig, vk::net::Program& program) {
  for (vk::net::Dispatch& d : program.dispatches) {
    if (d.shader != vk::net::detail::kMatrixM8Shader) continue;
    d.subgroup = 0;
    (void)require_value(rig.pipelines->get({.shader = d.shader,
                                            .constants = d.constants,
                                            .buffers = static_cast<std::uint32_t>(d.bindings.size()),
                                            .spirv = spirv::words("m8_emulated")}));
  }
}

// Every setting offered for the layers, against the interpreter; the number of settings run.
std::size_t check_layers(std::uint32_t lanes, std::initializer_list<Layer> layers) {
  M8Rig m = m8_rig(lanes);
  NetRig& rig = m.rig;
  std::size_t checked = 0;
  for (const Layer& layer : layers) {
    const kirari::lower::Graph graph = conv_layer(layer);
    const std::size_t node = tested_node(graph);
    const std::vector<kirari::lower::NamedValue> inputs{
        {"x", test_values(kirari::lower::DataType::F16, {layer.n, kLayerInputs, layer.h, layer.w}, 67)}};
    const std::vector<kirari::lower::Value> want = run_reference(graph, inputs);
    std::vector<vk::net::KernelChoice> choices = require_value(vk::net::default_choices(graph, rig.target));
    for (const vk::net::KernelChoice& setting : m8_candidates(layer, rig.target)) {
      INFO(layer.cin << " → " << layer.cout << ", " << layer.kh << " × " << layer.kw << ", stride "
                     << layer.stride << ", dilation " << layer.dilation << ", end "
                     << static_cast<int>(layer.end) << ": " << vk::net::tuning_text(setting) << " in "
                     << lanes << " lanes");
      choices[node] = setting;
      vk::net::Program program = require_value(vk::net::lower(graph, choices, rig.target));
      if (!m.as_shipped) emulate(rig, program);
      const auto got = run_program(rig, graph, std::move(program), inputs, std::chrono::seconds(120));
      REQUIRE(got.size() == want.size());
      require_close(got[0], want[0], kFp16, "output");
      ++checked;
    }
  }
  release_pipelines(rig);
  return checked;
}

}  // namespace

// --- Device ---

// Mesa's lists (src/intel/dev/intel_device_info.c): Xe2 in 8 × 16 × 16, DG2 (Arc A) in 8 × 8 × 16.
TEST_CASE("Profile: tiles of eight rows read in the driver's properties",
          "[vk_backend][conv][m8][no_device]") {
  constexpr auto kF16 = VK_COMPONENT_TYPE_FLOAT16_KHR;
  constexpr auto kF32 = VK_COMPONENT_TYPE_FLOAT32_KHR;
  constexpr auto kS8 = VK_COMPONENT_TYPE_SINT8_KHR;
  constexpr auto kS32 = VK_COMPONENT_TYPE_SINT32_KHR;
  const std::vector xe2{tile(8, 16, 16, kF16, kF16), tile(8, 16, 16, kF16, kF32), tile(8, 16, 32, kS8, kS32)};
  const vk::MatrixTiles x = vk::matrix_tiles(xe2);
  CHECK(x.m8_columns == 16U);
  CHECK_FALSE(x.f32_sums);
  CHECK_FALSE(x.f16_sums);
  CHECK(x.shapes.find("8×16×16 f16→f32") != std::string::npos);
  const std::vector dg2{tile(8, 8, 16, kF16, kF32), tile(8, 8, 32, kS8, kS32)};
  const vk::MatrixTiles a = vk::matrix_tiles(dg2);
  CHECK(a.m8_columns == 8U);
  CHECK_FALSE(a.f32_sums);
  CHECK(a.shapes == "8×8×16 f16→f32, 8×8×32 s8→s32");
  // A workgroup tile, or one with float16 sums only, does not count.
  CHECK(vk::matrix_tiles(std::vector{tile(8, 16, 16, kF16, kF32, VK_SCOPE_WORKGROUP_KHR)}).m8_columns == 0U);
  CHECK(vk::matrix_tiles(std::vector{tile(8, 16, 16, kF16, kF16)}).m8_columns == 0U);
  // A device in 16 × 16 × 16 (RDNA 3): none of them.
  const std::vector rdna3{tile(16, 16, 16, kF16, kF32), tile(16, 16, 16, kF16, kF16),
                          tile(16, 16, 16, kS8, kS32)};
  const vk::MatrixTiles r = vk::matrix_tiles(rdna3);
  CHECK(r.f32_sums);
  CHECK(r.f16_sums);
  CHECK(r.s8_columns);
  CHECK_FALSE(r.s8_s32_sums);
  CHECK(r.m8_columns == 0U);
}

// The float16 tiles of NVIDIA's list, on a T4 and on an L4.
TEST_CASE("Profile: products of eight outputs read in the driver's properties",
          "[vk_backend][conv][m8][artcnn][no_device]") {
  constexpr auto kF16 = VK_COMPONENT_TYPE_FLOAT16_KHR;
  constexpr auto kF32 = VK_COMPONENT_TYPE_FLOAT32_KHR;
  const std::vector nvidia{tile(16, 16, 16, kF16, kF16), tile(16, 16, 16, kF16, kF32),
                           tile(16, 8, 16, kF16, kF16),  tile(16, 8, 16, kF16, kF32),
                           tile(16, 8, 8, kF16, kF16),   tile(16, 8, 8, kF16, kF32)};
  const vk::MatrixTiles all = vk::matrix_tiles(nvidia);
  CHECK(all.f16_thin);
  CHECK(all.f32_sums);
  CHECK(all.f16_sums);
  // Both sizes of input are needed, in float16 sums.
  CHECK_FALSE(vk::matrix_tiles(std::vector{tile(16, 8, 16, kF16, kF16)}).f16_thin);
  CHECK_FALSE(vk::matrix_tiles(std::vector{tile(16, 8, 8, kF16, kF16)}).f16_thin);
  CHECK_FALSE(
      vk::matrix_tiles(std::vector{tile(16, 8, 16, kF16, kF32), tile(16, 8, 8, kF16, kF32)}).f16_thin);
}

TEST_CASE("Profile: matrices of eight rows offered by driver, under keys of their own",
          "[vk_backend][conv][m8][no_device]") {
  vk::DeviceProfile card;
  card.driver = vk::DriverKind::IntelMesa;
  card.stable_key = "8086:e20b:Intel open-source Mesa driver";
  card.key = card.stable_key + ":Mesa 26.3:0";
  card.matrix_m8_lanes = 16;
  vk::DeviceProfile mesa = card;
  REQUIRE(vk::take_matrix_m8(mesa));
  CHECK(mesa.target.matrix_m8 == 16U);
  CHECK(mesa.key != card.key);
  CHECK(mesa.stable_key != card.stable_key);
  vk::DeviceProfile windows = card;
  windows.driver = vk::DriverKind::IntelWindows;
  CHECK_FALSE(vk::take_matrix_m8(windows));
  CHECK(windows.target.matrix_m8 == 0U);
  CHECK(windows.key == card.key);
  CHECK(vk::take_matrix_m8(windows, true));
  CHECK(windows.target.matrix_m8 == 16U);
  vk::DeviceProfile none = card;
  none.matrix_bytes = true;
  vk::drop_matrices(none);
  CHECK_FALSE(none.matrix_bytes);
  CHECK_FALSE(vk::take_matrix_m8(none, true));
}

// --- Candidates and lowering ---

TEST_CASE("Conv on matrices of eight rows: offered with its tiles only, behind the direct kernel",
          "[vk_backend][conv][m8][no_device]") {
  const Layer wide{.cin = 64, .cout = 64};
  using Choices = std::vector<vk::net::KernelChoice>;
  for (const std::uint32_t lanes : {8U, 16U}) {
    const vk::net::Target target = xmx_target(lanes);
    CHECK(m8_candidates(wide, target) == Choices{m8(2, 32), m8(1, 64), m8(4, 16)});
    // A 1 × 1 reads its inputs once for the most outputs.
    CHECK(m8_candidates({.cin = 256, .cout = 64, .kh = 1, .kw = 1}, target) ==
          Choices{m8(1, 64), m8(2, 32), m8(4, 16)});
    // The outputs of a group divide those of the layer, rounded to 16.
    CHECK(m8_candidates({.cin = 48, .cout = 48}, target) == Choices{m8(2, 24), m8(1, 48), m8(4, 16)});
    CHECK(m8_candidates({.cin = 32, .cout = 20}, target) == Choices{m8(2, 32), m8(1, 32), m8(4, 16)});
  }
  const kirari::lower::Graph graph = conv_layer(wide);
  const std::size_t node = tested_node(graph);
  const auto all = require_value(vk::net::candidates(graph, node, xmx_target()));
  CHECK(all.front().variant == "direct");
  // The other candidates are those of the card without it.
  const auto without = require_value(vk::net::candidates(graph, node, plain_target()));
  CHECK(all.size() == without.size() + 3);
  CHECK(std::ranges::none_of(without, [](const auto& c) { return c.variant == "coopmat_m8"; }));
  // The first Conv reads the graph's input, outside Nhwc16.
  CHECK(std::ranges::none_of(require_value(vk::net::candidates(graph, 0, xmx_target())),
                             [](const auto& c) { return c.variant == "coopmat_m8"; }));
}

TEST_CASE("Conv on matrices of eight rows: timed at the first opening, under the strict gate too",
          "[vk_backend][conv][m8][no_device]") {
  const kirari::lower::Graph graph = conv_layer({.cin = 64, .cout = 64});
  const auto all = require_value(vk::net::candidates(graph, tested_node(graph), xmx_target()));
  constexpr std::uint64_t kLarge = std::uint64_t{1} << 34U;
  for (const bool strict : {false, true})
    CHECK(vk::net::challengers(xmx_target(), all, kLarge, strict) ==
          std::vector<vk::net::KernelChoice>{m8(2, 32)});
  CHECK(vk::net::challengers(plain_target(), all, kLarge, false).empty());
  CHECK_FALSE(vk::net::announced_precision(m8(2, 32)));
}

TEST_CASE("Conv on matrices of eight rows: constants, grid, module and subgroup of the dispatch",
          "[vk_backend][conv][m8][no_device]") {
  const kirari::lower::Graph graph = conv_layer({.cin = 48, .cout = 40, .end = End::SpaceCrd, .n = 2});
  const std::size_t node = tested_node(graph);
  const auto lowered = [&](const vk::net::Target& target, const vk::net::KernelChoice& choice) {
    std::vector<vk::net::KernelChoice> choices = require_value(vk::net::default_choices(graph, target));
    choices[node] = choice;
    return vk::net::lower(graph, choices, target);
  };
  for (const std::uint32_t lanes : {8U, 16U}) {
    const vk::net::Program program = require_value(lowered(xmx_target(lanes), m8(2, 24)));
    const auto d =
        std::ranges::find(program.dispatches, static_cast<std::uint32_t>(node), &vk::net::Dispatch::node);
    REQUIRE(d != program.dispatches.end());
    CHECK(d->shader == "net_conv_m8_f16");
    CHECK(d->subgroup == lanes);
    // 30 ROWS, 31 the group's invocations, 32 LANES, 33 OUTS, 34 and 35 DepthToSpace (2, CRD).
    REQUIRE(d->constants.size() == 36U);
    CHECK(std::vector<std::uint32_t>(d->constants.begin() + 30, d->constants.end()) ==
          std::vector<std::uint32_t>{2, lanes, lanes, 24, 2, 1});
    // 17 columns, 11 rows by two, 48 channels by 24 in two images.
    CHECK(d->groups == std::array<std::uint32_t, 3>{(17 + lanes - 1) / lanes, 6, 4});
  }
  // Too many sums for the registers, outputs that do not divide those of the layer, incomplete.
  for (const vk::net::KernelChoice& choice : {m8(2, 48), m8(1, 32), m8(1, 12), m8(0, 16)})
    require_refusal(lowered(xmx_target(), choice), RefusalCode::FeatureUnavailable);
  require_refusal(lowered(xmx_target(), {.variant = "coopmat_m8", .tuning = {2}}),
                  RefusalCode::InputMismatch);
  require_refusal(lowered(plain_target(), m8(2, 24)), RefusalCode::FeatureUnavailable);
}

// A subgroup that waited for others, or a shared array that the driver places elsewhere, has already lost the
// device (net/lower_detail.h, matrix_shared_bytes): this kernel has neither.
TEST_CASE("Conv on matrices of eight rows: no shared memory", "[vk_backend][conv][m8][no_device]") {
  const auto words = vk::net::spirv::words(vk::net::detail::kMatrixM8Shader);
  REQUIRE_FALSE(words.empty());
  CHECK(spirv_uses_matrices(words));
  const auto shared = spirv_shared_sizes(words, {});
  REQUIRE(shared);
  CHECK(shared->empty());
}

// Where Mesa's Intel compiler places the elements of an 8 × 16 float16 matrix
// (brw_nir_lower_cooperative_matrix): row after row, pairs of columns in the lanes, eight per row.
TEST_CASE("Conv on matrices of eight rows: each lane reads the pairs that it holds",
          "[vk_backend][conv][m8][no_device]") {
  constexpr std::uint32_t kIn = 32;
  constexpr std::uint32_t kOut = 16;
  kirari::lower::Tensor w;
  w.value.f.resize(std::size_t{kOut} * kIn);
  for (std::uint32_t o = 0; o < kOut; ++o)
    for (std::uint32_t i = 0; i < kIn; ++i) w.value.f[(o * kIn) + i] = static_cast<float>((o * kIn) + i);
  for (const std::uint32_t lanes : {8U, 16U}) {
    const vk::net::detail::MatrixM8Shape shape{.cin = kIn, .cout = kOut, .lanes = lanes};
    const std::vector<std::byte> bytes = vk::net::detail::matrix_m8_weights(w, shape);
    std::vector<std::uint16_t> halves(bytes.size() / 2);
    std::memcpy(halves.data(), bytes.data(), bytes.size());
    REQUIRE(halves.size() == std::size_t{kIn} * kOut);
    const std::uint32_t held = 128 / lanes;  // float16 of a lane
    bool placed = true;
    for (std::uint32_t at = 0; at < halves.size(); ++at) {
      const std::uint32_t lane = at % 128 / held;
      const std::uint32_t pair = at % held / 2;  // of the lane
      const std::uint32_t row = (pair * (lanes / 8)) + (lane / 8);
      const std::uint32_t in = (at / 256 * 16) + (lane % 8 * 2) + (at % 2);
      const std::uint32_t out = (at / 128 % 2 * 8) + row;
      placed = placed && kirari::kernels::ref::half_to_float(halves[at]) == w.value.f[(out * kIn) + in];
    }
    INFO(lanes << " lanes");
    CHECK(placed);
  }
}

// --- Outputs ---

TEST_CASE("Conv on matrices of eight rows: the 3 × 3 give back the interpreter",
          "[vk_backend][net][conv][m8]") {
  for (const std::uint32_t lanes : {16U, 8U}) {
    const std::size_t checked =
        check_layers(lanes, {{.cin = 64, .cout = 64, .end = End::Relu},
                             {.cin = 48, .cout = 48, .end = End::Residual, .n = 2, .h = 6},
                             {.cin = 32, .cout = 48, .end = End::SpaceCrd},
                             {.cin = 33, .cout = 21, .end = End::PRelu},
                             {.cin = 12, .cout = 24, .end = End::SpaceDcr},
                             {.cin = 16, .cout = 8, .end = End::Output},
                             {.cin = 24, .cout = 24, .end = End::Same, .h = 9, .leaky_input = true}});
    CHECK(checked == 21U);
  }
}

TEST_CASE("Conv on matrices of eight rows: windows, strides and dilations give back the interpreter",
          "[vk_backend][net][conv][m8]") {
  for (const std::uint32_t lanes : {16U, 8U}) {
    const std::size_t checked =
        check_layers(lanes, {{.cin = 64, .cout = 64, .kh = 1, .kw = 1, .end = End::Gate},
                             {.cin = 80, .cout = 32, .kh = 1, .kw = 1, .end = End::Relu, .n = 2},
                             {.cin = 24, .cout = 40, .end = End::Relu, .stride = 2},
                             {.cin = 32, .cout = 32, .end = End::Leaky, .h = 13, .dilation = 2},
                             {.cin = 16, .cout = 16, .kh = 5, .kw = 1, .end = End::Relu},
                             {.cin = 16, .cout = 16, .kh = 1, .kw = 5, .end = End::Relu}});
    CHECK(checked == 18U);
  }
}
