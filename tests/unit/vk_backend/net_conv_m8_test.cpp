// The coopmat_m8 variant (8 × 16 × 16 tiles of Intel Xe2, net/conv_m8.h): tiles read from the driver's
// properties, offered only where they are advertised and where subgroups of 16 can be required, always behind
// the direct kernel; lowered with its kernel, its constants, its weights stored like the coopmat variant and
// subgroups of 16 required; shared memory counted by the host equal to the one the SPIR-V module declares
// (evaluated with the dispatch's constants). On a device that advertises these tiles, its outputs against the
// interpreter; elsewhere (lavapipe), it is not run.
#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../lower/onnx_builder.h"
#include "gpu/vulkan/backend/device/profile.h"
#include "gpu/vulkan/backend/net/build.h"
#include "gpu/vulkan/backend/net/conv_m8.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/net/lower_detail.h"
#include "gpu/vulkan/backend/tune/autotune.h"
#include "kirari_vk_backend_spirv.h"
#include "lower/graph.h"
#include "lower/import.h"
#include "lower/passes.h"
#include "lower/shape.h"
#include "net_rig.h"
#include "spirv_shared.h"
#include "test_models.h"

using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;
using kirari::RefusalCode;
using kirari::lower::test::attr_float;
using kirari::lower::test::attr_ints;
using kirari::lower::test::ModelBuilder;

namespace {

constexpr std::string_view kM8 = "coopmat_m8";

kirari::lower::Graph build(const ModelBuilder& model) {
  kirari::lower::Graph graph = require_value(kirari::lower::load_onnx(model.bytes()));
  require_ok(kirari::lower::infer_shapes(graph));
  (void)require_value(kirari::lower::optimize(graph));
  return graph;
}

// 3x3 Conv + Relu → 3x3 Conv + residual → 1x1 Conv + Sigmoid → LeakyRelu, in float16 (net_conv_test.cpp): the
// second and third Convs read Nhwc16.
ModelBuilder chain_model(std::int64_t cin, std::int64_t mid) {
  ModelBuilder m;
  m.input("x", {1, cin, 13, 17}, kirari::lower::onnx::kFloat16);
  add_weight(m, "w1", {mid, cin, 3, 3}, true, 21);
  add_weight(m, "b1", {mid}, true, 22);
  add_weight(m, "w2", {mid, mid, 3, 3}, true, 23, 0.1F);
  add_weight(m, "b2", {mid}, true, 24);
  add_weight(m, "w3", {8, mid, 1, 1}, true, 25);
  add_weight(m, "b3", {8}, true, 26);
  const auto same = attr_ints("pads", {1, 1, 1, 1});
  m.node("Conv", {"x", "w1", "b1"}, {"c1"}, {same}).node("Relu", {"c1"}, {"r1"});
  m.node("Conv", {"r1", "w2", "b2"}, {"c2"}, {same}).node("Add", {"c2", "r1"}, {"s2"});
  m.node("Conv", {"s2", "w3", "b3"}, {"c3"}).node("Sigmoid", {"c3"}, {"g3"});
  m.node("LeakyRelu", {"g3"}, {"y"}, {attr_float("alpha", 0.2F)}).output("y", kirari::lower::onnx::kFloat16);
  return m;
}

// An Intel Xe2 under ANV, without a GPU: 8 × 16 × 16 tiles, subgroups from 8 to 32 can be required.
vk::net::Target xe2_target() {
  return {.f16_storage = true,
          .f16_math = true,
          .matrix_m8 = true,
          .subgroup_size = 32,
          .subgroup_min = 8,
          .subgroup_max = 32,
          .max_shared_memory = 65536,
          .max_workgroup_invocations = 1024};
}

// The nth Conv node of the graph, starting from 1.
std::size_t nth_conv(const kirari::lower::Graph& graph, std::size_t nth) {
  for (std::size_t k = 0, seen = 0; k < graph.nodes.size(); ++k) {
    if (graph.nodes[k].op == kirari::lower::OpKind::Conv && ++seen == nth) return k;
  }
  FAIL("pas de Conv numéro " << nth);
  return 0;
}

bool is_m8(const vk::net::KernelChoice& c) {
  return c.variant == kM8;
}

std::vector<vk::net::KernelChoice> options_of(const kirari::lower::Graph& graph, std::size_t node,
                                              const vk::net::Target& target) {
  return require_value(vk::net::candidates(graph, node, target));
}

const vk::net::Dispatch& dispatch_of(const vk::net::Program& program, std::size_t node) {
  const auto d =
      std::ranges::find(program.dispatches, static_cast<std::uint32_t>(node), &vk::net::Dispatch::node);
  REQUIRE(d != program.dispatches.end());
  return *d;
}

// The dispatch of the second Conv of chain_model(16, 16) lowered with option: kernel, subgroups of 16,
// constants 29 to 39, grid, and shared memory of the module evaluated with its constants, equal to the host's
// count and within the device.
void check_m8_dispatch(const vk::net::Dispatch& d, const vk::net::KernelChoice& option,
                       const vk::net::Target& target) {
  const std::uint32_t tm = option.tuning[0];
  const std::uint32_t subgroups = option.tuning[1];
  const std::uint32_t shared_b = option.tuning.size() == 3 ? option.tuning[2] : 0;
  INFO("tm " << tm << ", sous-groupes " << subgroups << ", B partagée " << shared_b);
  CHECK(d.shader == "net_conv_coopmat_m8_f16");
  CHECK(d.subgroup == 16U);
  REQUIRE(d.constants.size() == 40U);
  // 29 RESIDUAL (the fused Add), 30 TM, 31 WG, 32 SGS, 33 KC (16 input channels), 34 and 35 DepthToSpace
  // (none), 36 SHARED_B, 37 DIRECT_EPI, 38 HALO, 39 NTG.
  const std::vector<std::uint32_t> tail(d.constants.begin() + 29, d.constants.end());
  CHECK(tail == std::vector<std::uint32_t>{1, tm, subgroups * 16, 16, 16, 0, 0, shared_b, 0, 0, 0});
  const std::uint32_t block = subgroups * tm * 8;
  CHECK(d.groups == std::array<std::uint32_t, 3>{(13U * 17U + block - 1) / block, 1, 1});
  const std::span<const std::uint32_t> words = vk::net::spirv::words(vk::net::detail::kMatrixM8Shader);
  REQUIRE_FALSE(words.empty());
  const std::uint64_t declared = spirv_shared_bytes(words, spec_constants(d.constants)).value_or(0);
  CHECK(declared == vk::net::detail::matrix_m8_shared_bytes(subgroups, tm, 16, shared_b == 1 ? 16 : 0));
  CHECK(declared > 0U);
  CHECK(declared <= target.max_shared_memory);
}

// Host's count against module, B shared or not: the _m8 variant in subgroups of 16, the coopmat variant in
// subgroups of 32. SpecId: 13 COUT, 30 TM, 31 WG, 32 SGS, 33 KC, 36 SHARED_B.
void check_matrix_shared(std::uint32_t subgroups, std::uint32_t tm, std::uint32_t kc, std::uint32_t tiles) {
  const std::span<const std::uint32_t> m8 = vk::net::spirv::words(vk::net::detail::kMatrixM8Shader);
  const std::span<const std::uint32_t> wide = vk::net::spirv::words("net_conv_coopmat_f16");
  REQUIRE_FALSE(m8.empty());
  REQUIRE_FALSE(wide.empty());
  for (const std::uint32_t shared_b : {0U, 1U}) {
    INFO(subgroups << " sous-groupes, tm " << tm << ", kc " << kc << ", " << tiles << " tuiles, B "
                   << shared_b);
    const std::uint32_t np = shared_b == 1 ? tiles * 16 : 0;
    std::map<std::uint32_t, std::uint32_t> c{{13, tiles * 16}, {30, tm}, {31, subgroups * 16},
                                             {32, 16},         {33, kc}, {36, shared_b}};
    CHECK(spirv_shared_bytes(m8, c).value_or(0) ==
          vk::net::detail::matrix_m8_shared_bytes(subgroups, tm, kc, np));
    c[31] = subgroups * 32;
    c[32] = 32;
    CHECK(spirv_shared_bytes(wide, c).value_or(0) ==
          vk::net::detail::matrix_shared_bytes(subgroups, tm, kc, np));
  }
}

// Halo tiles of a 3 × 3 Conv of the coopmat variant, B never shared (SpecId 10: CIN, 64 channels in several
// packs, hence two windows; 16 and 17: KH, KW; 20 and 21: DH, DW; 38: HALO).
void check_halo_shared(std::uint32_t subgroups, std::uint32_t tm) {
  const std::span<const std::uint32_t> wide = vk::net::spirv::words("net_conv_coopmat_f16");
  REQUIRE_FALSE(wide.empty());
  for (const std::uint32_t kc : {16U, 32U}) {
    INFO(subgroups << " sous-groupes, tm " << tm << ", kc " << kc);
    const std::uint32_t hpix = vk::net::detail::matrix_halo_pixels(subgroups * tm, 3, 3, 1, 1);
    const std::map<std::uint32_t, std::uint32_t> c{{10, 64}, {13, 48}, {16, 3},  {17, 3},
                                                   {20, 1},  {21, 1},  {30, tm}, {31, subgroups * 32},
                                                   {32, 32}, {33, kc}, {38, 1}};
    CHECK(spirv_shared_bytes(wide, c).value_or(0) ==
          vk::net::detail::matrix_halo_shared_bytes(subgroups, kc, hpix));
  }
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

}  // namespace

// Mesa's lists (src/intel/dev/intel_device_info.c): Xe2 in 8 × 16 × 16, DG2 (Arc A) in 8 × 8 × 16.
TEST_CASE("Profil : tuiles 8 × 16 × 16 lues dans les propriétés du pilote", "[vk_backend][conv][m8]") {
  constexpr auto kF16 = VK_COMPONENT_TYPE_FLOAT16_KHR;
  constexpr auto kF32 = VK_COMPONENT_TYPE_FLOAT32_KHR;
  constexpr auto kS8 = VK_COMPONENT_TYPE_SINT8_KHR;
  constexpr auto kS32 = VK_COMPONENT_TYPE_SINT32_KHR;
  const std::vector xe2{tile(8, 16, 16, kF16, kF16), tile(8, 16, 16, kF16, kF32), tile(8, 16, 32, kS8, kS32)};
  const vk::MatrixTiles x = vk::matrix_tiles(xe2);
  CHECK(x.m8_f32_sums);
  CHECK_FALSE(x.f32_sums);
  CHECK_FALSE(x.f16_sums);
  CHECK_FALSE(x.s8);
  CHECK(x.shapes.find("8×16×16 f16→f32") != std::string::npos);
  const std::vector dg2{tile(8, 8, 16, kF16, kF32), tile(8, 8, 32, kS8, kS32)};
  const vk::MatrixTiles a = vk::matrix_tiles(dg2);
  CHECK_FALSE(a.m8_f32_sums);  // N = 8: no kernel tiles it
  CHECK_FALSE(a.f32_sums);
  CHECK(a.shapes == "8×8×16 f16→f32, 8×8×32 s8→s32");
  // A workgroup tile, or one with float16 sums only, does not count.
  CHECK_FALSE(vk::matrix_tiles(std::vector{tile(8, 16, 16, kF16, kF32, VK_SCOPE_WORKGROUP_KHR)}).m8_f32_sums);
  CHECK_FALSE(vk::matrix_tiles(std::vector{tile(8, 16, 16, kF16, kF16)}).m8_f32_sums);
  // A device in 16 × 16 × 16 (RDNA 3): nothing of the _m8 variant.
  const std::vector rdna3{tile(16, 16, 16, kF16, kF32), tile(16, 16, 16, kF16, kF16),
                          tile(16, 16, 16, kS8, kS32)};
  const vk::MatrixTiles r = vk::matrix_tiles(rdna3);
  CHECK(r.f32_sums);
  CHECK(r.f16_sums);
  CHECK(r.s8);
  CHECK_FALSE(r.m8_f32_sums);
}

TEST_CASE("Réseau : variante coopmat_m8 jamais proposée sans ses tuiles ni des sous-groupes de 16",
          "[vk_backend][conv][m8]") {
  const kirari::lower::Graph graph = build(chain_model(16, 16));
  vk::net::Target target = xe2_target();
  const std::size_t conv = nth_conv(graph, 2);
  REQUIRE(std::ranges::any_of(options_of(graph, conv, target), is_m8));
  target.subgroup_min = 16;  // Xe2: SIMD16 at least
  CHECK(std::ranges::any_of(options_of(graph, conv, target), is_m8));
  const auto none = [&](const vk::net::Target& t) {
    for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
      INFO("nœud " << k);
      CHECK_FALSE(std::ranges::any_of(options_of(graph, k, t), is_m8));
    }
  };
  vk::net::Target t = xe2_target();
  t.matrix_m8 = false;
  none(t);
  t.matrix_units = true;  // a card in 16 × 16 × 16 (AMD, NVIDIA)
  t.matrix_first = true;
  none(t);
  t = xe2_target();
  t.subgroup_min = 0;  // no size that can be required
  t.subgroup_max = 0;
  none(t);
  t.subgroup_min = 32;
  t.subgroup_max = 32;
  none(t);
  t.subgroup_min = 8;
  t.subgroup_max = 8;
  none(t);
  // The first Conv reads the graph's input, outside Nhwc16: no cooperative matrices.
  CHECK_FALSE(std::ranges::any_of(options_of(graph, nth_conv(graph, 1), xe2_target()), is_m8));
}

TEST_CASE("Réseau : variante coopmat_m8 derrière le noyau direct, abaissée en sous-groupes de 16",
          "[vk_backend][conv][m8]") {
  const kirari::lower::Graph graph = build(chain_model(16, 16));
  vk::net::Target target = xe2_target();
  const std::size_t conv = nth_conv(graph, 2);
  for (const bool first : {false, true}) {
    target.matrix_first = first;  // no effect on _m8: never first
    const auto options = options_of(graph, conv, target);
    CHECK(options.front().variant == "direct");
    CHECK(std::ranges::is_partitioned(options, [](const vk::net::KernelChoice& c) { return !is_m8(c); }));
    CHECK(std::ranges::count_if(options, is_m8) >= 9);
  }
  target.matrix_first = false;
  const std::vector<vk::net::KernelChoice> defaults = require_value(vk::net::default_choices(graph, target));
  for (const vk::net::KernelChoice& option : options_of(graph, conv, target)) {
    if (!is_m8(option)) continue;
    std::vector<vk::net::KernelChoice> choices = defaults;
    choices[conv] = option;
    check_m8_dispatch(dispatch_of(require_value(vk::net::lower(graph, choices, target)), conv), option,
                      target);
  }
  // The subgroup is required even when it equals the driver's: otherwise an Intel picks its SIMD width.
  target.subgroup_size = 16;
  std::vector<vk::net::KernelChoice> choices = defaults;
  choices[conv] = {.variant = std::string(kM8), .tuning = {2, 4}};
  CHECK(dispatch_of(require_value(vk::net::lower(graph, choices, target)), conv).subgroup == 16U);
}

TEST_CASE("Réseau : coopmat_m8 range ses poids comme coopmat et refuse ce que son noyau n'a pas",
          "[vk_backend][conv][m8]") {
  const kirari::lower::Graph graph = build(chain_model(16, 32));
  const vk::net::Target target = xe2_target();
  const std::size_t conv = nth_conv(graph, 2);
  std::vector<vk::net::KernelChoice> choices = require_value(vk::net::default_choices(graph, target));
  choices[conv] = {.variant = std::string(kM8), .tuning = {2, 4, 1}};
  const vk::net::Program m8 = require_value(vk::net::lower(graph, choices, target));
  // The same Conv in 16 × 16 × 16 tiles, on a card that has them: same weights, same bias.
  vk::net::Target wide = target;
  wide.matrix_units = true;
  wide.matrix_m8 = false;
  std::vector<vk::net::KernelChoice> wide_choices = require_value(vk::net::default_choices(graph, wide));
  wide_choices[conv] = {.variant = "coopmat", .tuning = {2, 4, 1}};
  const vk::net::Program full = require_value(vk::net::lower(graph, wide_choices, wide));
  const vk::net::Dispatch& a = dispatch_of(m8, conv);
  const vk::net::Dispatch& b = dispatch_of(full, conv);
  REQUIRE(a.bindings[1].kind == vk::net::BindingKind::Blob);
  REQUIRE(b.bindings[1].kind == vk::net::BindingKind::Blob);
  CHECK(m8.blobs[a.bindings[1].index] == full.blobs[b.bindings[1].index]);
  CHECK(m8.blobs[a.bindings[2].index] == full.blobs[b.bindings[2].index]);
  CHECK(m8.blobs[a.bindings[1].index].size() == std::size_t{9} * 32 * 32 * 2);
  // Constants 0 to 29 (shapes, epilogue) are those of the coopmat variant.
  CHECK(std::equal(a.constants.begin(), a.constants.begin() + 30, b.constants.begin()));

  const auto refused = [&](const vk::net::KernelChoice& choice, const vk::net::Target& t, RefusalCode code) {
    std::vector<vk::net::KernelChoice> c = require_value(vk::net::default_choices(graph, t));
    c[conv] = choice;
    require_refusal(vk::net::lower(graph, c, t), code);
  };
  refused({.variant = std::string(kM8), .tuning = {2, 4, 0, 1}}, target,
          RefusalCode::InputMismatch);  // DIRECT_EPI
  refused({.variant = std::string(kM8), .tuning = {2, 4, 2}}, target, RefusalCode::InputMismatch);
  refused({.variant = std::string(kM8), .tuning = {9, 4}}, target, RefusalCode::InputMismatch);  // 9 × 2 > 16
  refused({.variant = std::string(kM8), .tuning = {0, 4}}, target, RefusalCode::InputMismatch);
  refused({.variant = std::string(kM8), .tuning = {2}}, target, RefusalCode::InputMismatch);
  vk::net::Target small = target;
  small.max_shared_memory = 4096;
  refused({.variant = std::string(kM8), .tuning = {4, 8}}, small, RefusalCode::InputMismatch);
  vk::net::Target without = target;
  without.matrix_m8 = false;
  refused({.variant = std::string(kM8), .tuning = {2, 4}}, without, RefusalCode::FeatureUnavailable);
  vk::net::Target simd8 = target;
  simd8.subgroup_max = 8;
  refused({.variant = std::string(kM8), .tuning = {2, 4}}, simd8, RefusalCode::FeatureUnavailable);
}

// SPAN in small, in float16: fused PRelu (per-channel slope) and DepthToSpace go through the epilogue of the
// _m8 kernel.
TEST_CASE("Réseau : coopmat_m8 sur un SPAN en petit, PRelu et DepthToSpace fondus",
          "[vk_backend][conv][m8]") {
  const kirari::lower::Graph graph = build(span_like(true));
  const vk::net::Target target = xe2_target();
  std::vector<vk::net::KernelChoice> choices = require_value(vk::net::default_choices(graph, target));
  std::vector<std::size_t> chosen;
  for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
    const auto options = options_of(graph, k, target);
    const auto m8 = std::ranges::find_if(options, is_m8);
    if (m8 == options.end()) continue;
    choices[k] = *m8;
    chosen.push_back(k);
  }
  REQUIRE(chosen.size() >= 2);
  const vk::net::Program program = require_value(vk::net::lower(graph, choices, target));
  bool prelu = false;
  bool space = false;
  for (const std::size_t k : chosen) {
    const vk::net::Dispatch& d = dispatch_of(program, k);
    CHECK(d.shader == "net_conv_coopmat_m8_f16");
    CHECK(d.subgroup == 16U);
    prelu = prelu || d.bindings[3].kind == vk::net::BindingKind::Blob;  // pente PRelu
    space = space || d.constants[34] == 2U;                             // DepthToSpace 2 × 2
  }
  CHECK(prelu);
  CHECK(space);
}

// The host's count against the module's declaration, evaluated as the driver does: coopmat_m8, and also the
// coopmat variant in 16 × 16 × 16 (B shared or not, halo tiles), of which a 32-byte difference has already
// lost the device.
TEST_CASE("Réseau : mémoire partagée des variantes coopmat égale à celle de leur module SPIR-V",
          "[vk_backend][conv][m8]") {
  for (const std::uint32_t subgroups : {1U, 2U, 4U, 8U}) {
    for (const std::uint32_t tm : {1U, 2U, 4U}) {
      for (const std::uint32_t kc : {16U, 32U, 64U}) {
        for (const std::uint32_t tiles : {1U, 3U, 16U}) check_matrix_shared(subgroups, tm, kc, tiles);
      }
      check_halo_shared(subgroups, tm);
    }
  }
  // In tiles of 8 pixels, A and the epilogue take half as much space.
  CHECK(vk::net::detail::matrix_m8_shared_bytes(4, 2, 32, 0) <
        vk::net::detail::matrix_shared_bytes(4, 2, 32, 0));
}

TEST_CASE("Autotuner et artefacts : un appareil à tuiles 8 × 16 × 16 remesure, les autres non",
          "[vk_backend][conv][m8]") {
  vk::net::Target plain;
  plain.matrix_units = true;
  vk::net::Target m8 = plain;
  m8.matrix_units = false;
  m8.matrix_m8 = true;
  CHECK(vk::net::candidate_set(m8) == vk::net::candidate_set(plain) + "m8");
  // Without matrices of any kind, "q12": the tiles of 12 quads (add_tiled_candidates).
  CHECK(vk::net::candidate_set(vk::net::Target{}) == vk::net::candidate_set(plain) + "q12");
  vk::DeviceProfile profile;
  profile.key = "8086:e20b:Intel open-source Mesa driver:Mesa 25.2:0";
  const vk::net::BuildRequest request{
      .model_id = "span", .model_sha256 = "00", .input_shape = {1, 3, 64, 64}};
  const std::uint64_t before = vk::net::artifact_key(request, profile);
  profile.target.matrix_m8 = true;
  CHECK(vk::net::artifact_key(request, profile) != before);
}

// On a device that advertises 8 × 16 × 16 tiles (Intel Xe2): each setting of the variant against the
// interpreter. Elsewhere, nothing runs: the kernel has never run under lavapipe, which has no cooperative
// matrices.
TEST_CASE("Réseau : coopmat_m8 contre l'interpréteur sur l'appareil", "[vk_backend][net][conv][m8]") {
  NetRig rig = make_net_rig();
  if (!rig.target.matrix_m8) {
    SKIP("pas de tuiles 8 × 16 × 16 sur " << rig.context->caps().device_name
                                          << " : la variante coopmat_m8 n'est pas exécutée ici");
  }
  for (const auto& [cin, mid] : {std::pair<std::int64_t, std::int64_t>{16, 16}, {12, 48}, {16, 20}}) {
    INFO("cin " << cin << ", mid " << mid);
    const kirari::lower::Graph graph = build(chain_model(cin, mid));
    const std::vector<kirari::lower::NamedValue> inputs{
        {"x", test_values(kirari::lower::DataType::F16, {1, cin, 13, 17}, 32)}};
    const std::vector<vk::net::KernelChoice> defaults =
        require_value(vk::net::default_choices(graph, rig.target));
    for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
      for (const vk::net::KernelChoice& option : options_of(graph, k, rig.target)) {
        if (!is_m8(option)) continue;
        std::vector<vk::net::KernelChoice> choices = defaults;
        choices[k] = option;
        INFO("nœud " << k << " : tm " << option.tuning[0] << ", sous-groupes " << option.tuning[1]);
        check_graph(rig, graph, inputs, kFp16, choices);
      }
    }
  }
}
