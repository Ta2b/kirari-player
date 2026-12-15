// Abaissement des convolutions et choix des candidats de chaque nœud : Conv directe (float ou
// fp16 empaqueté), Conv 3 × 3 par Winograd, Conv par matrices coopératives, ConvTranspose directe.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <format>
#include <initializer_list>
#include <optional>
#include <variant>

#include "gpu/vulkan/backend/net/conv_cn_wino.h"
#include "gpu/vulkan/backend/net/conv_dot4.h"
#include "gpu/vulkan/backend/net/conv_float_twins.h"
#include "gpu/vulkan/backend/net/conv_int8.h"
#include "gpu/vulkan/backend/net/conv_m8.h"
#include "gpu/vulkan/backend/net/conv_matrix.h"
#include "gpu/vulkan/backend/net/conv_wino_tiles.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/net/lower_detail.h"
#include "gpu/vulkan/backend/net/params.h"
#include "gpu/vulkan/backend/net/weights.h"
#include "lower/graph.h"
#include "lower/ops.h"

namespace kirari::gpu::vk::net {

// --- Tailles et constantes partagées des noyaux ---

std::uint32_t detail::matrix_shared_bytes(std::uint32_t subgroups, std::uint32_t tm, std::uint32_t kc,
                                          std::uint32_t np) {
  const std::uint32_t row = (kc / 8) + ((kc / 32) + 1) / 2;
  const std::uint32_t b_quads = np == 0 ? 1 : kc * np / 8;  // BBUF : un uvec4 sans B partagé
  return (2 * subgroups * tm * 16 * row * 16) + (subgroups * 256 * 4) + (2 * b_quads * 16);
}

std::uint32_t detail::matrix_halo_shared_bytes(std::uint32_t subgroups, std::uint32_t kc, std::uint32_t hpix,
                                               std::uint32_t windows) {
  const std::uint32_t row = (kc / 8) + ((kc / 32) + 1) / 2;
  return (windows * hpix * row * 16) + (subgroups * 256 * 4) + (2 * 16);
}

std::uint32_t detail::matrix_halo_pixels(std::uint32_t rows, std::uint32_t kh, std::uint32_t kw,
                                         std::uint32_t dh, std::uint32_t dw, std::uint32_t sh,
                                         std::uint32_t sw) {
  return (((rows - 1) * sh) + ((kh - 1) * dh) + 1) * ((15 * sw) + ((kw - 1) * dw) + 1);
}

Desc4 detail::result_desc(const Desc4& y, const lower::Epilogue& e) {
  if (e.space < 2) return y;
  const auto b = static_cast<std::uint32_t>(e.space);
  Desc4 r = y;
  r.c = y.c * b * b;
  r.h = y.h / b;
  r.w = y.w / b;
  return r;
}

std::array<std::uint32_t, 2> detail::space_constants(const lower::Epilogue& e) {
  return {static_cast<std::uint32_t>(e.space), e.space_mode == lower::BlockMode::Crd ? 1U : 0U};
}

std::vector<std::uint32_t> detail::conv_constants(const Desc4& x, std::uint32_t tx, const Desc4& y,
                                                  std::uint32_t ty, const Window& w, std::uint32_t groups,
                                                  const ConvConstants& e) {
  return {tx,
          ty,
          e.tr,
          x.order,
          y.order,
          e.lr,
          x.cp,
          y.cp,
          e.crp,
          x.n,
          x.c,
          x.h,
          x.w,
          y.c,
          y.h,
          y.w,
          w.kh,
          w.kw,
          w.sh,
          w.sw,
          w.dh,
          w.dw,
          w.pt,
          w.pl,
          groups,
          e.act,
          std::bit_cast<std::uint32_t>(e.alpha),
          std::bit_cast<std::uint32_t>(e.lo),
          std::bit_cast<std::uint32_t>(e.hi),
          e.residual};
}

// --- Éligibilité des formes ---

namespace {

using detail::conv_constants;
using detail::ConvConstants;
using detail::int8_matrix_eligible;
using detail::kMatrix;
using detail::kMatrixAcc16;
using detail::kMatrixInt8;
using detail::matrix_b_blob;
using detail::matrix_halo_step_channels;
using detail::matrix_step_channels;
using detail::matrix_subgroup;
using detail::matrix_tiles;
using detail::MatrixTuning;
using detail::result_desc;
using detail::space_constants;

constexpr std::string_view kDirect = "direct";
constexpr std::string_view kPacked = "direct_f16p";
constexpr std::string_view kWinograd = "winograd";             // F(2×2, 3×3)
constexpr std::uint32_t kMaxSplit = 8;                         // tranches de K au plus (V1)
constexpr std::uint64_t kSplitMaxPixels = 256ULL * 256ULL;     // découpe de K proposée jusque-là
constexpr std::string_view kWinogradPacked = "winograd_f16p";  // F(2×2, 3×3) en fp16 empaqueté
constexpr std::string_view kTiled = "tiled";  // tuiles en mémoire partagée (net_conv.glsl, KIRARI_CONV_TILED)
constexpr std::string_view kDepthwise = "depthwise";  // un quad de canaux par invocation (KIRARI_CONV_DW)
constexpr std::uint32_t kMaxGroups = 65535;

std::unexpected<Refusal> refuse_node(RefusalCode code, const lower::Node& node, std::string_view detail) {
  return std::unexpected(
      Refusal{.code = code, .detail = std::format("{} {} : {}", lower::name(node.op), node.name, detail)});
}

std::uint32_t div_up(std::uint32_t a, std::uint32_t b) {
  return (a + b - 1) / b;
}

// Quads par défaut : 16 canaux de sortie par invocation quand il y en a assez.
std::uint32_t default_quads(std::uint32_t cout_g) {
  return cout_g >= 16 ? 4 : (cout_g >= 8 ? 2 : 1);
}

const lower::Tensor* constant_input(const lower::Graph& graph, const lower::Node& node, std::size_t k) {
  if (!has_input(node, k)) return nullptr;
  const lower::Tensor& t = graph.tensors[node.inputs[k]];
  return t.kind == lower::TensorKind::Constant ? &t : nullptr;
}

std::uint32_t groups_of(const lower::Node& node) {
  if (const auto* a = std::get_if<lower::ConvAttrs>(&node.attrs)) return static_cast<std::uint32_t>(a->group);
  if (const auto* a = std::get_if<lower::ConvTransposeAttrs>(&node.attrs))
    return static_cast<std::uint32_t>(a->group);
  return 1;
}

// Forme calculée par une Conv avant son DepthToSpace fondu (dims sinon).
lower::Dims result_dims(const lower::Node& node, const lower::Dims& dims) {
  const auto* attrs = std::get_if<lower::ConvAttrs>(&node.attrs);
  return attrs != nullptr ? lower::conv_result_dims(dims, attrs->epilogue) : dims;
}

// Une Conv qui arrondit son entrée ou sa sortie à la grille INT8 (ConvAttrs::in_quant et out_quant) : seuls
// le noyau direct en float et les variantes INT8 savent le faire.
bool quantized(const lower::Node& node) {
  const auto* attrs = std::get_if<lower::ConvAttrs>(&node.attrs);
  return attrs != nullptr && (attrs->in_quant > 0.0F || attrs->out_quant > 0.0F);
}

// La variante coopmat convient-elle à ce nœud ? Entrée float16 en Nhwc16, groupe unique.
constexpr std::uint32_t kMatrixFirstMinChannels = 4;

bool matrix_eligible(const lower::Graph& graph, const lower::Node& node, const Target& target) {
  if (!target.matrix_units || target.subgroup_size == 0 || groups_of(node) != 1 || quantized(node))
    return false;
  const lower::Tensor& x = graph.tensors[node.inputs[lower::kConvX]];
  const lower::Tensor& y = graph.tensors[node.outputs[0]];
  if (!x.known || !y.known || y.dims.size() != 4) return false;
  const lower::Dims result = result_dims(node, y.dims);
  return x.type == lower::DataType::F16 && x.layout == lower::Layout::Nhwc16 &&
         matrix_tiles(static_cast<std::uint32_t>(result[1])) <= 16 &&
         constant_input(graph, node, lower::kConvW) != nullptr;
}

// L'épilogue en registres de la variante coopmat (DIRECT_EPI) convient-il ? Sortie float16 en
// Nhwc16 sans DepthToSpace fondu ni porte, résiduel float16 en Nhwc16, pas de PRelu (pente par
// canal), canaux de sortie multiples de 16 (pas de bourrage écrit).
bool direct_epilogue_eligible(const lower::Graph& graph, const lower::Node& node) {
  const auto* attrs = std::get_if<lower::ConvAttrs>(&node.attrs);
  if (attrs == nullptr || attrs->epilogue.gate || attrs->epilogue.space > 1 ||
      attrs->epilogue.act == lower::Activation::PRelu) {
    return false;
  }
  const lower::Tensor& y = graph.tensors[node.outputs[0]];
  if (y.type != lower::DataType::F16 || y.layout != lower::Layout::Nhwc16 || y.dims.size() != 4 ||
      y.dims[1] % 16 != 0)
    return false;
  if (attrs->epilogue.residual) {
    const lower::Tensor& r = graph.tensors[node.inputs[lower::kConvResidual]];
    if (r.type != lower::DataType::F16 || r.layout != lower::Layout::Nhwc16) return false;
  }
  return true;
}

// Biais de l'épilogue en registres : 16 lignes identiques de np floats (chargées en tuile), puis
// l'identité 16 × 16 en float16, qui ajoute le résiduel par un produit.
std::vector<std::byte> replicated_bias(const std::vector<std::byte>& row, std::uint32_t np) {
  const std::size_t line = static_cast<std::size_t>(np) * sizeof(float);
  std::vector<std::byte> out((16 * line) + (256 * sizeof(std::uint16_t)));
  for (std::size_t r = 0; r < 16; ++r)
    std::memcpy(out.data() + (r * line), row.data(), std::min(row.size(), line));
  constexpr std::uint16_t kOne = 0x3C00;  // 1.0 en float16
  for (std::size_t i = 0; i < 16; ++i) std::memcpy(out.data() + (16 * line) + ((i * 17) * 2), &kOne, 2);
  return out;
}

// Les constantes de net_conv_reduce (celles de la Conv directe jusqu'à SPLIT), rendues ; puis FLUSH, la
// constante 38 du direct en fp16 empaqueté, ajoutée à celles de la Conv seule et seulement sur essai
// (Target::f16p_flush) : sans lui, le programme d'avant reste le même.
std::vector<std::uint32_t> reduce_then_flush(std::vector<std::uint32_t>& constants, const Target& target,
                                             bool packed) {
  std::vector<std::uint32_t> reduce = constants;
  if (packed && target.f16p_flush != 0) constants.push_back(target.f16p_flush);
  return reduce;
}

// Les constantes 37 à 40 de coopmat (DIRECT_EPI, HALO, NTG, SPLIT), puis B_COLS sur essai ; puis STORE16 (42)
// sous Target::store16, B_COLS posée à 0 devant lui sans poids en colonnes. Sans elle, le programme
// d'avant.
void add_matrix_tail(std::vector<std::uint32_t>& constants, std::initializer_list<std::uint32_t> tail,
                     const Target& target) {
  constants.insert(constants.end(), tail);
  detail::add_b_columns(constants, target);
  if (!target.store16) return;
  if (!target.weights_columns) constants.push_back(0);
  constants.push_back(1);
}

// Ce qu'un réglage coopmat a d'impossible en lui-même, vide s'il tient : bornes de tm et des sous-groupes,
// drapeaux à 0 ou 1, épilogue en registres là où il convient (no_direct : sommes float16 ou nœud qui ne le
// permet pas), halo sans B partagée, poids par tuiles en sommes float16 ou float seulement.
std::string_view matrix_tuning_problem(const MatrixTuning& t, bool no_direct) {
  if (t.tm < 1 || t.subgroups < 1 || t.shared_b > 1 || t.tiled_b > 1)
    return "réglage coopmat hors de ses bornes";
  if (t.direct > 1 || (t.direct == 1 && no_direct)) return "épilogue en registres impossible pour ce nœud";
  if (t.halo > 1 || (t.halo == 1 && t.shared_b != 0)) return "tuiles à halo hors de leurs bornes";
  return {};
}

// Winograd F(2×2, 3×3) (net_conv_wino.glsl) : Conv 3 × 3 de pas 1 sans dilatation ni groupes,
// entrée float16 en Nhwc16 (lue deux canaux par uint), poids constants.
bool winograd_eligible(const lower::Graph& graph, const lower::Node& node, const Target& target) {
  if (node.op != lower::OpKind::Conv || !target.f16_storage || groups_of(node) != 1 || quantized(node) ||
      constant_input(graph, node, lower::kConvW) == nullptr) {
    return false;
  }
  const lower::Tensor& x = graph.tensors[node.inputs[lower::kConvX]];
  if (!x.known || x.type != lower::DataType::F16 || x.layout != lower::Layout::Nhwc16) return false;
  const auto win = conv_window(graph, node);
  if (!win || win->kh != 3 || win->kw != 3 || win->sh != 1 || win->sw != 1 || win->dh != 1 || win->dw != 1)
    return false;
  // Toutes les tuiles 2 × 2 à la suite sur x : au plus 65535 groupes de 64, la limite garantie par Vulkan.
  const lower::Dims& y = graph.tensors[node.outputs[0]].dims;
  return y.size() == 4 && ((y[2] + 1) / 2) * ((y[3] + 1) / 2) <= std::int64_t{65535} * 64;
}

// Conv par tuiles en mémoire partagée (sans groupes, entrée float16 en Nhwc16, sommes en float) : {quads,
// invocations, quads par invocation, 0, tranches de K}, puis les paquets de 4 pixels par invocation quand il
// y en a deux.
bool tiled_eligible(const lower::Graph& graph, const lower::Node& node, const Target& target) {
  if (node.op != lower::OpKind::Conv || !target.f16_storage || groups_of(node) != 1 || quantized(node) ||
      constant_input(graph, node, lower::kConvW) == nullptr)
    return false;
  const lower::Tensor& x = graph.tensors[node.inputs[lower::kConvX]];
  return x.known && x.type == lower::DataType::F16 && x.layout == lower::Layout::Nhwc16;
}

// Conv en profondeur (un canal d'entrée par canal de sortie, entrée float16 en Nhwc16, sommes en float) :
// {1, invocations}.
bool depthwise_eligible(const lower::Graph& graph, const lower::Node& node, const Target& target) {
  if (node.op != lower::OpKind::Conv || !target.f16_storage || quantized(node) ||
      constant_input(graph, node, lower::kConvW) == nullptr)
    return false;
  const lower::Tensor& x = graph.tensors[node.inputs[lower::kConvX]];
  const lower::Tensor& y = graph.tensors[node.outputs[0]];
  if (!x.known || !y.known || x.dims.size() != 4 || y.dims.size() != 4) return false;
  const lower::Dims result = result_dims(node, y.dims);
  const std::int64_t groups = groups_of(node);
  return groups > 1 && x.dims[1] == groups && result[1] == groups && x.type == lower::DataType::F16 &&
         x.layout == lower::Layout::Nhwc16;
}

void add_depthwise_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                              std::vector<KernelChoice>& out) {
  if (!depthwise_eligible(graph, node, target)) return;
  for (const std::uint32_t wg : {64U, 128U, 256U})
    if (wg <= target.max_workgroup_invocations)
      out.push_back({.variant = std::string(kDepthwise), .tuning = {1, wg}});
}

void add_tiled_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                          std::vector<KernelChoice>& out) {
  if (!tiled_eligible(graph, node, target)) return;
  const lower::Dims& y = graph.tensors[node.outputs[0]].dims;
  const std::uint64_t pixels = y.size() == 4 ? static_cast<std::uint64_t>(y[2] * y[3]) : 0;
  // {quads, invocations, quads par invocation} : TM = 4 × invocations × (quads par invocation) / quads.
  for (const auto& [quads, wg, per] :
       {std::array{4U, 64U, 1U}, std::array{8U, 64U, 1U}, std::array{8U, 64U, 2U}, std::array{8U, 128U, 1U},
        std::array{8U, 128U, 2U}, std::array{16U, 128U, 2U}, std::array{16U, 256U, 1U},
        std::array{16U, 64U, 4U}, std::array{16U, 128U, 4U}, std::array{8U, 32U, 2U}}) {
    if (wg > target.max_workgroup_invocations) continue;
    for (const std::uint32_t split : {1U, 2U, 4U, 8U}) {
      if (split > 1 && pixels > kSplitMaxPixels) break;
      out.push_back({.variant = std::string(kTiled), .tuning = {quads, wg, per, 0, split}});
    }
  }
  // Deux paquets de 4 pixels par invocation (net_conv.glsl, TPG), derrière les autres. Octets lus en mémoire
  // partagée par produit (x en float16, poids en float) : 1,5 à un paquet et un quad, 1,25 à un paquet et
  // deux quads, 1 à deux paquets et un quad (32 sommes aussi), 0,75 à deux et deux (64 sommes).
  for (const auto& [quads, wg, per] :
       {std::array{8U, 64U, 1U}, std::array{8U, 128U, 1U}, std::array{16U, 256U, 1U}, std::array{8U, 64U, 2U},
        std::array{8U, 128U, 2U}, std::array{16U, 128U, 2U}}) {
    if (wg > target.max_workgroup_invocations) continue;
    for (const std::uint32_t split : {1U, 2U, 4U, 8U}) {
      if (split > 1 && pixels > kSplitMaxPixels) break;
      out.push_back({.variant = std::string(kTiled), .tuning = {quads, wg, per, 0, split, 2}});
    }
  }
  // Sans matrices, des blocs de 12 quads (48 canaux) là où ils couvrent les canaux de sortie sans perte et où
  // ceux de 16 en perdraient : 96 canaux en deux blocs de 48 au lieu de 128 calculés (blocs 2 de DistilDRBA,
  // TemporalFix). Code machine navi21 (ACO, Mesa 26.3.1), produits par paires : 0,76 produit par instruction
  // vectorielle de la boucle à 12 quads, 72 VGPR et 14 vagues, contre 0,82, 96 et 10 à 16 quads. Avec
  // matrices, les tuiles coopératives prennent ces couches : la liste n'y change pas (candidate_set).
  const std::int64_t cout = y.size() == 4 ? result_dims(node, y)[1] : 0;
  if (target.matrix_units || target.matrix_m8 || cout % 48 != 0 || cout % 64 == 0) return;
  for (const auto& [quads, wg, per] : {std::array{12U, 64U, 3U}, std::array{12U, 96U, 4U}}) {
    if (wg > target.max_workgroup_invocations) continue;
    for (const std::uint32_t split : {1U, 2U, 4U, 8U}) {
      if (split > 1 && pixels > kSplitMaxPixels) break;
      out.push_back({.variant = std::string(kTiled), .tuning = {quads, wg, per, 0, split}});
    }
  }
}

// Les variantes que l'autotuner seul retient, derrière le noyau direct, qui reste le choix par défaut et sa
// référence : tuiles en mémoire partagée (KIRARI_CONV_TILED ; tune/deduced.cpp les prend sur les petites
// grilles), INT8 (Conv quantifiées, net/conv_int8.h), INT8 par produits dot4 (net/conv_dot4.h),
// tuiles 8 × 16 × 16 (les autres, net/conv_m8.h), Winograd des 3 × 3 de 16 à 64 canaux (net/conv_cn_wino.h),
// Winograd à plusieurs tuiles par invocation (net/conv_wino_tiles.h), jumeaux en sommes float
// (net/conv_float_twins.h).
void add_trailing_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                             std::vector<KernelChoice>& out) {
  add_tiled_candidates(graph, node, target, out);  // juste derrière le direct et Winograd
  detail::add_wino_tiles_candidates(out);  // juste derrière les winograd, avant toute variante à matrices
  detail::add_float_twins(target, out);    // derrière eux : les candidats d'avant gardent leur ordre
  detail::add_int8_matrix_candidates(graph, node, target, out);
  detail::add_dot4_candidates(graph, node, target, out);
  detail::add_matrix_m8_candidates(graph, node, target, out);
  detail::add_cn_wino_candidates(graph, node, target, out);
}

// Shape et Gather : des entiers calculés pendant l'exécution, sauf le Gather d'indices constants sur des
// flottants (net_strided.comp, net/lower_strided.cpp).
std::expected<std::vector<KernelChoice>, Refusal> index_candidates(const lower::Graph& graph,
                                                                   const lower::Node& node) {
  if (node.op == lower::OpKind::Gather && lower::constant_operand(graph, node, 1) != nullptr &&
      graph.tensors[node.inputs[0]].type != lower::DataType::I64)
    return std::vector<KernelChoice>{{.variant = "default"}};
  return refuse_node(RefusalCode::OperatorUnknown, node,
                     "aucun noyau Vulkan (entiers calculés pendant l'exécution)");
}

}  // namespace

// --- Candidats d'une couche ---

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
namespace {

// Conv : découpe de K (V1, cinquième réglage) pour les petites sorties à beaucoup de canaux d'entrée, où la
// grille ne remplit pas l'appareil : chaque tranche d'au moins 8 canaux dans son groupe de travail, puis
// une passe qui somme les tranches. En fin de liste : l'autotuner seul la retient.
void add_split_candidates(const lower::Graph& graph, const lower::Node& node, const lower::Dims& result,
                          std::uint32_t groups, std::uint32_t quads, bool packed,
                          std::vector<KernelChoice>& out) {
  const std::uint64_t out_pixels =
      static_cast<std::uint64_t>(result[2]) * static_cast<std::uint64_t>(result[3]);
  const auto cin_g = static_cast<std::uint32_t>(
      graph.tensors[node.inputs[0]].dims.size() == 4 ? graph.tensors[node.inputs[0]].dims[1] / groups : 0);
  if (out_pixels > kSplitMaxPixels) return;
  for (const std::uint32_t split : {2U, 4U, 8U}) {
    if (split > kMaxSplit || cin_g / split < 8) continue;
    out.push_back({.variant = std::string(packed ? kPacked : kDirect), .tuning = {quads, 64, 1, 0, split}});
  }
}

// Conv 3 × 3 : Winograd, 2,25 fois moins de produits, pour les GPU sans unités matricielles
// (Arc intégré, RDNA2, UHD) ; aux tailles de sous-groupe que l'appareil laisse choisir aussi
// (Intel : SIMD8, SIMD16 ou SIMD32). Là où la variante coopmat convient, elle l'emporte : pas
// de Winograd à mesurer.
void add_winograd_candidates(const Target& target, std::uint32_t cout_g, bool packed,
                             std::vector<KernelChoice>& out) {
  for (const std::uint32_t q : {1U, 2U}) {
    if (q == 2 && cout_g < 8) continue;
    for (const std::uint32_t wg : {64U, 128U}) {
      if (wg > target.max_workgroup_invocations) continue;
      out.push_back({.variant = std::string(kWinograd), .tuning = {q, wg}});
      if (packed) out.push_back({.variant = std::string(kWinogradPacked), .tuning = {q, wg}});
    }
  }
  for (std::uint32_t sg = target.subgroup_min; sg != 0 && sg <= target.subgroup_max; sg *= 2) {
    if (sg == target.subgroup_size || sg < 8) continue;
    for (const std::uint32_t wg : {64U, 128U}) {
      if (wg <= target.max_workgroup_invocations && wg % sg == 0)
        out.push_back(
            {.variant = std::string(packed ? kWinogradPacked : kWinograd), .tuning = {1, wg, 1, sg}});
    }
  }
}

// Conv : une autre taille de sous-groupe que celle du pilote, quand l'appareil laisse choisir
// (AMD RDNA : 32 ou 64 ; Intel : 8 à 32).
void add_subgroup_candidates(const Target& target, std::uint32_t width, std::uint32_t quads, bool packed,
                             std::vector<KernelChoice>& out) {
  for (std::uint32_t sg = target.subgroup_min; sg != 0 && sg <= target.subgroup_max; sg *= 2) {
    if (sg == target.subgroup_size || sg < 8) continue;
    for (const std::uint32_t pix : {1U, 2U}) {
      if (width < pix * 2) continue;
      for (const std::uint32_t wg : {64U, 128U}) {
        if (wg > target.max_workgroup_invocations || wg % sg != 0) continue;
        out.push_back({.variant = std::string(packed ? kPacked : kDirect), .tuning = {quads, wg, pix, sg}});
      }
    }
  }
}

// Le noyau direct et sa variante fp16 empaquetée : quads, pixels par invocation, tailles de sous-groupe.
void add_direct_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                           const lower::Dims& result, std::uint32_t cout_g, std::uint32_t quads, bool packed,
                           std::vector<KernelChoice>& out) {
  const bool conv = node.op == lower::OpKind::Conv;
  for (const std::uint32_t q : {quads, 1U, 2U, 4U}) {
    if (q > quads) continue;
    for (const std::uint32_t wg : {64U, 128U}) {
      if (wg > target.max_workgroup_invocations) continue;
      KernelChoice choice{.variant = std::string(kDirect), .tuning = {q, wg}};
      if (std::ranges::find(out, choice) == out.end()) out.push_back(choice);
      if (packed) {
        KernelChoice half{.variant = std::string(kPacked), .tuning = {q, wg}};
        if (std::ranges::find(out, half) == out.end()) out.push_back(half);
      }
    }
  }
  // Conv 1 × 1 : huit quads (32 canaux de sortie par invocation), l'entrée lue deux fois moins souvent ; sur
  // une 3 × 3, les registres en pâtissent (tune/deduced.cpp).
  const lower::Tensor* w = constant_input(graph, node, lower::kConvW);
  const bool pointwise = w != nullptr && w->dims.size() == 4 && w->dims[2] * w->dims[3] == 1;
  if (conv && pointwise && cout_g >= 32) {
    for (const std::uint32_t wg : {64U, 128U}) {
      if (wg > target.max_workgroup_invocations) continue;
      out.push_back({.variant = std::string(kDirect), .tuning = {8, wg}});
      if (packed) out.push_back({.variant = std::string(kPacked), .tuning = {8, wg}});
    }
  }
  // Conv : plusieurs pixels par invocation (net_conv.glsl, PIX), aux quads par défaut, dans la
  // variante la plus rapide d'ordinaire (fp16 empaqueté si l'appareil l'a).
  const auto width = static_cast<std::uint32_t>(result[3]);
  for (const std::uint32_t pix : {2U, 4U}) {
    if (!conv || width < pix * 2) continue;
    for (const std::uint32_t wg : {64U, 128U}) {
      if (wg > target.max_workgroup_invocations) continue;
      out.push_back({.variant = std::string(packed ? kPacked : kDirect), .tuning = {quads, wg, pix}});
    }
  }
  if (conv) add_subgroup_candidates(target, width, quads, packed, out);
}

}  // namespace

std::expected<std::vector<KernelChoice>, Refusal> candidates(const lower::Graph& graph, std::size_t index,
                                                             const Target& target) {
  const lower::Node& node = graph.nodes[index];
  switch (node.op) {
    case lower::OpKind::Shape:
    case lower::OpKind::Gather:
      return index_candidates(graph, node);
    case lower::OpKind::Conv:
    case lower::OpKind::ConvTranspose:
      break;
    default:
      return std::vector<KernelChoice>{{.variant = "default"}};
  }
  // Conv en profondeur : la variante par canal seule. Le noyau direct, un canal par groupe de travail, y lit
  // 2 octets par pixel et calcule un quad pour un canal : TemporalFix en 1080p, RTX 4070 Ti, 64 canaux en 6 ×
  // 120 × 68 à 257 µs, 48 en 6 × 240 × 135 à 578.
  if (depthwise_eligible(graph, node, target)) {
    std::vector<KernelChoice> out;
    add_depthwise_candidates(graph, node, target, out);
    if (!out.empty()) return out;
  }
  const lower::Tensor& y = graph.tensors[node.outputs[0]];
  if (!y.known || y.dims.size() != 4)
    return refuse_node(RefusalCode::ShapeInvalid, node, "sortie de rang 4 attendue");
  const lower::Dims result = result_dims(node, y.dims);
  const std::uint32_t groups = std::max<std::uint32_t>(1, groups_of(node));
  const std::uint32_t cout_g = static_cast<std::uint32_t>(result[1]) / groups;
  const std::uint32_t quads = default_quads(cout_g);
  std::vector<KernelChoice> out;
  // Les variantes coopmat, en tête pour une famille de la liste d'autorisation, après les autres
  // sinon (Target::matrix_first) : sans autotuner, un appareil hors liste garde le noyau direct.
  std::vector<KernelChoice> matrix;
  const bool conv = node.op == lower::OpKind::Conv;
  if (conv && matrix_eligible(graph, node, target)) {
    const lower::Tensor& x = graph.tensors[node.inputs[lower::kConvX]];
    const auto win = conv_window(graph, node);
    detail::add_matrix_candidates(
        target,
        {.result = result,
         .cinp = x.dims.size() == 4 ? static_cast<std::uint32_t>((x.dims[1] + 15) / 16 * 16) : 16U,
         .window = win ? std::optional<Window>(*win) : std::nullopt,
         .direct_epilogue = direct_epilogue_eligible(graph, node)},
        matrix);
  }
  // Moins de 4 canaux de sortie : une tuile de 16 n'en garde qu'un sur 16 à 4, et le noyau direct, qui lit
  // l'entrée une fois, passe d'abord (TemporalFix, dernière Conv 32 → 1 en 540 × 960 × 6 : 2,30 ms en
  // coopmat_tb, profil par dispatch, RTX 4070 Ti).
  const bool matrix_first = target.matrix_first && cout_g >= kMatrixFirstMinChannels;
  if (matrix_first) std::swap(out, matrix);
  const bool packed = conv && !quantized(node) && target.f16_math && target.f16_storage &&
                      graph.tensors[node.inputs[0]].type == lower::DataType::F16 &&
                      y.type == lower::DataType::F16;
  add_direct_candidates(graph, node, target, result, cout_g, quads, packed, out);
  if (conv) add_split_candidates(graph, node, result, groups, quads, packed, out);
  if (!matrix_eligible(graph, node, target) && winograd_eligible(graph, node, target))
    add_winograd_candidates(target, cout_g, packed, out);
  if (!matrix_first) out.insert(out.end(), matrix.begin(), matrix.end());
  // FP8, INT8, tuiles 8 × 16 × 16 : derrière le noyau direct, choix par défaut et référence de l'autotuner.
  if (conv) add_trailing_candidates(graph, node, target, out);
  return out;
}

// --- Épilogue commun des Conv ---

std::expected<Binding, Refusal> Lowerer::conv_residual(const lower::Node& n, const lower::Epilogue& e,
                                                       ConvConstants& constants,
                                                       std::vector<Bound>* tensors) {
  constants = {.act = static_cast<std::uint32_t>(e.act), .alpha = e.alpha, .lo = e.lo, .hi = e.hi};
  if (!e.residual && !e.gate) return Binding{};
  auto r = bind(n.inputs[lower::kConvResidual]);
  if (!r) return std::unexpected(r.error());
  constants.tr = r->type;
  constants.lr = r->desc.order;
  constants.crp = r->desc.cp;
  constants.residual = e.gate ? 2U : 1U;
  if (tensors != nullptr) tensors->push_back(*r);
  return r->binding;
}

std::expected<Binding, Refusal> Lowerer::prelu_slope(const lower::Node& n, const lower::Epilogue& e,
                                                     std::uint32_t channels) {
  if (e.act != lower::Activation::PRelu) return Binding{};
  const lower::Tensor* s = constant_input(graph_, n, lower::kConvSlope);
  if (s == nullptr) return refuse_node(RefusalCode::ShapeInvalid, n, "pente PRelu non constante");
  return Binding{.kind = BindingKind::Blob, .index = add_blob(channel_floats(s, channels))};
}

// --- Convolution directe et Winograd ---

namespace {

// Le réglage d'une Conv directe, Winograd, par tuiles ou par canal (KernelChoice::tuning).
struct ConvTuning {
  bool winograd = false;
  bool packed = false;
  bool tiled = false;
  bool depthwise = false;
  std::uint32_t quads = 0;
  std::uint32_t wg = 0;
  std::uint32_t pix = 1;      // pixels par invocation
  std::uint32_t sg = 0;       // sous-groupe exigé
  std::uint32_t split = 1;    // tranches de K (V1)
  std::uint32_t groups4 = 1;  // tuiles : paquets de 4 pixels par invocation
};

// nullopt : variante inconnue ou réglage d'une autre longueur.
std::optional<ConvTuning> read_conv_tuning(const KernelChoice& choice) {
  ConvTuning t{.winograd = choice.variant == kWinograd || choice.variant == kWinogradPacked,
               .packed = choice.variant == kPacked || choice.variant == kWinogradPacked,
               .tiled = choice.variant == kTiled,
               .depthwise = choice.variant == kDepthwise};
  const std::vector<std::uint32_t>& v = choice.tuning;
  if ((!t.packed && !t.winograd && !t.tiled && !t.depthwise && choice.variant != kDirect) || v.size() < 2 ||
      v.size() > (t.tiled ? 6U : 5U))
    return std::nullopt;
  t.quads = v[0];
  t.wg = v[1];
  if (v.size() >= 3) t.pix = v[2];
  if (v.size() >= 4) t.sg = v[3];
  if (v.size() >= 5) t.split = v[4];
  if (v.size() == 6) t.groups4 = v[5];
  return t;
}

// Les bornes du réglage, quel que soit le nœud.
bool conv_tuning_in_bounds(const ConvTuning& t, const Target& target) {
  if (t.quads < 1 || t.quads > (t.tiled ? 16U : 8U) || t.wg < 1 || t.wg > target.max_workgroup_invocations ||
      t.pix < 1 || t.pix > 4 || t.split < 1 || t.split > kMaxSplit || (t.split > 1 && t.winograd))
    return false;
  return !t.tiled || (t.sg == 0 && t.quads % t.pix == 0 && t.wg % (t.quads / t.pix) == 0 && t.groups4 >= 1 &&
                      t.groups4 <= 2);
}

// Ce que le nœud ou la cible refusent au réglage, vide s'il tient.
std::string_view conv_feature_problem(const lower::Graph& graph, const lower::Node& n, const Target& target,
                                      const ConvTuning& t) {
  if (t.depthwise &&
      (t.quads != 1 || t.pix != 1 || t.sg != 0 || t.split != 1 || !depthwise_eligible(graph, n, target)))
    return "par canal : Conv en profondeur sur float16 en Nhwc16, réglage {1, invocations}";
  if (t.tiled && !tiled_eligible(graph, n, target)) return "tuiles : Conv sans groupes sur float16 en Nhwc16";
  if (t.sg != 0 && (t.sg < target.subgroup_min || t.sg > target.subgroup_max || t.wg % t.sg != 0))
    return "taille de sous-groupe hors de l'appareil";
  if ((t.packed || t.winograd) && quantized(n)) return "FP8 ou INT8 : noyau direct en float seulement";
  if (t.tiled && target.f16_dot2 && quantized(n))
    return "produits float16 par paires : Conv en float seulement";
  if (t.packed && !(target.f16_math && target.f16_storage)) return "fp16 de calcul absent";
  if (t.winograd && (t.pix != 1 || !winograd_eligible(graph, n, target)))
    return "Winograd : Conv 3 × 3 de pas 1 en float16 seulement";
  return {};
}

// Le module d'un réglage, et le rangement de ses poids : en float, en float16 (fp16 empaqueté), en float16
// par paires de canaux (produits par paires).
enum class ConvWeights : std::uint8_t { F32, F16, F16Pairs };
struct ConvModule {
  std::string name;
  ConvWeights weights = ConvWeights::F32;
};

// Une variante à part du direct, ou `direct` (net_conv selon les tenseurs). Sous Target::f16_dot2, les tuiles
// et le direct non quantifié lisant x en float16 prennent leur variante en produits float16 par paires
// (KIRARI_CONV_DOT2), par l'extension de Valve ou en GLSL ordinaire (Target::f16_dot2_glsl).
ConvModule conv_module(const ConvTuning& t, const Target& target, std::string direct, bool half_pairs) {
  const std::string_view pairs = target.f16_dot2_glsl ? "dot2g" : "dot2";
  const ConvWeights packed = t.packed ? ConvWeights::F16 : ConvWeights::F32;
  if (t.winograd) return {t.packed ? "net_conv_wino_f16p" : "net_conv_wino_f16", packed};
  if (t.packed) return {"net_conv_f16p", ConvWeights::F16};
  if (t.tiled && target.f16_dot2) return {std::format("net_conv_tiled_{}_f16", pairs), ConvWeights::F16Pairs};
  if (t.tiled) return {"net_conv_tiled_f16"};
  if (t.depthwise) return {"net_conv_dw_f16"};
  if (target.f16_dot2 && half_pairs && direct == "net_conv_f16")
    return {std::format("net_conv_{}_f16", pairs), ConvWeights::F16Pairs};
  return {std::move(direct)};
}

// Les poids d'une Conv rangés pour son module.
std::vector<std::byte> conv_blob(const lower::Tensor& w, ConvWeights order, bool winograd,
                                 std::uint32_t groups, std::uint32_t lanes) {
  const BlobType type = order == ConvWeights::F32 ? BlobType::F32 : BlobType::F16;
  if (winograd) return winograd_weights(w, lanes, type);
  if (order == ConvWeights::F16Pairs) return conv_weights_pairs(w, groups, lanes);
  return conv_weights(w, groups, lanes, type);
}

}  // namespace

std::expected<void, Refusal> Lowerer::conv(std::size_t index, const KernelChoice& choice) {
  const lower::Node& n = graph_.nodes[index];
  const std::optional<ConvTuning> tuning = read_conv_tuning(choice);
  if (!tuning)
    return refuse_node(RefusalCode::InputMismatch, n, std::format("variante {} inconnue", choice.variant));
  if (!conv_tuning_in_bounds(*tuning, target_))
    return refuse_node(RefusalCode::InputMismatch, n, "réglage hors de ses bornes");
  if (const std::string_view problem = conv_feature_problem(graph_, n, target_, *tuning); !problem.empty())
    return refuse_node(RefusalCode::FeatureUnavailable, n, problem);
  const auto [winograd, packed, tiled, depthwise, quads, wg, pix, sg, split, groups4] = *tuning;
  const auto* attrs = std::get_if<lower::ConvAttrs>(&n.attrs);
  const lower::Tensor* weights = constant_input(graph_, n, lower::kConvW);
  if (attrs == nullptr || weights == nullptr)
    return refuse_node(RefusalCode::ShapeInvalid, n, "poids non constants");
  auto x = bind(n.inputs[lower::kConvX]);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  const Desc4 yc = result_desc(y->desc, attrs->epilogue);  // forme calculée, avant le DepthToSpace fondu
  auto win = conv_window(graph_, n);
  if (!win) return std::unexpected(win.error());
  const auto groups = static_cast<std::uint32_t>(attrs->group);
  const std::uint32_t cout_g = yc.c / groups;
  const std::uint32_t blocks = div_up(cout_g, 4 * quads);

  ConvConstants e;
  std::vector<Bound> tensors{*x, *y};
  const auto residual = conv_residual(n, attrs->epilogue, e, &tensors);
  if (!residual) return std::unexpected(residual.error());
  const auto slope = prelu_slope(n, attrs->epilogue, yc.c);
  if (!slope) return std::unexpected(slope.error());
  auto direct = shader("net_conv", tensors);
  if (!direct) return std::unexpected(direct.error());
  // Paires lues telles que x les range : x en float16 (type 1), jamais une Conv quantifiée (IN_Q).
  const ConvModule module = conv_module(*tuning, target_, std::move(*direct), !quantized(n) && x->type == 1);
  const std::string& name = module.name;
  const std::uint32_t z = depthwise ? x->desc.n : x->desc.n * groups * blocks * split;
  if (yc.h > kMaxGroups || z > kMaxGroups)
    return refuse_node(RefusalCode::ShapeInvalid, n, "trop de groupes");

  std::vector<std::uint32_t> constants = conv_constants(x->desc, x->type, yc, y->type, *win, groups, e);
  constants.push_back(quads);
  constants.push_back(wg);
  constants.push_back(pix);
  for (const std::uint32_t c : space_constants(attrs->epilogue)) constants.push_back(c);
  constants.push_back(std::bit_cast<std::uint32_t>(attrs->in_quant));
  constants.push_back(std::bit_cast<std::uint32_t>(attrs->out_quant));
  // Poids en float16 : fp16 empaqueté et produits par paires (arrondis, exacts pour un modèle float16).
  const Binding w{.kind = BindingKind::Blob,
                  .index = add_blob(conv_blob(*weights, module.weights, winograd, groups, 4 * quads))};
  const Binding b{.kind = BindingKind::Blob,
                  .index = add_blob(channel_floats(constant_input(graph_, n, lower::kConvB), yc.c))};
  // Winograd : une tuile de 2 × 2 pixels par invocation.
  const std::uint32_t across = winograd ? div_up(yc.w, 2) : div_up(yc.w, pix);
  if (winograd) {
    // Les tuiles de toutes les lignes à la suite sur x (net_conv_wino.glsl).
    emit(index, name, std::move(constants), {x->binding, w, b, *slope, *residual, y->binding}, {},
         {div_up(across * div_up(yc.h, 2), wg), 1, z});
    program_.dispatches.back().subgroup = sg;
    return {};
  }
  // Découpe de K : les sommes partielles de chaque tranche dans le tampon de travail, puis leur somme et
  // l'épilogue (net_conv_reduce), une invocation par valeur de sortie.
  const Binding scratch = split > 1 ? Binding{.kind = BindingKind::Scratch} : Binding{};
  constants.push_back(split);
  std::vector<std::uint32_t> reduce_constants = reduce_then_flush(constants, target_, packed);
  // Tuiles à deux paquets de pixels par invocation : TPG (39), derrière la place de FLUSH (38) ; à un paquet,
  // les constantes d'avant.
  if (tiled && groups4 > 1) constants.insert(constants.end(), {0U, groups4});
  // Tuiles : TM pixels de sortie à la suite par groupe de travail, toutes lignes confondues.
  // Par canal : les quads de canaux de chaque pixel à la suite, tous les pixels sur x.
  const std::array<std::uint32_t, 3> grid =
      depthwise ? std::array<std::uint32_t, 3>{div_up(yc.h * yc.w * div_up(yc.c, 4), wg), 1, z}
      : tiled   ? std::array<std::uint32_t, 3>{div_up(yc.h * yc.w, wg / (quads / pix) * groups4 * 4), 1, z}
                : std::array<std::uint32_t, 3>{div_up(across, wg), yc.h, z};
  if (grid[0] > target_.max_workgroup_count_x)
    return refuse_node(RefusalCode::ShapeInvalid, n, "trop de groupes");
  emit(index, name, std::move(constants), {x->binding, w, b, *slope, *residual, y->binding, scratch}, {},
       grid);
  program_.dispatches.back().subgroup = sg;
  if (split == 1) return {};
  return reduce_split(index, tensors, std::move(reduce_constants),
                      {x->binding, b, *slope, *residual, y->binding},
                      static_cast<std::uint64_t>(x->desc.n) * yc.c * yc.h * yc.w, split);
}

std::expected<void, Refusal> Lowerer::reduce_split(std::size_t index, std::span<const Bound> tensors,
                                                   std::vector<std::uint32_t> constants,
                                                   const std::array<Binding, 5>& io, std::uint64_t outputs,
                                                   std::uint32_t split) {
  program_.scratch_bytes = std::max<std::uint64_t>(program_.scratch_bytes, outputs * split * 4);
  auto reduce = shader("net_conv_reduce", tensors);
  if (!reduce) return std::unexpected(reduce.error());
  emit_linear(index, *reduce, std::move(constants),
              {io[0], Binding{.kind = BindingKind::Scratch}, io[1], io[2], io[3], io[4]}, {}, outputs);
  return {};
}

// --- Convolution en matrices coopératives ---

std::expected<void, Refusal> Lowerer::conv_matrix(std::size_t index, const KernelChoice& choice) {
  const lower::Node& n = graph_.nodes[index];
  const bool acc16 = choice.variant == kMatrixAcc16;
  const bool low_bit = choice.variant == kMatrixInt8;
  if ((!acc16 && !low_bit && choice.variant != kMatrix) || choice.tuning.size() < 2 ||
      choice.tuning.size() > (low_bit ? 3U : 8U))
    return refuse_node(RefusalCode::InputMismatch, n, "réglage coopmat incomplet");
  if (acc16 && !target_.matrix_f16_acc) {
    return refuse_node(RefusalCode::FeatureUnavailable, n, "tuiles à sommes float16 absentes du pilote");
  }
  if (low_bit ? !int8_matrix_eligible(graph_, n, target_) : !matrix_eligible(graph_, n, target_)) {
    return refuse_node(RefusalCode::FeatureUnavailable, n,
                       "matrices coopératives indisponibles pour ce nœud");
  }
  const MatrixTuning t = detail::matrix_tuning(choice);
  const auto [tm, subgroups, shared_b, direct, halo, ntg, split, tiled_b] = t;
  if (const std::string_view problem =
          matrix_tuning_problem(t, acc16 || !direct_epilogue_eligible(graph_, n));
      !problem.empty())
    return refuse_node(RefusalCode::InputMismatch, n, problem);
  const std::uint32_t sgs = matrix_subgroup(target_);
  const std::uint32_t wg = subgroups * sgs;
  const auto* attrs = std::get_if<lower::ConvAttrs>(&n.attrs);
  auto x = bind(n.inputs[lower::kConvX]);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  const Desc4 yc = result_desc(y->desc, attrs->epilogue);  // forme calculée, avant le DepthToSpace fondu
  const std::uint32_t tiles = matrix_tiles(yc.c);
  const std::uint32_t np_shared = shared_b == 1 ? tiles * 16 : 0;
  const std::uint32_t ntw = ntg == 0 ? tiles : ntg;
  if (ntg > tiles || (ntg != 0 && tiles % ntg != 0) || x->desc.n * (tiles / ntw) * split > kMaxGroups)
    return refuse_node(RefusalCode::InputMismatch, n, "découpage des canaux hors de ses bornes");
  if (tm * ntw > 16 || wg > target_.max_workgroup_invocations ||
      detail::matrix_shared_bytes(subgroups, tm, 16, np_shared) > target_.max_shared_memory) {
    return refuse_node(RefusalCode::InputMismatch, n, "réglage coopmat hors de ses bornes");
  }
  auto win = conv_window(graph_, n);
  if (!win) return std::unexpected(win.error());
  const std::uint32_t rows = subgroups * tm;
  const std::uint32_t hpix = detail::matrix_window_pixels(rows, *win);
  if (halo == 1 && (!detail::matrix_halo_stride(*win) || div_up(yc.w, 16) > target_.max_workgroup_count_x ||
                    div_up(yc.h, rows) > kMaxGroups ||
                    detail::matrix_halo_shared_bytes(subgroups, 16, hpix) > target_.max_shared_memory)) {
    return refuse_node(RefusalCode::InputMismatch, n, "tuiles à halo hors de leurs bornes");
  }
  const std::uint32_t kc =
      halo == 1 ? matrix_halo_step_channels(ckp(x->desc), subgroups, hpix, target_.max_shared_memory)
                : matrix_step_channels(ckp(x->desc), subgroups, tm, np_shared, target_.max_shared_memory);
  if (!detail::matrix_split_fits(t, win->kh * win->kw * ckp(x->desc) / kc))
    return refuse_node(RefusalCode::InputMismatch, n, "découpe de K hors de ses bornes");

  ConvConstants e;
  std::vector<Bound> tensors{*x, *y};
  const auto residual = conv_residual(n, attrs->epilogue, e, &tensors);
  if (!residual) return std::unexpected(residual.error());
  const auto slope = prelu_slope(n, attrs->epilogue, yc.c);
  if (!slope) return std::unexpected(slope.error());
  const std::uint32_t pixels = yc.h * yc.w;
  const std::uint32_t bm = subgroups * tm * 16;
  std::vector<std::uint32_t> constants = conv_constants(x->desc, x->type, yc, y->type, *win, 1, e);
  constants.insert(constants.end(), {tm, wg, sgs, kc});
  for (const std::uint32_t c : space_constants(attrs->epilogue)) constants.push_back(c);
  constants.push_back(shared_b);
  if (!low_bit) add_matrix_tail(constants, {direct, halo, ntg, split}, target_);
  const lower::Tensor* weights = constant_input(graph_, n, lower::kConvW);
  Binding w;
  Binding b;
  if (low_bit) {
    // Octets INT8 et échelles retrouvés des poids ; l'entrée arrondie vaut q × in_quant.
    auto blobs = detail::int8_blobs(*weights, constant_input(graph_, n, lower::kConvB), attrs->in_quant,
                                    ckp(x->desc), tiles * 16);
    if (!blobs) return refuse_node(RefusalCode::ShapeInvalid, n, "poids INT8 non retrouvés");
    constants.push_back(std::bit_cast<std::uint32_t>(attrs->in_quant));
    constants.push_back(std::bit_cast<std::uint32_t>(attrs->out_quant));
    w = {.kind = BindingKind::Blob, .index = add_blob(std::move(blobs->weights))};
    b = {.kind = BindingKind::Blob, .index = add_blob(std::move(blobs->bias))};
  } else {
    w = {.kind = BindingKind::Blob,
         .index = add_blob(matrix_b_blob(*weights, ckp(x->desc), tiles * 16, tiled_b == 1, target_))};
    auto bias = channel_floats(constant_input(graph_, n, lower::kConvB), yc.c);
    if (direct == 1) bias = replicated_bias(bias, tiles * 16);
    b = {.kind = BindingKind::Blob, .index = add_blob(std::move(bias))};
  }
  if (x->desc.n > kMaxGroups) return refuse_node(RefusalCode::ShapeInvalid, n, "trop d'images");
  std::vector<Binding> bindings{x->binding, w, b, *slope, *residual, y->binding};
  // Le septième binding de net_conv_coopmat.glsl : les sommes partielles de la découpe de K.
  if (!low_bit) bindings.push_back(split > 1 ? Binding{.kind = BindingKind::Scratch} : Binding{});
  emit(index,
       low_bit ? std::string(detail::kMatrixInt8Shader) : std::string(detail::matrix_shader(acc16, tiled_b)),
       constants, std::move(bindings), {},
       halo == 1
           ? std::array<std::uint32_t, 3>{div_up(yc.w, 16), div_up(yc.h, rows), x->desc.n * (tiles / ntw)}
           : std::array<std::uint32_t, 3>{div_up(pixels, bm), 1, x->desc.n * (tiles / ntw) * split});
  if (sgs != target_.subgroup_size) program_.dispatches.back().subgroup = sgs;
  if (split == 1) return {};
  return reduce_split(index, tensors, detail::matrix_reduce_constants(constants, attrs->epilogue, split),
                      {x->binding, b, *slope, *residual, y->binding},
                      static_cast<std::uint64_t>(x->desc.n) * yc.c * pixels, split);
}

// --- Convolution transposée ---

std::expected<void, Refusal> Lowerer::conv_transpose(std::size_t index, const KernelChoice& choice) {
  const lower::Node& n = graph_.nodes[index];
  if (choice.variant != kDirect || choice.tuning.size() != 2) {
    return refuse_node(RefusalCode::InputMismatch, n, std::format("variante {} inconnue", choice.variant));
  }
  const std::uint32_t quads = choice.tuning[0];
  const std::uint32_t wg = choice.tuning[1];
  if (quads < 1 || quads > 8 || wg < 1 || wg > target_.max_workgroup_invocations) {
    return refuse_node(RefusalCode::InputMismatch, n, "réglage hors de ses bornes");
  }
  const lower::Tensor* weights = constant_input(graph_, n, 1);
  if (weights == nullptr) return refuse_node(RefusalCode::ShapeInvalid, n, "poids non constants");
  auto x = bind(n.inputs[0]);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  auto win = conv_transpose_window(graph_, n);
  if (!win) return std::unexpected(win.error());
  const std::uint32_t groups = groups_of(n);
  const std::uint32_t blocks = div_up(y->desc.c / groups, 4 * quads);
  const std::array tensors{*x, *y};
  auto name = shader("net_conv_transpose", tensors);
  if (!name) return std::unexpected(name.error());
  const std::uint32_t z = x->desc.n * groups * blocks;
  if (y->desc.h > kMaxGroups || z > kMaxGroups)
    return refuse_node(RefusalCode::ShapeInvalid, n, "trop de groupes");
  std::vector<std::uint32_t> constants = conv_constants(x->desc, x->type, y->desc, y->type, *win, groups, {});
  constants.push_back(quads);
  constants.push_back(wg);
  const Binding w{.kind = BindingKind::Blob,
                  .index = add_blob(conv_transpose_weights(*weights, groups, 4 * quads))};
  const Binding b{.kind = BindingKind::Blob,
                  .index = add_blob(channel_floats(constant_input(graph_, n, 2), y->desc.c))};
  emit(index, *name, std::move(constants), {x->binding, w, b, Binding{}, Binding{}, y->binding}, {},
       {div_up(y->desc.w, wg), y->desc.h, z});
  return {};
}

}  // namespace kirari::gpu::vk::net
