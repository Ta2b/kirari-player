// Paramètres des nœuds de l'IR tels que les noyaux les lisent : tenseurs vus en rang 4, fenêtres
// de convolution résolues (auto_pad), échelles de Resize, découpes, marges, axes réduits.
// Les règles sont celles de l'interpréteur de lower (op_window.cpp, op_sample.cpp,
// op_slice.cpp, op_pixel.cpp), recopiées ici parce qu'elles y sont internes ; les tests de
// tests/unit/vk_backend comparent chaque noyau à l'interpréteur.
#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <optional>
#include <vector>

#include "core/types.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::net {

// Un tenseur vu par net_tensor.glsl (TDesc) : rang 4, les rangs plus petits alignés à droite.
struct Desc4 {
  std::uint32_t n = 1;
  std::uint32_t c = 1;
  std::uint32_t h = 1;
  std::uint32_t w = 1;
  std::uint32_t order = 0;  // 0 Nchw, 1 Nhwc16
  std::uint32_t cp = 1;     // canaux rangés (Nhwc16 : multiple de 16)
};

// Canaux de K d'une convolution matricielle : ceux de x complétés à 16 (CKP des noyaux coopmat). cp, le pas
// de pixel, est plus large quand x est une tranche de canaux de son parent (Lowerer::bind).
inline std::uint32_t ckp(const Desc4& x) {
  return (x.c + 15U) / 16U * 16U;
}

// Un booléen calculé (I64 sortant d'une comparaison, de Not ou de And, ou vu à travers Cast, Tile, Expand et
// les changements de forme) : rangé sur l'appareil en flottant, 0 ou 1 (type_code 0).
bool boolean_tensor(const lower::Graph& graph, lower::TensorId id);
// Refus ShapeInvalid : forme inconnue, rang au-delà de 4, ou entier I64 qui atteindrait un noyau (sauf
// booléen).
std::expected<Desc4, Refusal> desc_of(const lower::Graph& graph, lower::TensorId id);
// Un tenseur Nchw de rang quelconque vu à plat (1, 1, 1, éléments) : net_strided.comp ; refus de desc_of hors
// du rang, et Nhwc16.
std::expected<Desc4, Refusal> flat_desc(const lower::Graph& graph, lower::TensorId id);
std::uint32_t type_code(const lower::Graph& graph, lower::TensorId id);  // 0 float, 1 float16
// Un tenseur Nchw contigu de dims vu en rang 4 au plus : les axes voisins de même drapeau (réduit ou non,
// parcouru ou non) réunis, ceux de taille 1 retirés ; la vue et un drapeau par axe gardé. Vide au-delà de 4.
struct Collapsed {
  Desc4 desc;
  std::vector<bool> flags;
};
std::optional<Collapsed> collapse_axes(const lower::Dims& dims, const std::vector<bool>& flags);
// Rang de l'axe logique dans la vue de rang 4 d'un tenseur de rang rank ; refus hors de [0, rank).
std::expected<std::uint32_t, Refusal> axis4(const lower::Node& node, std::int64_t axis, std::size_t rank);

// Fenêtre d'une convolution ou d'un pooling, marges du début résolues.
struct Window {
  std::uint32_t kh = 1;
  std::uint32_t kw = 1;
  std::uint32_t sh = 1;
  std::uint32_t sw = 1;
  std::uint32_t dh = 1;
  std::uint32_t dw = 1;
  std::uint32_t pt = 0;
  std::uint32_t pl = 0;
};

std::expected<Window, Refusal> conv_window(const lower::Graph& graph, const lower::Node& node);
std::expected<Window, Refusal> conv_transpose_window(const lower::Graph& graph, const lower::Node& node);
std::expected<Window, Refusal> pool_window(const lower::Graph& graph, const lower::Node& node);

// Échelles (hauteur, largeur) de Resize, calculées comme l'interpréteur.
std::expected<std::array<float, 2>, Refusal> resize_scales(const lower::Graph& graph,
                                                           const lower::Node& node);

struct SliceAxis {
  std::int64_t start = 0;
  std::int64_t step = 1;
  std::int64_t length = 0;
};
// Une entrée par axe de l'entrée (rang logique).
std::expected<std::vector<SliceAxis>, Refusal> slice_plan(const lower::Graph& graph, const lower::Node& node);

// Marges du début de chaque axe de l'entrée (négatives : découpe) et valeur de remplissage.
std::expected<std::vector<std::int64_t>, Refusal> pad_begins(const lower::Graph& graph,
                                                             const lower::Node& node);
// Remplissage : 0 sans troisième entrée, sinon une constante flottante ; une valeur calculée est refusée.
std::expected<float, Refusal> pad_value(const lower::Graph& graph, const lower::Node& node);

// Axes réduits par ReduceMean, un drapeau par axe de l'entrée ; vide quand le nœud ne fait rien
// (noop_with_empty_axes).
std::expected<std::vector<bool>, Refusal> reduced_axes(const lower::Graph& graph, const lower::Node& node);

// Entiers ou flottants d'une entrée constante du nœud.
std::expected<std::vector<std::int64_t>, Refusal> const_ints(const lower::Graph& graph,
                                                             const lower::Node& node, std::size_t input);
std::expected<std::vector<float>, Refusal> const_floats(const lower::Graph& graph, const lower::Node& node,
                                                        std::size_t input);
bool has_input(const lower::Node& node, std::size_t input);
// L'entrée input du nœud si elle est constante ; nullptr si elle manque ou se calcule.
const lower::Tensor* constant_input(const lower::Graph& graph, const lower::Node& node, std::size_t input);

}  // namespace kirari::gpu::vk::net
