// Abaissement d'un graphe lower optimisé vers les noyaux GLSL du moteur Vulkan : un choix de
// noyau par nœud, puis les dispatchs et les blobs du programme (net/program.h). Un opérateur
// sans noyau, une forme hors des noyaux ou une précision que l'appareil ne tient pas sont
// refusés ici, à la construction, jamais à l'exécution.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/types.h"
#include "gpu/vulkan/backend/net/params.h"
#include "gpu/vulkan/backend/net/program.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::net {

// Version de l'abaissement : change à chaque changement des shaders, des constantes ou du
// rangement des poids, ou des passes du graphe (13 : variante dot4_int8) ; un
// artefact d'une autre version est refusé au chargement.
inline constexpr std::uint32_t kLoweringVersion = 13;

// Variantes candidates d'un nœud, la première étant celle par défaut ; une seule pour les
// opérations sans réglage. Refus OperatorUnknown : opérateur sans noyau Vulkan.
std::expected<std::vector<KernelChoice>, Refusal> candidates(const lower::Graph& graph, std::size_t node,
                                                             const Target& target);

// Construit un programme nœud par nœud ; sert à lower() et à l'autotuner, qui chronomètre un
// nœud seul. Avec des alias (net/alias.h), les copies qu'ils rendent inutiles ne sont pas émises.
class Lowerer {
 public:
  Lowerer(const lower::Graph& graph, const Target& target, std::vector<lower::Alias> aliases = {})
      : graph_(graph), target_(target), aliases_(std::move(aliases)) {}

  // Ajoute les dispatchs et les blobs du nœud. Refus : OperatorUnknown (opérateur sans
  // noyau), InputMismatch (choix inconnu pour cet opérateur), ShapeInvalid (forme ou
  // paramètre hors des noyaux), FeatureUnavailable (float16 sans stockage 16 bits, fp16 de
  // calcul ou matrices coopératives absents).
  std::expected<void, Refusal> node(std::size_t index, const KernelChoice& choice);

  // Fusions entre nœuds (lower() seulement : l'autotuner chronomètre un nœud seul) : la porte de fin de bloc
  // de SPAN dans la 3 × 3 c64_wino qui la précède (net/conv_c64_wino.cpp).
  void fuse_across_nodes() { fuse_ = true; }

  Program take() {
    program_.aliases = std::move(aliases_);
    return std::move(program_);
  }
  const Program& program() const { return program_; }

 private:
  // Un tenseur lié : sa liaison, sa vue de rang 4 et son type (0 float, 1 float16).
  struct Bound {
    Binding binding;
    Desc4 desc;
    std::uint32_t type = 0;
    const lower::Tensor* tensor = nullptr;
  };

  std::expected<Bound, Refusal> bind(lower::TensorId id);
  // La sortie du nœud est-elle une vue de sa première entrée (rien à émettre) ?
  bool viewed(const lower::Node& node) const;
  std::uint32_t add_blob(std::vector<std::byte> bytes);
  std::expected<std::string, Refusal> shader(std::string_view base, std::span<const Bound> tensors) const;
  void emit(std::size_t node, std::string shader, std::vector<std::uint32_t> constants,
            std::vector<Binding> bindings, std::vector<std::uint32_t> push,
            std::array<std::uint32_t, 3> groups);
  void emit_linear(std::size_t node, std::string shader, std::vector<std::uint32_t> constants,
                   std::vector<Binding> bindings, std::vector<std::uint32_t> push, std::uint64_t count);

  std::expected<void, Refusal> unary(std::size_t index);
  std::expected<void, Refusal> binary(std::size_t index);
  std::expected<void, Refusal> concat(std::size_t index);
  // Le Concat des quatre phases d'une ConvTranspose de pas 2 que lit seul un DepthToSpace DCR 2 × 2 : les
  // deux en un passage (net_phase_space.comp), le DepthToSpace absorbé. Rien si le motif n'y est pas.
  std::optional<std::expected<void, Refusal>> phase_space(std::size_t index);
  std::expected<void, Refusal> split(std::size_t index);
  std::expected<void, Refusal> slice(std::size_t index);
  std::expected<void, Refusal> transpose(std::size_t index);
  std::expected<void, Refusal> depth_space(std::size_t index);
  std::expected<void, Refusal> pad(std::size_t index);
  std::expected<void, Refusal> resize(std::size_t index);
  std::expected<void, Refusal> grid_sample(std::size_t index);
  std::expected<void, Refusal> reduce(std::size_t index);
  std::expected<void, Refusal> cum_sum(std::size_t index);
  std::expected<void, Refusal> expand(std::size_t index);
  std::expected<void, Refusal> average_pool(std::size_t index);
  // Le noyau de la variante choisie : direct, coopmat, coopmat_m8, dot4_int8 ou c64_wino.
  std::expected<void, Refusal> conv_variant(std::size_t index, const KernelChoice& choice);
  std::expected<void, Refusal> conv(std::size_t index, const KernelChoice& choice);
  std::expected<void, Refusal> conv_matrix(std::size_t index, const KernelChoice& choice);
  // Variante coopmat_m8, en tuiles 8 × 16 × 16 (net/conv_m8.cpp).
  std::expected<void, Refusal> conv_matrix_m8(std::size_t index, const KernelChoice& choice);
  // Variante dot4_int8, produits scalaires INT8 de quatre octets (net/conv_dot4.cpp).
  std::expected<void, Refusal> conv_dot4(std::size_t index, const KernelChoice& choice);
  // Variante c64_wino, Winograd F(2,3) vertical des 3 × 3 de 64 canaux (net/conv_c64_wino.cpp).
  std::expected<void, Refusal> conv_c64_wino(std::size_t index, const KernelChoice& choice);
  std::expected<void, Refusal> conv_transpose(std::size_t index, const KernelChoice& choice);

  const lower::Graph& graph_;
  Target target_;
  std::vector<lower::Alias> aliases_;
  Program program_;
  std::map<lower::TensorId, std::uint32_t> constants_;  // constantes déjà rangées en blob
  bool fuse_ = false;
  std::vector<bool> absorbed_;  // nœuds calculés par la fusion d'un nœud précédent : rien à émettre
};

// Le programme entier : un choix par nœud, dans l'ordre du graphe, avec les alias que
// target.storage_alignment permet.
std::expected<Program, Refusal> lower(const lower::Graph& graph, std::span<const KernelChoice> choices,
                                      const Target& target);

// Les choix par défaut (premier candidat de chaque nœud).
std::expected<std::vector<KernelChoice>, Refusal> default_choices(const lower::Graph& graph,
                                                                  const Target& target);

}  // namespace kirari::gpu::vk::net
