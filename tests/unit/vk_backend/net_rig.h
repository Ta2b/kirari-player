// Banc des tests du moteur de réseaux : un appareil Vulkan créé (la RTX ici, lavapipe en CI),
// l'exécution d'un graphe lower abaissé, et sa comparaison avec l'interpréteur CPU FP32.
// Sans Vulkan, le test est sauté avec la raison ; tout autre refus le fait échouer.
#pragma once

#include <bit>
#include <chrono>
#include <cstdint>
#include <expected>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "core/types.h"
#include "gpu/vulkan/backend/net/head_split.h"
#include "gpu/vulkan/backend/net/program.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "lower/interpreter.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::test {

std::string describe(const Refusal& refusal);

template <class T>
T require_value(std::expected<T, Refusal> result) {
  if (!result) FAIL(describe(result.error()));
  return std::move(*result);
}

inline void require_ok(const std::expected<void, Refusal>& done) {
  if (!done) FAIL(describe(done.error()));
}

template <class T>
void require_refusal(const std::expected<T, Refusal>& result, RefusalCode code) {
  REQUIRE_FALSE(result.has_value());
  INFO(describe(result.error()));
  CHECK(result.error().code == code);
}

struct NetRig {
  std::unique_ptr<VkContext> context;
  std::unique_ptr<MemoryAllocator> memory;
  std::unique_ptr<PipelineCache> pipelines;
  net::Target target;
};

// Appareil du système avec les matrices coopératives activées s'il les a. Saute sans Vulkan.
NetRig make_net_rig();
// Saute sans stockage 16 bits.
void require_f16(const NetRig& rig);
// Les pipelines du cache de l'appareil relâchés, entre deux nœuds d'un balayage de variantes : il les
// garderait tous jusqu'à la fin du cas (sous TSan, 4,9 Go pour la ConvTranspose par phases), et ctest en
// lance trois à la fois. Rien ne doit plus tenir *rig.pipelines (Autotuner, moteur).
void release_pipelines(NetRig& rig);

// Le graphe exécuté sur l'appareil avec ces choix (ceux par défaut si vide), entrées dans
// l'ordre de graph.inputs ; sorties en float dans l'ordre de graph.outputs. timeout : l'attente de la fin
// (un grand graphe sous lavapipe dépasse les 10 s par défaut).
std::vector<kirari::lower::Value> run_on_device(NetRig& rig, const kirari::lower::Graph& graph,
                                                std::span<const kirari::lower::NamedValue> inputs,
                                                std::span<const net::KernelChoice> choices = {},
                                                std::chrono::nanoseconds timeout = std::chrono::seconds(10));

// L'interpréteur sur le même graphe.
std::vector<kirari::lower::Value> run_reference(const kirari::lower::Graph& graph,
                                                std::span<const kirari::lower::NamedValue> inputs);

// Écart toléré : |gpu − ref| ≤ atol + rtol × |ref| pour chaque élément ; le pire est rapporté.
struct Tolerance {
  float rtol = 1e-4F;
  float atol = 1e-5F;
};
inline constexpr Tolerance kFp32{.rtol = 1e-4F, .atol = 1e-5F};
// float16 : chaque tenseur rangé arrondit à 2^-11 près ; quelques arrondis s'accumulent.
inline constexpr Tolerance kFp16{.rtol = 8e-3F, .atol = 4e-3F};

void require_close(const kirari::lower::Value& got, const kirari::lower::Value& want, Tolerance tolerance,
                   const std::string& what);

// Exécute et compare chaque sortie à l'interpréteur. timeout : comme run_on_device.
void check_graph(NetRig& rig, const kirari::lower::Graph& graph,
                 std::span<const kirari::lower::NamedValue> inputs, Tolerance tolerance,
                 std::span<const net::KernelChoice> choices = {},
                 std::chrono::nanoseconds timeout = std::chrono::seconds(10));

// Valeurs déterministes de la forme donnée, dans [lo, hi[, arrondies en float16 si type F16.
// Empreinte FNV-1a des bits d'une sortie : les bancs l'écrivent, pour comparer deux versions d'un shader au
// bit près.
inline std::uint64_t fingerprint(std::span<const float> values) {
  std::uint64_t h = 1469598103934665603ULL;
  for (const float v : values) {
    h ^= std::bit_cast<std::uint32_t>(v);
    h *= 1099511628211ULL;
  }
  return h;
}

kirari::lower::Value test_values(kirari::lower::DataType type, const kirari::lower::Dims& dims,
                                 std::size_t seed, float lo = -1.0F, float hi = 1.0F);

// La ConvTranspose 4 × 4 de pas 2, marge 1, d'une queue (net/head_split.h, read_tail), en double sur F en
// Nhwc (h × w points, tail.in_channels canaux) : Y en plans de 2 h × 2 w. La vérité des projections par
// phases.
std::vector<double> conv_transpose_of(const net::ConvTail& tail, const std::vector<double>& f, int h, int w);

}  // namespace kirari::gpu::vk::test
