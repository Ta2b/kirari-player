// Ce que l'Auto prend de chaque génération NVIDIA (a-faire-1-0, point 2) : une ligne par génération, ce que
// la carte sait faire pour Kirari et, pour chaque choix, s'il est mesuré ou déduit. Seule l'Ada est mesurée
// (RTX 4070 Ti, la carte du poste de mesure) ; les autres sont déduites de son architecture face à l'Ada. La
// tranche de chaque carte reste celle de data/gpu_tiers.toml (son débit FP16 matriciel face à la 4070 Ti).
#pragma once

#include <optional>
#include <span>
#include <string_view>

namespace kirari::app::play {

enum class NvidiaGeneration : unsigned char { Turing, Ampere, Ada, Hopper, Blackwell };

struct GenerationRow {
  NvidiaGeneration generation;
  std::string_view name;
  std::span<const std::string_view> archs;  // « sm75 », « sm86 »…
  bool fp8 = false;                         // FP8 de TensorRT (gpu::fp8_allowed)
  bool span_fp8 = false;                    // noyaux CUTLASS FP8 de SPAN (SpanFp8Net::supported_device)
  bool span_native = false;                 // SPAN FP16 natif (SpanFp8Net::supported_fp16_device)
  bool gmflow_fast = false;                 // noyaux f16 de GMFlow rapide (nets/gmflow/pair_flow_net.cpp)
  std::string_view measured;                // ce qui est mesuré sur cette génération
  std::string_view deduced;                 // ce qui est déduit, et de quoi
};

// Toutes les générations, de la plus ancienne à la plus récente.
std::span<const GenerationRow> nvidia_generations();
// La ligne d'une architecture (« sm89 ») ; rien pour une architecture hors de la table (avant Turing,
// inconnue).
std::optional<GenerationRow> generation_of_arch(std::string_view arch);

}  // namespace kirari::app::play
