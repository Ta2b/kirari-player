// La table des générations NVIDIA (nvidia_generations.h).
#include "app/play/engines/nvidia_generations.h"

#include <algorithm>
#include <array>

namespace kirari::app::play {
namespace {

constexpr std::array<std::string_view, 1> kTuring{"sm75"};
constexpr std::array<std::string_view, 3> kAmpere{"sm80", "sm86", "sm87"};
constexpr std::array<std::string_view, 1> kAda{"sm89"};
constexpr std::array<std::string_view, 1> kHopper{"sm90"};
constexpr std::array<std::string_view, 2> kBlackwell{"sm100", "sm120"};

constexpr std::array kRows{
    GenerationRow{.generation = NvidiaGeneration::Turing,
                  .name = "Turing (RTX 20, GTX 16)",
                  .archs = kTuring,
                  .span_native = true,
                  .measured = "rien",
                  .deduced = "TensorRT FP16, le SPAN natif FP16 et les mélanges natifs fixés de l'Ada (mma "
                             "m16n8k8 au lieu de m16n8k16, copies synchrones au lieu de cp.async) ; ni FP8, "
                             "ni GMFlow rapide (noyaux de l'Ada)"},
    GenerationRow{.generation = NvidiaGeneration::Ampere,
                  .name = "Ampere (RTX 30, RTX A)",
                  .archs = kAmpere,
                  .span_native = true,
                  .measured = "rien",
                  .deduced =
                      "SPAN natif FP16 (mêmes instructions que l'Ada, sm 8.6 et 8.7) et les mélanges natifs "
                      "fixés de l'Ada ; pas de FP8 matériel, ni GMFlow rapide (réglés sur l'Ada)"},
    GenerationRow{.generation = NvidiaGeneration::Ada,
                  .name = "Ada (RTX 40, RTX Ada)",
                  .archs = kAda,
                  .fp8 = true,
                  .span_fp8 = true,
                  .span_native = true,
                  .gmflow_fast = true,
                  .measured = "RTX 4070 Ti : SPAN natif 9,3 ms en 1080p, mélanges natifs fixés (RIFE, GMFSS, "
                              "TemporalFix, DistilDRBA), GMFlow rapide −10 %, FP8 de SPAN",
                  .deduced = "les autres cartes Ada, à l'échelle de leur débit (data/gpu_tiers.toml)"},
    GenerationRow{.generation = NvidiaGeneration::Hopper,
                  .name = "Hopper (H100, H200)",
                  .archs = kHopper,
                  .fp8 = true,
                  .measured = "rien",
                  .deduced = "FP8 de TensorRT comme l'Ada ; ni SPAN natif ni GMFlow rapide"},
    GenerationRow{.generation = NvidiaGeneration::Blackwell,
                  .name = "Blackwell (RTX 50, RTX PRO)",
                  .archs = kBlackwell,
                  .span_native = true,
                  .measured = "rien",
                  .deduced =
                      "SPAN natif (mêmes instructions que l'Ada) et les mélanges fixés de l'Ada ; pas de "
                      "FP8 tant qu'aucune mesure ne le justifie, ni GMFlow rapide (noyaux de l'Ada)"},
};

}  // namespace

std::span<const GenerationRow> nvidia_generations() {
  return kRows;
}

std::optional<GenerationRow> generation_of_arch(std::string_view arch) {
  for (const GenerationRow& row : kRows)
    if (std::ranges::find(row.archs, arch) != row.archs.end()) return row;
  return std::nullopt;
}

}  // namespace kirari::app::play
