// La configuration automatique (docs/ARCHITECTURE.md, 4.7) : un préréglage (Auto, Économe, Rapide,
// Normal, Qualité, Ultra, Personnalisé) donne la chaîne (réduction, SPAN, interpolation) selon la
// tranche de la carte (gpu_tier.h), l'écran et la vidéo. « Personnalisé » ne touche à rien : c'est
// l'état des réglages faits à la main, jamais écrasé. Seule la chaîne est écrite ; le HDR, les
// couleurs, le son et les langues restent à l'utilisateur.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "chain/plan/calibrated_chain.h"
#include "chain/plan/chain_settings.h"
#include "chain/plan/gpu_tier.h"
#include "core/source_info.h"

namespace kirari::app::play {

// DistilDRBA dans l'Auto (tranches Qualité et Ultra) : faux tant que sa porte de qualité n'est pas passée. La
// porte (décision 8 de docs/decisions.md, A07-13) : au banc de qualité (docs/bancs.md), sur des
// fenêtres d'un vrai épisode, DistilDRBA doit faire au moins aussi bien que RIFE 4.25 contre l'image vraie,
// et tenir son temps sur la carte. D'ici là ces tranches prennent RIFE 4.25 (level_rife_model). Le choix
// manuel de DistilDRBA reste ouvert.
inline constexpr bool kDistilDrbaInAuto = false;

// ArtCNN (P6.7) dans les tranches Économe et Léger : faux tant que le banc sur petite carte
// (tools/bench/banc_leger.sh, docs/moteurs.md) n'a pas montré une meilleure image qu'Économe (sans
// agrandissement) au même coût. Vrai, Économe agrandit avec ArtCNN C4F16 au lieu de jouer la source telle
// quelle, et Léger prend ArtCNN C4F32 à la place de SPAN (kEconomySpanModel et kLightTierSpanModel,
// auto_config.cpp). Le choix manuel dans la liste des modèles reste ouvert.
inline constexpr bool kLightSpanInAuto = false;

// Anime4K Fast (anime4k_choice.h) dans la tranche Économe, préréglage et Auto : faux tant que le banc des
// petites cartes (tools/bench/petits_gpu.py, docs/anime4k.md) n'a pas montré, sur un iGPU, une image
// meilleure qu'Économe sans agrandissement, tenue sans image perdue. Vrai, Économe agrandit avec lui depuis
// la moitié de l'écran ; il y prime sur ArtCNN (aucun moteur de réseau à construire). Le choix manuel dans la
// liste des modèles reste ouvert.
inline constexpr bool kAnime4kInAuto = false;

std::string_view key(
    Preset preset);  // « auto », « economy », « fast », « normal », « quality », « ultra », « custom »
// Le libellé anglais du menu, clé de traduction (ui/chain_labels.h : label).
std::string_view label_key(Preset preset);
std::optional<Preset> preset_from_key(std::string_view text);

// Les modèles d'un niveau, en FP16 : le SPAN Balanced Sharp (b8f64) et RIFE 4.25 aux niveaux Qualité et Ultra
// (Tier::Quality et Tier::Ultra), le SPAN par défaut (Performance Sharp, b5f48 ; rendu vide) et RIFE 4.22
// lite en dessous. La calibration joue ces mêmes modèles (machine_calibration.h), puis ceux de Qualité quand
// la chaîne tient au plus haut palier : calibrer ne baisse jamais le modèle (A49-01, A38-02) et peut le
// monter (C07-03). Le b8f64 FP16 prend 8,3 ms en 1088 × 1920 sur une RTX 4070 Ti en CUDA natif, 15,4 ms sous
// Vulkan, pour un seul SPAN par image source (41,7 ms à 24 i/s) ; la calibration de cette carte tient la
// chaîne de Qualité en 1080p sous CUDA, en 720p sous Vulkan avec la stabilisation (docs/interpolation.md).
inline constexpr std::string_view kQualitySpanModel =
    "2x_AnimeJaNai_HD_V3.1Sharp1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx";
inline constexpr std::string_view kQualityRifeModel = "rife_v4.25.onnx";
inline constexpr std::string_view kLightRifeModel = "rife_v4.22_lite.onnx";
std::string_view level_span_model(Tier level);  // vide : le modèle par défaut du lecteur
std::string_view level_rife_model(Tier level);

// La machine : sa tranche détectée et l'écran. display_height et display_hz à 0 : inconnus (1080p, 60 Hz).
struct Machine {
  Tier tier = Tier::Normal;
  int display_height = 0;
  double display_hz = 0.0;
  // Ce que l'exploration du benchmark a trouvé de mieux que la chaîne du niveau (bench.toml) ; 0 ou vide : la
  // chaîne du niveau telle quelle. Ne valent que pour le préréglage Auto.
  int explored_work_height = 0;
  std::string explored_rife_model;
  std::optional<CalibratedChain> calibrated;  // Auto calibré : prime sur l'exploration et le niveau
  int display_width = 0;  // 0 : inconnue, l'image prend alors toute la hauteur de l'écran (A37-06)
  // Des unités matricielles que les réseaux emploient (gpu_facts.h : matrix_units). Sans elles, le préréglage
  // Auto prend ArtCNN C4F16 à la place de SPAN (auto_config.cpp : set_span), à la même hauteur de travail, et
  // garde RIFE. La calibration et le benchmark y mesurent ArtCNN aussi (machine_calibration.h :
  // calibration_models) : l'Auto calibré rejoue ce qu'ils ont mesuré. Les autres préréglages et le menu
  // gardent SPAN.
  bool matrices = true;
};

// La hauteur de travail d'un niveau sur cet écran, avant l'exploration et la source (0 : écran inconnu,
// 1080p) : celle que le préréglage Auto règle, et que l'infobulle conseille (card_advice.h).
int level_work_height(Tier level, int display_height);

// Le niveau de chaîne d'un préréglage : Auto prend la tranche de la machine ; Économe, Rapide, Normal,
// Qualité et Ultra donnent les niveaux 0 à 4. Personnalisé : rien.
std::optional<Tier> chain_level(Preset preset, Tier detected);

// settings avec la chaîne du préréglage pour cette machine et cette source ; settings.preset ==
// Custom : inchangé. Idempotente.
ChainSettings apply_preset(const ChainSettings& settings, const Machine& machine,
                           const core::SourceInfo& source);

// La chaîne (celle que apply_preset écrit) diffère-t-elle entre a et b ? Un réglage de chaîne fait à la main
// pendant qu'un préréglage est choisi bascule les réglages en Personnalisé.
bool preset_chain_differs(const ChainSettings& a, const ChainSettings& b);

// P3.21 : la fenêtre passée sur un écran d'une autre hauteur rouvre la chaîne d'un préréglage (la hauteur de
// travail suit l'écran courant) ; Personnalisé garde la sienne. A37-07 : un écran d'une autre fréquence
// aussi, quand l'interpolation s'allume ou s'éteint (fréquence / cadence de la source passe de ×1 à ×2 ou
// plus) ; au-delà, l'Auto suit l'écran en lecture (Q1). Fréquences ou cadence inconnues (0) : seule la
// hauteur compte.
struct DisplayMove {
  int opened_height = 0;  // l'écran de l'ouverture
  double opened_hz = 0.0;
  double source_fps = 0.0;
  int now_height = 0;  // l'écran courant
  double now_hz = 0.0;
  Tier level = Tier::Normal;  // le niveau détecté de la carte, que l'Auto suit
  int source_height = 0;      // 0 : inconnue, la hauteur de travail n'est pas bornée par la source
  // La même ouverture, vue sur l'écran courant.
  DisplayMove now(int height, double hz) const {
    DisplayMove out = *this;
    out.now_height = height;
    out.now_hz = hz;
    return out;
  }
};
bool display_moves_chain(Preset preset, const DisplayMove& move);

}  // namespace kirari::app::play
