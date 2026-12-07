// L'assistant du premier lancement (wizard.h : Bienvenue, ce que vous regardez, votre image, confort, le
// banc, le résultat) : le GPU vu par Vulkan, les moteurs que core::recommend_engines présélectionne pour lui
// (Vulkan toujours). Sa fin écrit settings.toml (moteurs choisis, first_run_done) ; --first-run le remontre,
// comme « Relancer l'assistant » pendant la lecture.
//
// SPAN et RIFE passent par CUDA sur une carte NVIDIA qui l'a choisi, sinon par le backend
// Vulkan. Ce qui change se dit au journal.
#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "app/play/settings/settings.h"
#include "app/play/ui/menu/settings_panel.h"
#include "app/play/ui/wizard.h"
#include "chain/plan/gpu_facts.h"
#include "core/engines.h"
#include "core/gpu_device.h"
#include "core/settings.h"

namespace kirari::app::play {

class WizardBench;

// A37-08, A37-11 : pourquoi le pilote empêche CUDA (pilote NVIDIA trop ancien, ou NVK) ; vide sinon,
// et hors NVIDIA.
std::string cuda_driver_problem(const GpuFacts& gpu);
// « NVIDIA GeForce RTX 4070 Ti · 12 Go · cœurs Tensor »
std::string gpu_line(const GpuFacts& gpu);

// Resizable BAR (ou Smart Access Memory) : « actif, 16 Go », « inactif, 256 Mo », ou rien quand la
// carte n'est pas une carte à mémoire dédiée ou que le pilote n'expose pas de tas visible.
std::string rebar_text(const GpuFacts& gpu);
// Resizable BAR connu et inactif, quelle que soit la langue de rebar_text.
bool rebar_inactive(const GpuFacts& gpu);

// Ce qui est déjà sur ce poste.
struct EnginesHere {
  // Le système dont l'écran propose les moteurs : celui de l'hôte, ou celui qu'un test vérifie.
  core::Os os = core::kHostOs;
  bool on_cuda = false;  // backend kirari_backend_cuda trouvé
};

struct EngineRow {
  core::EngineOffer offer;
  bool usable = false;  // présent et accepté par le pilote
  bool chosen = false;
  std::string status;  // « livré avec le lecteur », ou ce qui l'empêche
};

// P3.4 : les lignes Moteurs du résumé de l'assistant : les moteurs retenus, et le moteur recommandé pour
// cette carte qui n'est pas pris, avec sa raison (A25-02, A25-13).
std::vector<std::string> engines_summary(const std::vector<EngineRow>& rows);

struct FirstRunView {
  std::string gpu;
  std::vector<EngineRow> engines;
  bool done = false;       // « Terminer »
  bool cancelled = false;  // « Annuler » (pendant une lecture seulement) : rien ne change
  // Ouvert pendant une lecture, l'assistant entier compris (A25-14) : « Annuler » rend la lecture, fermer
  // la fenêtre n'est plus la seule sortie.
  bool during_playback = false;
  // L'assistant du premier lancement (wizard.h).
  Wizard wizard;
  WizardFacts facts;
  std::string tier_line;     // « Niveau estimé : Rapide »
  std::string tier_detail;   // ce que ce niveau règle : agrandissement, interpolation, grade (tier_summary)
  std::string display_line;  // « Écran 3840×2160 · 165 Hz »
  bool laptop = false;       // un portable (A25-03)
  // Refait les textes traduits à la construction (ligne GPU, niveau, écran, état des moteurs) quand la
  // langue de l'interface change à l'écran Bienvenue (B25-02).
  std::function<void(FirstRunView&)> retranslate;
  // Le banc de l'écran « Kirari mesure votre carte », lancé en y arrivant (wizard_bench.h) ; vide sans rien
  // à mesurer.
  std::shared_ptr<WizardBench> bench;
};

// Les lignes de recommend_engines pour ce GPU, choisies selon la présélection au premier lancement, selon le
// choix de current ensuite (Vulkan toujours).
FirstRunView first_run_view(const GpuFacts& gpu, const EnginesHere& here, const core::Settings& current = {});

// settings avec les moteurs choisis, ceux présents, les préférés qui en découlent, et
// first_run_done.
core::Settings settings_after(const FirstRunView& view, core::Settings settings);

// id fait partie des moteurs choisis à l'écran de bienvenue.
bool chosen(const core::Settings& settings, core::EngineId id);

// Les bibliothèques de backend à essayer, dans l'ordre : celle de CUDA seulement si
// leur moteur a été choisi, Vulkan restant le recours.
std::vector<std::filesystem::path> backends_within(std::span<const std::filesystem::path> candidates,
                                                   const core::Settings& engines);

// La chaîne que les moteurs choisis permettent : sans CUDA ni Vulkan, ni SPAN ni RIFE. notes dit ce
// qui a changé.
PlaySettings within_engines(PlaySettings settings, const core::Settings& engines,
                            std::vector<std::string>& notes);
// « Vulkan, CUDA », pour l'encadré Moteur.
std::string chosen_line(const core::Settings& engines);

std::string_view engine_label(core::EngineId id);

// Dessine l'assistant dans le cadre ImGui en cours ; view.done passe à vrai sur « Terminer »,
// view.cancelled sur « Annuler ».
void draw_first_run(FirstRunView& view, float scale);

}  // namespace kirari::app::play
