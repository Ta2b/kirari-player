// L'assistant de premier démarrage (docs/ARCHITECTURE.md, 4.8) : cinq écrans guidés au plus, l'écran des
// moteurs n'ayant lieu que si un moteur autre que Vulkan est possible (P3.18). Ici la logique, sans dessin :
// quels écrans, dans quel ordre, ce qui a été choisi ou sauté, le résumé final et ce qui s'applique à
// « Terminer ». Le dessin est dans first_run_wizard.cpp.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "app/play/settings/settings.h"
#include "core/settings.h"

namespace kirari::app::play {

// Dans l'ordre de l'assistant (P3.18) : les choix légers d'abord, le lourd (moteurs) en dernier, puis Prêt,
// qui pose le préréglage Auto estimé pour la carte (gpu_tier.h). La valeur est celle de first_run_step (1 à
// 5) ; une valeur plus haute d'une version d'avant (1 à 8) reprend au dernier écran.
enum class WizardStep : std::uint8_t {
  Welcome = 1,  // carte, tranche, écran, langue de l'interface
  Languages,    // sa langue, version originale ou doublée (Avancé : les pistes une à une)
  Updates,      // intégration : mises à jour (Me prévenir / Jamais), lecteur par défaut
  Engines,      // moteurs à installer (TensorRT sur RTX)
  Motion,       // rendre le mouvement plus fluide (l'interpolation) : oui ou non (lot 6)
  Summary,      // Prêt : ce qui a été choisi, les réglages de la carte
};
inline constexpr int kWizardSteps = 6;

// « Bienvenue », « Langues », « Intégration », « Moteur », « Mouvement », « Prêt »
std::string_view title(WizardStep step);

// Ce que la machine permet : les écrans sans objet sont sautés.
struct WizardFacts {
  bool engine_choice = true;     // un moteur autre que Vulkan est possible (sinon pas d'écran Moteur)
  bool updates_managed = false;  // paquet de distribution, Flatpak : mis à jour ailleurs (écran grisé, gardé)
  bool motion_choice = true;     // la carte peut interpoler (pas Économe) : sinon pas d'écran Mouvement
};

// Les écrans de cette machine, dans l'ordre.
std::vector<WizardStep> wizard_steps(const WizardFacts& facts);

// L'état de l'assistant : l'écran courant, ce qui est choisi, ce qui est sauté.

struct Wizard {
  std::vector<WizardStep> steps;
  std::size_t at = 0;
  std::vector<WizardStep> skipped;
  UpdateMode update_mode = UpdateMode::Notify;
  // Le choix des langues (system_language.h) : sa langue (celle du système par défaut), la version, et les
  // préférences de pistes qui en découlent ; advanced_languages montre ces préférences une à une.
  std::string own_language = std::string(system_language());
  LanguageVersion language_version = LanguageVersion::Original;
  std::vector<media::LanguagePreset> language_presets = default_language_presets();
  bool advanced_languages = false;
  std::string interface_language;  // « system », « en » ou « fr » ; vide : celle de play.toml, inchangée
  bool make_default = false;       // lecteur par défaut des vidéos, demandé à « Terminer »
  // L'interpolation voulue (ChainSettings::interpolate) : oui par défaut, comme le lecteur sans assistant.
  bool smooth_motion = true;
  int seen = 0;  // le plus loin atteint (rang de WizardStep), pour reprendre en route
};

// L'écran Moteur a-t-il été passé par « Suivant » (dans cette séance, ou dans une séance précédente dont
// saved_step est le dernier écran vu) ? Sans lui, aucune licence n'a été montrée : rien ne se télécharge.
// Vrai quand cette machine n'a pas d'écran Moteur.
bool engines_reviewed(const Wizard& wizard, int saved_step);

// Le lecteur par défaut est-il demandé ? Non si l'écran qui le propose a été passé (A25-04).
bool make_default_requested(const Wizard& wizard);

// Reprend à l'écran noté dans first_run_step (le suivant du dernier vu), sans dépasser le résumé.
Wizard begin_wizard(const WizardFacts& facts, int last_step_seen);

WizardStep current(const Wizard& wizard);
bool is_first(const Wizard& wizard);
bool is_last(const Wizard& wizard);
void next(Wizard& wizard);      // Suivant
void previous(Wizard& wizard);  // Précédent
void skip(Wizard& wizard);      // Passer : l'écran est noté sauté, on avance
// « Étape 3 sur 5 » : le rang parmi les écrans de cette machine.
std::string progress_text(const Wizard& wizard);

// Le résumé final : une ligne par choix fait ou sauté, avec où le changer.
std::vector<std::string> wizard_summary(const Wizard& wizard);

// Ce que « Terminer » écrit : les mises à jour, le dernier écran vu.
core::Settings wizard_settings(core::Settings settings);
// Les réglages de lecture : langues, mises à jour choisis, et le préréglage Auto (le niveau estimé pour la
// carte). Un écran sauté n'écrase rien.
PlaySettings wizard_play_settings(const Wizard& wizard, PlaySettings settings);
// P3.3 : l'assistant repris en route retrouve les choix enregistrés à chaque écran (mises à jour, langues).
void resume_choices(Wizard& wizard, const PlaySettings& saved);

}  // namespace kirari::app::play
