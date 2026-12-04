// L'assistant de premier démarrage (docs/ARCHITECTURE.md, 4.8) : six écrans, les goûts d'abord, puis un banc
// borné par ces goûts (machine_calibration.h) et son résultat expliqué. Le moteur se choisit seul (CUDA sur
// une carte qui le prend, Vulkan ailleurs). Ici la logique, sans dessin : quels écrans, dans quel ordre, ce
// qui a été choisi ou sauté, le résumé et ce qui s'applique à la fin. Le dessin est dans
// first_run_wizard.cpp et wizard_screens.cpp, le banc dans wizard_bench.h.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "app/play/bench/machine_calibration.h"
#include "app/play/settings/settings.h"
#include "core/settings.h"

namespace kirari::app::play {

// Dans l'ordre de l'assistant. La valeur est celle de first_run_step (1 à 6) ; une valeur plus haute d'une
// version d'avant reprend au dernier écran.
enum class WizardStep : std::uint8_t {
  Welcome = 1,  // langue de l'interface, ce qui est détecté ; personnaliser ou garder le recommandé
  Watching,     // version et sous-titres, génériques, épisode suivant
  Picture,      // les étages en goûts : netteté, fluidité, stabilité, HDR
  Comfort,      // facultatif : accent, animations, mises à jour, lecteur par défaut
  Bench,        // le banc, borné par les goûts
  Result,       // ce qui est gardé ou retiré, et pourquoi
};
inline constexpr int kWizardSteps = 6;

std::string_view title(WizardStep step);

// Ce que la machine permet ou montre.
struct WizardFacts {
  bool updates_managed = false;  // paquet de distribution, Flatpak : mis à jour ailleurs (ligne grisée)
  bool hdr_display = false;      // l'écran est en HDR : « Couleurs HDR » est proposé
};

// Les écrans de cette machine, dans l'ordre.
std::vector<WizardStep> wizard_steps(const WizardFacts& facts);

// L'état de l'assistant : l'écran courant, ce qui est choisi, ce qui est sauté.
struct Wizard {
  std::vector<WizardStep> steps;
  std::size_t at = 0;
  std::vector<WizardStep> skipped;
  int seen = 0;              // le plus loin atteint (rang de WizardStep), pour reprendre en route
  bool hdr_display = false;  // WizardFacts::hdr_display : « Couleurs HDR » ne s'écrit que s'il est montré
  // Bienvenue.
  std::string interface_language;  // « system », « en » ou « fr » ; vide : celle de play.toml, inchangée
  bool keep_recommended = false;   // « Garder les réglages recommandés » : tout sauté, l'Auto estimé
  // Ce que vous regardez. Le choix des langues (system_language.h) : sa langue (celle du système par défaut),
  // la version, et les préférences de pistes qui en découlent ; advanced_languages les montre une à une.
  std::string own_language = std::string(system_language());
  LanguageVersion language_version = LanguageVersion::Original;
  std::vector<media::LanguagePreset> language_presets = default_language_presets();
  bool advanced_languages = false;
  bool skip_offer = true;      // proposer de passer l'opening et l'ending
  bool online_themes = false;  // compléter avec AniSkip et AnimeThemes (le titre part sur le réseau)
  bool autoplay_next = true;   // l'épisode suivant à la fin
  // Votre image : des goûts, pas des modèles ni des crans.
  bool sharper = true;         // agrandissement (SPAN, ou Anime4K sur une petite carte)
  bool natural_lines = false;  // le tracé d'AnimeJaNai : naturel, ou Sharp1 (le défaut)
  bool smoother = true;        // interpolation jusqu'à la fréquence de l'écran
  bool steadier = true;        // TemporalFix
  bool hdr = true;             // grade HDR anime, quand l'écran est en HDR
  // Confort.
  AccentColor accent = AccentColor::Cyan;
  bool reduce_motion = false;
  UpdateMode update_mode = UpdateMode::Notify;
  bool make_default = false;  // lecteur par défaut des vidéos, demandé à la fin
};

bool skipped(const Wizard& wizard, WizardStep step);
// Le lecteur par défaut est-il demandé ? Non si l'écran qui le propose a été passé (A25-04).
bool make_default_requested(const Wizard& wizard);

// Reprend à l'écran noté dans first_run_step (le suivant du dernier vu), sans dépasser le résultat.
Wizard begin_wizard(const WizardFacts& facts, int last_step_seen);

WizardStep current(const Wizard& wizard);
bool is_first(const Wizard& wizard);
bool is_last(const Wizard& wizard);
void next(Wizard& wizard);      // Suivant
void previous(Wizard& wizard);  // Précédent
void skip(Wizard& wizard);      // Passer : l'écran est noté sauté, on avance
// « Garder les réglages recommandés » : les écrans de goûts et le banc sont sautés, on va au résultat.
void keep_recommended(Wizard& wizard);
// « Étape 3 sur 6 » : le rang parmi les écrans de cette machine.
std::string progress_text(const Wizard& wizard);

// Les étages que le banc essaie : ceux que les goûts gardent.
CalibrationWish calibration_wish(const Wizard& wizard);
// Le banc a-t-il quelque chose à mesurer ? Ni netteté ni fluidité : rien.
bool bench_wanted(const Wizard& wizard);

// Le résumé final : une ligne par choix fait ou sauté, avec où le changer.
std::vector<std::string> wizard_summary(const Wizard& wizard);

// Ce que la fin écrit : le dernier écran vu.
core::Settings wizard_settings(core::Settings settings);
// Les réglages de lecture choisis : langues, génériques, goûts de l'image, confort, et le préréglage Auto (le
// niveau estimé, ou la chaîne calibrée que wizard_bench applique ensuite). Un écran sauté n'écrase rien ; un
// étage décoché sans banc passe en Personnalisé (wizard_without_bench).
PlaySettings wizard_play_settings(const Wizard& wizard, PlaySettings settings);
// L'assistant repris en route ou relancé retrouve les choix enregistrés (P3.3, A25-09).
void resume_choices(Wizard& wizard, const PlaySettings& saved);

}  // namespace kirari::app::play
