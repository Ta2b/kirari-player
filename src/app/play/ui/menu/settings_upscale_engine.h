// L'agrandissement en tête de l'onglet Vidéo > Agrandissement, rangé comme l'interpolation : une liste du
// moteur (Désactivé, Anime4K, ArtCNN, AnimeJaNai), puis les réglages propres au moteur choisi, toujours à la
// même place : la variante (deux boutons, du plus léger au plus fin) et les traits d'AnimeJaNai. Rien de
// neuf dans play.toml : moteur et variante se lisent de `upscale` et `model`.
#pragma once

#include <cstdint>
#include <optional>
#include <string_view>

#include "app/play/settings/settings.h"
#include "app/play/ui/menu/settings_panel.h"

namespace kirari::app::play {

enum class UpscaleEngine : std::uint8_t { Anime4k, ArtCnn, AnimeJaNai };

// Le moteur d'un modèle ; nullopt : un modèle hors catalogue (--model, un essai).
std::optional<UpscaleEngine> upscale_engine(std::string_view model);
// Le modèle d'un moteur et d'une variante (0 : la plus légère), avec ou sans Sharp1 quand il en a une.
std::string_view upscale_engine_model(UpscaleEngine engine, int variant, bool sharp);

// La liste du moteur et son infobulle ; elle allume ou éteint l'agrandissement et pose le modèle.
void upscale_combo(PlaySettings& d, const SettingsChoices& choices);
// La variante du moteur en cours : Fast ou HQ, Light ou Standard, Performance ou Balanced.
void upscale_variant(PlaySettings& d, const SettingsChoices& choices);
// Les traits d'AnimeJaNai (Sharp1) ; grisés pour les autres moteurs.
void lines_choice(PlaySettings& d, const SettingsChoices& choices);
// Le modèle est-il une variante Sharp1 d'AnimeJaNai ?
bool is_sharp(std::string_view model);
// L'agrandissement tourne : allumé, avec un modèle (rien d'installé : Désactivé).
bool upscale_on(const PlaySettings& d, const SettingsChoices& choices);

}  // namespace kirari::app::play
