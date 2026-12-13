// La liste du moteur d'agrandissement, sa variante et les traits d'AnimeJaNai (settings_upscale_engine.h).
#include "app/play/ui/menu/settings_upscale_engine.h"

#include <algorithm>
#include <array>
#include <string>
#include <vector>

#include <imgui.h>

#include "app/play/i18n/i18n.h"
#include "app/play/ui/menu/card_advice.h"
#include "app/play/ui/menu/panel_controls.h"
#include "app/play/ui/menu/panel_style.h"
#include "chain/plan/anime4k_choice.h"
#include "chain/plan/model_choice.h"

namespace kirari::app::play {

namespace {

struct Variant {
  std::string_view model;
  std::string_view sharp;  // la variante Sharp1, ou le même modèle
  const char* name;
  const char* text;
};

struct EngineEntry {
  UpscaleEngine engine;
  const char* name;
  const char* description;
  std::array<Variant, 2> variants;  // de la plus légère à la plus fine
  int preferred;                    // celle que le moteur prend quand on le choisit
};

constexpr std::string_view kPerformance = kSpanCatalogue[1];
constexpr std::string_view kBalanced = kSpanCatalogue[0];
constexpr std::string_view kSharpPerformance = kSpanCatalogue[3];
constexpr std::string_view kSharpBalanced = kSpanCatalogue[2];

constexpr std::array<EngineEntry, 3> kEngines{{
    {UpscaleEngine::Anime4k,
     "Anime4K",
     "Small networks written as shaders: runs on any graphics card, even integrated. Quality impact: "
     "modest gain over plain scaling.",
     {{{kAnime4kFast, kAnime4kFast, "Fast", "Small networks: the lightest."},
       {kAnime4kQuality, kAnime4kQuality, "HQ",
        "Larger networks: cleaner lines, about four times the cost."}}},
     0},
    {UpscaleEngine::ArtCnn,
     "ArtCNN",
     "A light network for small graphics cards and integrated GPUs.",
     {{{kLightestSpanModel, kLightestSpanModel, "Light",
        "16 channels: about four times less work, for the "
        "weakest integrated GPUs."},
       {kLightSpanModel, kLightSpanModel, "Standard", "32 channels: finer detail. Recommended."}}},
     1},
    {UpscaleEngine::AnimeJaNai,
     "AnimeJaNai",
     "SPAN trained on anime: the finest lines, for dedicated graphics cards.",
     {{{kPerformance, kSharpPerformance, "Performance",
        "Firm, clean lines; keeps up on most dedicated cards."},
       {kBalanced, kSharpBalanced, "Balanced", "Finer detail, for strong graphics cards."}}},
     0},
}};

const EngineEntry& entry_of(UpscaleEngine engine) {
  return kEngines.at(static_cast<std::size_t>(engine));
}

std::string current_model(const PlaySettings& d, const SettingsChoices& choices) {
  return d.model.empty() ? choices.default_model : d.model;
}

bool present(std::string_view model, const SettingsChoices& choices) {
  return anime4k_size(model) || std::ranges::contains(choices.models, model);
}

// La variante d'un modèle dans son moteur, -1 hors catalogue.
int variant_of(const EngineEntry& entry, std::string_view model) {
  for (std::size_t i = 0; i < entry.variants.size(); ++i) {
    if (model == entry.variants[i].model || model == entry.variants[i].sharp) return static_cast<int>(i);
  }
  return -1;
}

void set_model(PlaySettings& d, const SettingsChoices& choices, std::string_view model) {
  d.model = model == choices.default_model ? std::string() : std::string(model);
}

// Le modèle que prend un moteur choisi dans la liste : celui par défaut s'il en est, sinon sa variante
// préférée, la saveur Sharp1 du modèle en cours gardée ; une variante absente cède à l'autre.
std::string_view pick(const EngineEntry& entry, const SettingsChoices& choices, bool sharp) {
  int at = variant_of(entry, choices.default_model);
  if (at < 0) at = entry.preferred;
  for (int i : {at, 1 - at}) {
    const Variant& v = entry.variants.at(static_cast<std::size_t>(i));
    const std::string_view model = sharp ? v.sharp : v.model;
    if (present(model, choices)) return model;
    if (present(v.model, choices)) return v.model;
  }
  return {};
}

}  // namespace

bool is_sharp(std::string_view model) {
  return model == kSharpPerformance || model == kSharpBalanced;
}

std::optional<UpscaleEngine> upscale_engine(std::string_view model) {
  for (const EngineEntry& entry : kEngines) {
    if (variant_of(entry, model) >= 0) return entry.engine;
  }
  return std::nullopt;
}

std::string_view upscale_engine_model(UpscaleEngine engine, int variant, bool sharp) {
  const Variant& v = entry_of(engine).variants.at(static_cast<std::size_t>(variant));
  return sharp ? v.sharp : v.model;
}

void upscale_combo(PlaySettings& d, const SettingsChoices& choices) {
  const std::string current = current_model(d, choices);
  const std::optional<UpscaleEngine> now = upscale_engine(current);
  // Sans unités matricielles, ArtCNN, que l'Auto prend (auto_config.h : Machine::matrices).
  const std::optional<UpscaleEngine> recommended =
      choices.slow_networks ? UpscaleEngine::ArtCnn : upscale_engine(choices.default_model);
  const auto text = [&](const EngineEntry& entry) {
    std::string shown = entry.name;
    if (entry.engine == recommended) shown += i18n::tr(" (recommended)");
    return shown;
  };
  // Sans unités matricielles, SPAN ne tient pas la lecture (auto_config.h : Machine::matrices) : la liste le
  // dit, sans le recommander, et il reste au choix pour qui veut l'essayer ou exporter.
  const auto slow = [&](UpscaleEngine engine) {
    return engine == UpscaleEngine::AnimeJaNai && choices.slow_networks;
  };
  const auto item = [&](const EngineEntry& entry) {
    return slow(entry.engine) ? std::string(entry.name) + i18n::tr(" (too slow here)") : text(entry);
  };
  std::string shown = now ? text(entry_of(*now)) : model_label(current);
  if (now && slow(*now)) shown = entry_of(*now).name;
  // Sans modèle (rien d'installé), l'agrandissement ne tourne pas : Désactivé, en attendant un moteur.
  if (!d.upscale || current.empty()) shown = i18n::tr("Off");
  if (panel::combo(i18n::tr("Upscaling"), shown.c_str(), false)) {
    if (panel::option(i18n::tr("Off"), !d.upscale)) d.upscale = false;
    for (const EngineEntry& entry : kEngines) {
      const std::string_view model = pick(entry, choices, is_sharp(current));
      if (model.empty()) continue;
      if (panel::option(item(entry).c_str(), d.upscale && now == entry.engine) &&
          !(d.upscale && now == entry.engine)) {
        d.upscale = true;
        set_model(d, choices, model);
      }
      panel::tip(entry.name, i18n::tr(entry.description));
    }
    ImGui::EndCombo();
  }
  std::array<panel::ChoiceLine, kEngines.size()> lines{};
  for (std::size_t i = 0; i < kEngines.size(); ++i)
    lines[i] = {.name = kEngines[i].name, .text = i18n::tr(kEngines[i].description)};
  panel::tip(i18n::tr("Upscaling"),
             std::string(i18n::tr(
                 "Redraws the video at twice its size: sharper lines and less blur on a big screen. Listed "
                 "from lightest to finest; it is the heaviest step, choose a lighter engine or variant first "
                 "if the video stutters.")) +
                 " " + advice_line(choices, model_advice),
             panel::Apply::Reload, {}, lines);
  if (d.upscale && now && slow(*now))
    panel::note(
        i18n::tr("AnimeJaNai is too slow for playback on this card, which has no matrix units; it remains "
                 "useful for export."));
}

void upscale_variant(PlaySettings& d, const SettingsChoices& choices) {
  const std::string current = current_model(d, choices);
  const std::optional<UpscaleEngine> engine = upscale_engine(current);
  // Hors catalogue, la ligne montre les variantes d'AnimeJaNai, grisées.
  const EngineEntry& entry = entry_of(engine.value_or(UpscaleEngine::AnimeJaNai));
  std::vector<int> shown;  // les variantes installées
  for (std::size_t i = 0; i < entry.variants.size(); ++i) {
    if (present(entry.variants[i].model, choices)) shown.push_back(static_cast<int>(i));
  }
  if (shown.empty()) shown = {0, 1};
  std::vector<const char*> names;
  names.reserve(shown.size());
  for (int i : shown) names.push_back(i18n::tr(entry.variants.at(static_cast<std::size_t>(i)).name));
  const int now = variant_of(entry, current);
  const int reference = static_cast<int>(std::ranges::find(shown, entry.preferred) - shown.begin());
  int chosen = static_cast<int>(std::ranges::find(shown, now) - shown.begin());
  // Hors catalogue, aucune variante n'est la sienne : la ligne grisée montre la préférée, sans gras.
  if (chosen >= static_cast<int>(shown.size())) chosen = reference;
  const bool usable = upscale_on(d, choices) && engine.has_value() && shown.size() > 1;
  ImGui::BeginDisabled(!usable);
  if (panel::segmented(i18n::tr("Variant"), chosen, reference, names) && usable)
    set_model(
        d, choices,
        upscale_engine_model(entry.engine, shown.at(static_cast<std::size_t>(chosen)), is_sharp(current)));
  ImGui::EndDisabled();
  std::vector<panel::ChoiceLine> lines;
  for (int i : shown) {
    const Variant& v = entry.variants.at(static_cast<std::size_t>(i));
    lines.push_back({.name = i18n::tr(v.name), .text = i18n::tr(v.text)});
  }
  const char* why = !upscale_on(d, choices) ? i18n::tr("upscaling is off")
                    : !engine               ? i18n::tr("a model chosen on the command line")
                                            : i18n::tr("only one variant is installed");
  panel::tip(i18n::tr("Variant"), i18n::tr("The lighter or finer version of the chosen engine."),
             panel::Apply::Reload, usable ? std::string_view() : std::string_view(why), lines);
}

void lines_choice(PlaySettings& d, const SettingsChoices& choices) {
  const std::string current = current_model(d, choices);
  const bool usable = upscale_on(d, choices) && upscale_engine(current) == UpscaleEngine::AnimeJaNai;
  // Le tracé du modèle par défaut (Sharp1 dans le paquet) est la référence : ni gras ni rétabli ailleurs.
  const int reference = is_sharp(choices.default_model) ? 1 : 0;
  ImGui::BeginDisabled(!usable);
  // Deux boutons plutôt qu'une case : les deux tracés sont des choix de goût, aucun n'est « désactivé ».
  const std::array<const char*, 2> names{i18n::tr("Standard"), i18n::tr("Sharper")};
  int chosen = is_sharp(current) ? 1 : 0;
  if (panel::segmented(i18n::tr("Lines"), chosen, reference, names) && usable) {
    const int variant = variant_of(entry_of(UpscaleEngine::AnimeJaNai), current);
    set_model(d, choices, upscale_engine_model(UpscaleEngine::AnimeJaNai, variant, chosen == 1));
    // Retenu aussi pour l'Auto, qui refait le modèle à chaque vidéo : le tracé choisi reste le sien.
    d.natural_lines = chosen == 0;
  }
  ImGui::EndDisabled();
  std::array<std::string, 2> texts{i18n::tr("AnimeJaNai as trained: natural lines."),
                                   i18n::tr("Crisper lines, a little harsher; a matter of taste.")};
  texts.at(static_cast<std::size_t>(reference)) += std::string(" ") + i18n::tr("Recommended.");
  const std::array<panel::ChoiceLine, 2> lines{{
      {.name = i18n::tr("Standard"), .text = texts[0]},
      {.name = i18n::tr("Sharper"), .text = texts[1]},
  }};
  panel::tip(i18n::tr("Lines"), i18n::tr("How AnimeJaNai draws lines."), panel::Apply::Reload,
             usable ? std::string_view() : std::string_view(i18n::tr("AnimeJaNai only")), lines);
}

bool upscale_on(const PlaySettings& d, const SettingsChoices& choices) {
  return d.upscale && !current_model(d, choices).empty();
}

}  // namespace kirari::app::play
