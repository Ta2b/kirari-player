// The upscaling engine list, its variant and AnimeJaNai's lines (settings_upscale_engine.h).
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

struct EngineVariant {
  std::string_view model;
  std::string_view sharp;  // the Sharp1 variant, or the same model
  const char* name;
  const char* text;
};

struct EngineEntry {
  UpscaleEngine engine;
  const char* name;
  const char* description;
  std::array<EngineVariant, 2> variants;  // from the lightest to the finest
  int preferred;                          // the one the engine takes when it is chosen (preferred_variant)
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
       {kLightSpanModel, kLightSpanModel, "Standard", "32 channels: finer detail."}}},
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

// A model's variant within its engine, -1 outside the catalogue.
int variant_of(const EngineEntry& entry, std::string_view model) {
  for (std::size_t i = 0; i < entry.variants.size(); ++i) {
    if (model == entry.variants[i].model || model == entry.variants[i].sharp) return static_cast<int>(i);
  }
  return -1;
}

void set_model(PlaySettings& d, const SettingsChoices& choices, std::string_view model) {
  d.model = model == choices.default_model ? std::string() : std::string(model);
}

// Without matrix units, ArtCNN's is the lightest one, which the advice names and Auto plays (set_span): the
// Standard one is four times heavier.
int preferred_variant(const EngineEntry& entry, const SettingsChoices& choices) {
  return entry.engine == UpscaleEngine::ArtCnn && choices.slow_networks ? 0 : entry.preferred;
}

// The model an engine chosen in the list takes: the default one if there is one, otherwise its preferred
// variant, in the line style asked for (sharp); a missing variant gives way to the other one.
std::string_view pick(const EngineEntry& entry, const SettingsChoices& choices, bool sharp) {
  int at = variant_of(entry, choices.default_model);
  if (at < 0) at = preferred_variant(entry, choices);
  for (int i : {at, 1 - at}) {
    const EngineVariant& v = entry.variants.at(static_cast<std::size_t>(i));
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

std::string_view upscale_engine_pick(UpscaleEngine engine, const SettingsChoices& choices, bool sharp) {
  return pick(entry_of(engine), choices, sharp);
}

std::string_view upscale_engine_model(UpscaleEngine engine, int variant, bool sharp) {
  const EngineVariant& v = entry_of(engine).variants.at(static_cast<std::size_t>(variant));
  return sharp ? v.sharp : v.model;
}

std::string upscale_variant_text(UpscaleEngine engine, int variant, const SettingsChoices& choices) {
  const EngineEntry& entry = entry_of(engine);
  std::string text = i18n::tr(entry.variants.at(static_cast<std::size_t>(variant)).text);
  // Only ArtCNN: the variant of the other engines depends on the card's level, which the engine list advises.
  if (engine == UpscaleEngine::ArtCnn && variant == preferred_variant(entry, choices))
    text += std::string(" ") + i18n::tr("Recommended.");
  return text;
}

std::string upscale_engine_text(std::optional<UpscaleEngine> engine, const SettingsChoices& choices,
                                bool exporting) {
  const bool off = !exporting && card_advice(choices).tier == Tier::Economy;
  // Without matrix units, ArtCNN, which the Auto takes (auto_config.h: Machine::matrices).
  const std::optional<UpscaleEngine> best =
      choices.slow_networks ? UpscaleEngine::ArtCnn : upscale_engine(choices.default_model);
  std::string shown = engine ? entry_of(*engine).name : i18n::tr("Off");
  if (engine ? !off && engine == best : off) shown += i18n::tr(" (recommended)");
  return shown;
}

void upscale_combo(PlaySettings& d, const SettingsChoices& choices) {
  const std::string current = current_model(d, choices);
  const std::optional<UpscaleEngine> now = upscale_engine(current);
  const auto text = [&](std::optional<UpscaleEngine> engine) {
    return upscale_engine_text(engine, choices, panel::state().exporting);
  };
  // Without matrix units, SPAN does not keep up with playback (auto_config.h: Machine::matrices): the list
  // says so, without recommending it, and it stays available for whoever wants to try it or export.
  const auto slow = [&](UpscaleEngine engine) {
    return engine == UpscaleEngine::AnimeJaNai && choices.slow_networks;
  };
  const auto item = [&](const EngineEntry& entry) {
    return slow(entry.engine) ? std::string(entry.name) + i18n::tr(" (too slow here)") : text(entry.engine);
  };
  std::string shown = now ? text(now) : model_label(current);
  if (now && slow(*now)) shown = entry_of(*now).name;
  // Without a model (nothing installed), upscaling does not run: Off, until an engine is there.
  if (!d.upscale || current.empty()) shown = text(std::nullopt);
  if (panel::combo(i18n::tr("Upscaling"), shown.c_str(), false)) {
    if (panel::option(text(std::nullopt).c_str(), !d.upscale)) d.upscale = false;
    // The other engines have no line style: their model says nothing of it, the setting does.
    const bool sharp = now == UpscaleEngine::AnimeJaNai ? is_sharp(current) : !d.natural_lines;
    for (const EngineEntry& entry : kEngines) {
      const std::string_view model = pick(entry, choices, sharp);
      if (model.empty()) continue;
      if (panel::option(item(entry).c_str(), d.upscale && now == entry.engine) &&
          !(d.upscale && now == entry.engine)) {
        d.upscale = true;
        set_model(d, choices, model);
      }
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
  // Outside the catalogue, the row shows AnimeJaNai's variants, greyed.
  const EngineEntry& entry = entry_of(engine.value_or(UpscaleEngine::AnimeJaNai));
  std::vector<int> shown;  // the installed variants
  for (std::size_t i = 0; i < entry.variants.size(); ++i) {
    if (present(entry.variants[i].model, choices)) shown.push_back(static_cast<int>(i));
  }
  if (shown.empty()) shown = {0, 1};
  std::vector<const char*> names;
  names.reserve(shown.size());
  for (int i : shown) names.push_back(i18n::tr(entry.variants.at(static_cast<std::size_t>(i)).name));
  const int now = variant_of(entry, current);
  const int reference =
      static_cast<int>(std::ranges::find(shown, preferred_variant(entry, choices)) - shown.begin());
  int chosen = static_cast<int>(std::ranges::find(shown, now) - shown.begin());
  // Outside the catalogue, no variant is its own: the greyed row shows the preferred one, without bold.
  if (chosen >= static_cast<int>(shown.size())) chosen = reference;
  const bool usable = upscale_on(d, choices) && engine.has_value() && shown.size() > 1;
  ImGui::BeginDisabled(!usable);
  if (panel::segmented(i18n::tr("Variant"), chosen, reference, names) && usable)
    set_model(
        d, choices,
        upscale_engine_model(entry.engine, shown.at(static_cast<std::size_t>(chosen)), is_sharp(current)));
  ImGui::EndDisabled();
  std::vector<std::string> texts;
  texts.reserve(shown.size());
  std::vector<panel::ChoiceLine> lines;
  for (int i : shown) {
    texts.push_back(upscale_variant_text(entry.engine, i, choices));
    lines.push_back(
        {.name = i18n::tr(entry.variants.at(static_cast<std::size_t>(i)).name), .text = texts.back()});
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
  // The default model's line style (Sharp1 in the package) is the reference: neither bold nor reset
  // elsewhere.
  const int reference = is_sharp(choices.default_model) ? 1 : 0;
  ImGui::BeginDisabled(!usable);
  // Two buttons rather than a checkbox: both line styles are matters of taste, neither is "off".
  const std::array<const char*, 2> names{i18n::tr("Standard"), i18n::tr("Sharper")};
  int chosen = is_sharp(current) ? 1 : 0;
  if (panel::segmented(i18n::tr("Lines"), chosen, reference, names) && usable) {
    const int variant = variant_of(entry_of(UpscaleEngine::AnimeJaNai), current);
    set_model(d, choices, upscale_engine_model(UpscaleEngine::AnimeJaNai, variant, chosen == 1));
    // Kept for the Auto too, which remakes the model at each video: the chosen line style stays its own.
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
