// The upscaling engine list, its variant and AnimeJaNai's lines (settings_upscale_engine.h).
#include "app/play/ui/menu/settings_upscale_engine.h"

#include <algorithm>
#include <array>
#include <span>
#include <string>
#include <vector>

#include <imgui.h>

#include "app/play/i18n/i18n.h"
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

namespace {

// The engine the tooltip advises; nullopt: Off.
bool upscale_advised(std::optional<UpscaleEngine> engine, const SettingsChoices& choices,
                     const CardAdvice& card) {
  if (!engine) return !card.upscales;
  return card.upscales && engine == upscale_engine(card.model.empty() ? choices.default_model : card.model);
}

}  // namespace

std::string upscale_engine_text(std::optional<UpscaleEngine> engine, const SettingsChoices& choices,
                                const CardAdvice& card) {
  std::string shown = engine ? entry_of(*engine).name : i18n::tr("Off");
  if (upscale_advised(engine, choices, card)) shown += i18n::tr(" (recommended)");
  return shown;
}

void upscale_choice(PlaySettings& d, const SettingsChoices& choices) {
  const std::string current = current_model(d, choices);
  const std::optional<UpscaleEngine> now = upscale_engine(current);
  const CardAdvice card = card_advice(d, choices, panel::state().exporting);
  // Without matrix units, SPAN does not keep up with playback (auto_config.h: Machine::matrices): it stays
  // available for whoever wants to try it or export, and its text says so.
  const auto slow = [&](UpscaleEngine engine) {
    return engine == UpscaleEngine::AnimeJaNai && choices.slow_networks;
  };
  constexpr int kOff = -1;
  constexpr int kOther = static_cast<int>(kEngines.size());  // a model outside the catalogue
  std::array<std::string, kEngines.size() + 2> texts;
  std::array<panel::Option<int>, kEngines.size() + 2> engines{};
  std::size_t count = 0;
  const auto add = [&](int value, const char* name, std::string text, bool advised) {
    texts[count] = std::move(text);
    engines[count] = {.value = value, .name = name, .text = texts[count], .advised = advised};
    ++count;
  };
  add(kOff, i18n::tr("Off##engine"), "", upscale_advised(std::nullopt, choices, card));
  // The other engines have no line style: their model says nothing of it, the setting does.
  const bool sharp = now == UpscaleEngine::AnimeJaNai ? is_sharp(current) : !d.natural_lines;
  for (const EngineEntry& entry : kEngines) {
    // The one that applies is shown even when its file is missing.
    if (pick(entry, choices, sharp).empty() && !(d.upscale && now == entry.engine)) continue;
    std::string text = i18n::tr(entry.description);
    if (slow(entry.engine)) text += std::string(" ") + i18n::tr("Too slow for playback on this card.");
    add(static_cast<int>(entry.engine), entry.name, std::move(text),
        !slow(entry.engine) && upscale_advised(entry.engine, choices, card));
  }
  // Without a model (nothing installed), upscaling does not run: Off, until an engine is there.
  const std::string other = model_label(current);
  int chosen = kOff;
  if (d.upscale && !current.empty()) chosen = now ? static_cast<int>(*now) : kOther;
  if (chosen == kOther) add(kOther, other.c_str(), "", false);
  const int before = chosen;
  if (panel::choice(
          i18n::tr("Engine"), chosen, before, std::span<const panel::Option<int>>(engines.data(), count),
          {.title = i18n::tr("Upscaling"),
           .body = std::string(i18n::tr(
                       "Redraws the video at twice its size: sharper lines and less blur on a big screen. "
                       "From lightest to finest; it is the heaviest step, choose a lighter engine or variant "
                       "first if the video stutters.")) +
                   " " + advice_line(card, Advised::Model),
           .apply = panel::Apply::Reload})) {
    d.upscale = chosen != kOff;
    if (chosen >= 0 && chosen < kOther)
      set_model(d, choices, pick(kEngines.at(static_cast<std::size_t>(chosen)), choices, sharp));
  }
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
  std::vector<std::string> texts;
  texts.reserve(shown.size());  // the options keep views of them
  std::vector<panel::Option<int>> variants;
  for (int i : shown) {
    texts.push_back(upscale_variant_text(entry.engine, i, choices));
    variants.push_back({.value = i,
                        .name = i18n::tr(entry.variants.at(static_cast<std::size_t>(i)).name),
                        .text = texts.back()});
  }
  const int preferred = preferred_variant(entry, choices);
  const int reference = std::ranges::contains(shown, preferred) ? preferred : shown.front();
  // Outside the catalogue, no variant is its own: the greyed row shows the preferred one, without bold.
  const int now = variant_of(entry, current);
  int chosen = std::ranges::contains(shown, now) ? now : reference;
  const bool usable = upscale_on(d, choices) && engine.has_value() && shown.size() > 1;
  const char* why = !upscale_on(d, choices) ? i18n::tr("upscaling is off")
                    : !engine               ? i18n::tr("a model chosen on the command line")
                                            : i18n::tr("only one variant is installed");
  if (panel::choice(i18n::tr("Variant"), chosen, reference, std::span<const panel::Option<int>>(variants),
                    {.body = i18n::tr("The lighter or finer version of the chosen engine."),
                     .apply = panel::Apply::Reload,
                     .unavailable = panel::unless(usable, why)}))
    set_model(d, choices, upscale_engine_model(entry.engine, chosen, is_sharp(current)));
}

void lines_choice(PlaySettings& d, const SettingsChoices& choices) {
  const std::string current = current_model(d, choices);
  const bool usable = upscale_on(d, choices) && upscale_engine(current) == UpscaleEngine::AnimeJaNai;
  // The default model's line style (Sharp1 in the package) is the reference.
  const bool reference = is_sharp(choices.default_model);
  const auto text = [&](bool sharp, const char* what) {
    return sharp == reference ? std::string(what) + " " + i18n::tr("Recommended.") : std::string(what);
  };
  const std::string natural = text(false, i18n::tr("AnimeJaNai as trained: natural lines."));
  const std::string sharper = text(true, i18n::tr("Crisper lines, a little harsher; a matter of taste."));
  // Two choices rather than a checkbox: both line styles are matters of taste, neither is "off".
  const std::array<panel::Option<bool>, 2> styles{{
      {.value = false, .name = i18n::tr("Standard"), .text = natural},
      {.value = true, .name = i18n::tr("Sharper"), .text = sharper},
  }};
  bool sharp = is_sharp(current);
  if (!panel::choice(i18n::tr("Lines"), sharp, reference, std::span<const panel::Option<bool>>(styles),
                     {.body = i18n::tr("How AnimeJaNai draws lines."),
                      .apply = panel::Apply::Reload,
                      .unavailable = panel::unless(usable, i18n::tr("AnimeJaNai only"))}))
    return;
  const int variant = variant_of(entry_of(UpscaleEngine::AnimeJaNai), current);
  set_model(d, choices, upscale_engine_model(UpscaleEngine::AnimeJaNai, variant, sharp));
  // Kept for the Auto too, which remakes the model at each video: the chosen line style stays its own.
  d.natural_lines = !sharp;
}

bool upscale_on(const PlaySettings& d, const SettingsChoices& choices) {
  return d.upscale && !current_model(d, choices).empty();
}

}  // namespace kirari::app::play
