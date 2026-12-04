// L'onglet Vidéo > Agrandissement et le cran de précision partagé avec l'interpolation
// (settings_chain_tabs.h) ; l'onglet Interpolation est dans settings_motion_tab.cpp.
#include "app/play/ui/menu/settings_chain_tabs.h"

#include <algorithm>
#include <array>
#include <format>
#include <span>
#include <string>

#include <imgui.h>

#include "app/play/ui/menu/card_advice.h"
#include "app/play/ui/menu/panel_controls.h"
#include "app/play/ui/menu/panel_style.h"
#include "app/play/ui/menu/settings_upscale_engine.h"
#include "chain/plan/anime4k_choice.h"
#include "chain/plan/model_choice.h"

namespace kirari::app::play {

using panel::note;
using panel::section;

// --- Hauteur de travail et stabilisation ---

namespace {

// Les valeurs par défaut : un réglage qui s'en écarte s'écrit en gras (panel::check).
const PlaySettings kDefaults{};

struct HeightChoice {
  int lines;
  const char* label;
};
constexpr std::array<HeightChoice, 6> kHeights{{
    {0, "Source (no downscale)"},  // clé i18n
    {1080, "1080p"},               // les niveaux Qualité et Ultra, et la calibration, la posent (B23-03)
    {900, "900p"},
    {720, "720p"},
    {540, "540p"},
    {480, "480p"},
}};

// La sortie de la chaîne sous le choix de la résolution de travail : doublée par SPAN, ou telle quelle, et la
// réduction faite pour rester en 4K (chain_work_size).
void output_notes(const PlaySettings& d, const SettingsChoices& choices, int work) {
  const bool doubles = span_runs(d, choices.source_height);
  note(doubles ? i18n::tr_format("Output: {} (SPAN ×2).", resolution_text(work * 2))
               : i18n::tr_format("Output: {} (no upscaling).", resolution_text(work)));
  const int asked =
      d.work_height > 0 ? std::min(d.work_height, choices.source_height) : choices.source_height;
  if (doubles && work < asked)
    note(i18n::tr_format("Reduced to {} first, so the output stays within 4K.", resolution_text(work)));
}

// La stabilisation temporelle (temporal_fix.h) : avant SPAN et l'interpolation, elle vaut même sans eux.
void stability_section(PlaySettings& d) {
  section(i18n::tr("Stability"));
  std::array<panel::Option<TemporalFix>, kTemporalFixCount> levels{};
  for (int i = 0; i < kTemporalFixCount; ++i) {
    const auto level = static_cast<TemporalFix>(i);
    // NOLINTNEXTLINE(bugprone-suspicious-stringview-data-usage) : label rend un littéral
    levels[static_cast<std::size_t>(i)] = {.value = level, .name = i18n::tr(label(level).data())};
  }
  panel::choice(i18n::tr("Temporal stabilization"), d.temporal_fix, kDefaults.temporal_fix,
                std::span<const panel::Option<TemporalFix>>(levels),
                {.body = i18n::tr(
                     "Removes the shimmer from one frame to the next (fizzling lines, crawling textures, "
                     "flickering grain) by comparing each frame with the three before and the three after. "
                     "Upscaling and interpolation then work on a steady picture. Stronger also smooths very "
                     "small movements. Speed: about half the cost of upscaling, as it works at half size and "
                     "keeps the full detail; without TensorRT (Vulkan), it runs unfused and costs more. "
                     "Recommended: Off, or Normal on an RTX card."),
                 .apply = panel::Apply::Reload});
  // La taille où elle travaille, juste dessous : le même échange coût contre finesse que le niveau.
  const std::array<panel::Option<bool>, 2> sizes{{
      {false, i18n::tr("Half size"), i18n::tr("Works at half size and keeps the full detail. Recommended.")},
      {true, i18n::tr("Full size"),
       i18n::tr("Also steadies the finest grain and lines, for about four times the cost (about twice "
                "upscaling). Only for a high-end RTX card with interpolation low.")},
  }};
  panel::choice(
      i18n::tr("Stabilization size"), d.temporal_fix_full, kDefaults.temporal_fix_full, std::span(sizes),
      {.body = i18n::tr("The size at which the stabilization works."),
       .apply = panel::Apply::Reload,
       .unavailable = panel::unless(d.temporal_fix != TemporalFix::Off, i18n::tr("stabilization is off"))});
}

}  // namespace

// --- Cran de précision ---

// Le sélecteur de cran de précision : « Équilibre · FP16 », « Qualité · FP32 ». Il ne
// montre que les crans que ce poste rend pour ce réseau (Équilibre l'est toujours) et rien du tout quand
// Équilibre est le seul : un cran qui n'est pas une option n'apparaît pas, grisé ni « absent ». Un cran
// choisi dans play.toml puis devenu indisponible se lit « Équilibre » : la chaîne le prend.
bool precision_combo(const char* title, PrecisionTier& tier, const TierSupport& support) {
  if (!support.quality) return false;
  const auto text = [](PrecisionTier t) {
    return std::format("{} · {}", i18n::tr_view(label(t)), precision_text(t));
  };
  const std::string shown = text(support.effective(tier));
  bool changed = false;
  if (ImGui::BeginCombo(panel::left(title).c_str(), shown.c_str())) {
    for (int i = 0; i < kPrecisionTierCount; ++i) {
      const auto candidate = static_cast<PrecisionTier>(i);
      if (!support.has(candidate)) continue;
      if (ImGui::Selectable(text(candidate).c_str(), candidate == support.effective(tier)) &&
          candidate != tier) {
        tier = candidate;
        changed = true;
      }
    }
    ImGui::EndCombo();
  }
  panel::tip(title,
             i18n::tr("Quality sums in full precision (FP32) instead of FP16, with the same weights, so the "
                      "picture stays closest to the model. Speed: on an RTX 40 or 50 (our own kernels), "
                      "about 3 ms more per frame with AnimeJaNai Balanced and 0.3 ms with Performance "
                      "(1080p to 4K, RTX 4070 Ti), still faster than TensorRT FP16; elsewhere it needs an "
                      "FP32 version of the model, 2 to 3× slower. Quality impact: very slight. "
                      "Recommended: Quality if the card keeps up, otherwise Balanced."),
             panel::Apply::Reload);
  return changed;
}

// La précision sous Vulkan, dans la même liste que les crans de NVIDIA : Performance charge le SPAN INT8
// quand il est là (int8 : span_tiers, une option de vitesse sans porte de qualité) ; Équilibre laisse la
// porte du moteur prendre le FP16 là où la perte ne se voit pas (fast_precision, gpu::kStrictPrecision) ;
// Qualité garde la pleine précision partout. Rend vrai si le choix a changé.
bool vulkan_precision(PlaySettings& d, bool int8) {
  const std::string performance = std::format("{} · INT8", i18n::tr_view(label(PrecisionTier::Performance)));
  const std::string balanced =
      std::format("{} · {}", i18n::tr_view(label(PrecisionTier::Balanced)), i18n::tr("FP16 where invisible"));
  const std::string quality = std::format("{} · FP32", i18n::tr_view(label(PrecisionTier::Quality)));
  const bool on_int8 = int8 && d.span_precision == PrecisionTier::Performance;
  const std::string& shown = on_int8 ? performance : d.fast_precision ? balanced : quality;
  bool changed = false;
  bool open = false;
  {
    const panel::BoldIf bold(on_int8 || d.fast_precision != kDefaults.fast_precision);
    open = ImGui::BeginCombo(panel::left(i18n::tr("Precision")).c_str(), shown.c_str());
  }
  // Le choix d'une ligne : le cran de SPAN et la porte du moteur ensemble.
  const auto pick = [&](const std::string& text, bool selected, PrecisionTier tier, bool fast) {
    if (!ImGui::Selectable(text.c_str(), selected) || selected) return;
    d.span_precision = tier;
    d.fast_precision = fast;
    changed = true;
  };
  if (open) {
    if (int8) pick(performance, on_int8, PrecisionTier::Performance, true);
    pick(balanced, !on_int8 && d.fast_precision, PrecisionTier::Balanced, true);
    pick(quality, !on_int8 && !d.fast_precision, PrecisionTier::Balanced, false);
    ImGui::EndCombo();
  }
  // Le défaut des deux ensemble : Équilibre et la porte du moteur.
  if ((on_int8 || d.fast_precision != kDefaults.fast_precision) && ImGui::BeginPopupContextItem()) {
    if (ImGui::MenuItem(i18n::tr("Reset to default"))) {
      d.span_precision = PrecisionTier::Balanced;
      d.fast_precision = kDefaults.fast_precision;
      changed = true;
    }
    ImGui::EndPopup();
  }
  const std::array<panel::ChoiceLine, 3> lines{{
      {.name = performance,
       .text =
           i18n::tr("SPAN in INT8 on cards with fast integer math (GTX 10 and 16, Radeon RX 5000 and "
                    "6000 without matrix units, RDNA 4, RTX 20). A speed option: not measured, the picture "
                    "may lose fine detail. Only offered when the INT8 model is installed.")},
      {.name = balanced,
       .text = i18n::tr("Reduced precision where the player finds no visible difference, full precision "
                        "elsewhere. Up to about 2× faster; none with the current SPAN models. "
                        "Recommended.")},
      {.name = quality, .text = i18n::tr("Full precision everywhere. Only if you see banding or artifacts.")},
  }};
  const std::span<const panel::ChoiceLine> shown_lines =
      int8 ? std::span<const panel::ChoiceLine>(lines) : std::span<const panel::ChoiceLine>(lines).subspan(1);
  panel::tip(i18n::tr("Precision"), i18n::tr("How precisely the Vulkan engine computes the networks."),
             panel::Apply::Restart, {}, shown_lines);
  return changed;
}

// --- Onglet Agrandissement ---

void image_tab(PlaySettings& d, const SettingsChoices& choices) {
  // Les encadrés dans l'ordre de la chaîne : la réduction à la hauteur de travail, la stabilisation (avant
  // SPAN), l'agrandissement, puis la finition (netteté, grain) sur l'image affichée.
  if (!panel::begin_boxes()) return;
  panel::next_box();
  section(i18n::tr("Resolution"));
  // La source sans réduction, avec sa hauteur quand on la connaît : « 1080p », pas « 4K », que la sortie
  // n'atteint qu'agrandie par SPAN.
  const auto label_of = [&](const HeightChoice& choice) {
    if (choice.lines == 0 && choices.source_height > 0)
      return i18n::tr_format("Source, no downscale ({})", resolution_text(choices.source_height));
    return std::string(i18n::tr(choice.label));
  };
  const auto height = std::ranges::find(kHeights, d.work_height, &HeightChoice::lines);
  const std::string height_label =
      height != kHeights.end() ? label_of(*height) : resolution_text(d.work_height);
  if (panel::combo(i18n::tr("Working resolution"), height_label.c_str(),
                   d.work_height != kDefaults.work_height)) {
    for (const HeightChoice& choice : kHeights) {
      if (ImGui::Selectable(label_of(choice).c_str(), choice.lines == d.work_height))
        d.work_height = choice.lines;
    }
    // Une hauteur de play.toml hors de la liste reste visible et choisie, au lieu de disparaître (B23-03).
    if (height == kHeights.end()) ImGui::Selectable(height_label.c_str(), true);
    ImGui::EndCombo();
  }
  panel::reset_on_right_click(d.work_height, kDefaults.work_height);
  panel::tip(
      i18n::tr("Working resolution"),
      std::string(i18n::tr("The size the upscaler works at, then doubles (720p gives 1440p). Higher keeps "
                           "more detail but asks much more of the card: lower it first if the video "
                           "stutters. Speed: 1080p costs about 2× 720p. Quality impact: modest.")) +
          " " + advice_line(choices, work_height_advice),
      panel::Apply::Reload);
  // La taille que la chaîne joue vraiment (chain_work_size) : la hauteur choisie, ou moins pour rester en 4K.
  const int work = chain_work_size(d, choices.source_width, choices.source_height).height;
  if (choices.source_height > 0) output_notes(d, choices, work);
  panel::next_box();
  stability_section(d);
  panel::next_box();
  section(i18n::tr("Upscaling"));
  // Désactivé grise ce qui ne vaut que pour l'agrandissement.
  upscale_combo(d, choices);
  upscale_variant(d, choices);
  lines_choice(d, choices);
  panel::check(i18n::tr("Restore line art"), d.restore_lines, kDefaults.restore_lines,
               {.body = i18n::tr(
                    "Videos sharper than the working resolution (a 1080p video with 720p work) get cleaner, "
                    "firmer lines, redrawn by the upscaler. Off: such a video is shown as is, with its "
                    "grain and textures, and the card rests. Speed: about 2× less work than upscaling such "
                    "a video at full size. Quality impact: modest (cleaner lines, less grain). "
                    "Recommended: on."),
                .apply = panel::Apply::Reload,
                .unavailable = panel::unless(upscale_on(d, choices), i18n::tr("upscaling is off"))});
  if (d.upscale && anime4k_size(d.model))
    note(i18n::tr("Anime4K: SDR sources only; an HDR source is upscaled by the display."));
  panel::next_box();
  section(i18n::tr("Finishing"));
  panel::slider(
      i18n::tr("Sharpness"), d.sharpness, kDefaults.sharpness, limits::kSharpness.lo, limits::kSharpness.hi,
      std::format("{} %", d.sharpness),
      {.body = i18n::tr("Makes lines crisper after upscaling, without halos. Too high makes the picture "
                        "look harsh. Speed: imperceptible cost. Recommended: 0 %, to taste.")},
      i18n::tr("Off"), i18n::tr("Strong"));
  panel::slider(i18n::tr("Film grain"), d.grain, kDefaults.grain, limits::kGrain.lo, limits::kGrain.hi,
                std::format("{} %", d.grain),
                {.body = i18n::tr(
                     "For AV1 sources that carry film grain: the grain is always removed before upscaling "
                     "and interpolation, then drawn again on the displayed picture at this strength. 0 %: no "
                     "grain; 100 %: the grain the encoder meant. Other sources are not affected. Speed: low "
                     "cost. Recommended: 100 %.")},
                i18n::tr("None"), i18n::tr("As encoded"));
  panel::end_boxes();
}

void upscale_advanced(PlaySettings& d, const SettingsChoices& choices) {
  section(i18n::tr("Filter and precision"));
  const bool reduces =
      choices.source_height <= 0 ||
      chain_work_size(d, choices.source_width, choices.source_height).height < choices.source_height;
  // Le nom de chaque filtre porte sa pastille (« Le plus fin »…) : des chaînes gardées le temps de l'appel.
  std::array<std::string, kDownscaleCount> names;
  std::array<panel::Option<Downscale>, kDownscaleCount> filters{};
  for (int i = 0; i < kDownscaleCount; ++i) {
    const auto filter = static_cast<Downscale>(i);
    auto& name = names[static_cast<std::size_t>(i)];
    name = label(filter);
    if (const auto mark = badge_of(filter)) name += " · " + std::string(badge_text(*mark));
    filters[static_cast<std::size_t>(i)] = {.value = filter, .name = name.c_str()};
  }
  panel::choice(
      i18n::tr("Downscaler"), d.downscale, kDefaults.downscale,
      std::span<const panel::Option<Downscale>>(filters),
      {.body = i18n::tr("How the video is shrunk before upscaling. Hermite keeps lines clean, with no "
                        "halos; Spline36 keeps a little more detail. Quality impact: minor. "
                        "Recommended: Hermite."),
       .unavailable = panel::unless(reduces, i18n::tr("the video is not shrunk"))});
  // Une seule commande Précision : les crans de nos noyaux sous NVIDIA, la porte FP16 sous Vulkan.
  const bool vulkan = !choices.engine_in_use || *choices.engine_in_use == core::EngineId::Vulkan;
  if (vulkan) {
    vulkan_precision(d, choices.span_tiers.performance && !anime4k_size(d.model));
  } else if (choices.span_tiers.quality && !anime4k_size(d.model)) {
    ImGui::BeginDisabled(!upscale_on(d, choices));
    precision_combo(i18n::tr("Precision"), d.span_precision, choices.span_tiers);
    ImGui::EndDisabled();
  }
}

}  // namespace kirari::app::play
