// The Video > Upscaling tab and the precision notch shared with interpolation (settings_chain_tabs.h); the
// Interpolation tab is in settings_motion_tab.cpp.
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
#include "chain/plan/source_fit.h"

namespace kirari::app::play {

using panel::note;
using panel::section;

// --- Working height and stabilisation ---

namespace {

struct HeightChoice {
  int lines;
  const char* label;
};
constexpr std::array<HeightChoice, 6> kHeights{{
    {0, "Source (no downscale)"},  // i18n key
    {1080, "1080p"},               // the Quality and Ultra levels, and the calibration, set it
    {900, "900p"},
    {720, "720p"},
    {540, "540p"},
    {480, "480p"},
}};

// The chain's output under the choice of working resolution: doubled by SPAN, or as it is, and the reduction
// done to stay within 4K (chain_work_size).
void output_notes(const PlaySettings& draft, const SettingsChoices& choices) {
  const PlaySettings d = fit_upscaling(draft, choices.source_hdr);
  const int work = chain_work_size(d, choices.source_width, choices.source_height).height;
  const bool doubles = span_runs(d, choices.source_height);
  note(doubles ? i18n::tr_format("Output: {} (×2).", resolution_text(work * 2))
               : i18n::tr_format("Output: {} (no upscaling).", resolution_text(work)));
  const int asked =
      d.work_height > 0 ? std::min(d.work_height, choices.source_height) : choices.source_height;
  if (doubles && work < asked)
    note(i18n::tr_format("Reduced to {} first, so the output stays within 4K.", resolution_text(work)));
}

// Temporal stabilisation (temporal_fix.h): before SPAN and interpolation, it applies even without them.
void stability_section(PlaySettings& d) {
  section(i18n::tr("Stability"));
  std::array<panel::Option<TemporalFix>, kTemporalFixCount> levels{};
  for (int i = 0; i < kTemporalFixCount; ++i) {
    const auto level = static_cast<TemporalFix>(i);
    // NOLINTNEXTLINE(bugprone-suspicious-stringview-data-usage): label returns a literal
    levels[static_cast<std::size_t>(i)] = {.value = level, .name = i18n::tr(label(level).data())};
  }
  panel::choice(
      i18n::tr("Strength"), d.temporal_fix, panel::defaults().temporal_fix,
      std::span<const panel::Option<TemporalFix>>(levels),
      {.title = i18n::tr("Temporal stabilization"),
       .body = i18n::tr(
           "Removes the shimmer from one frame to the next (fizzling lines, crawling textures, "
           "flickering grain) by comparing each frame with the three before and the three after. "
           "Upscaling and interpolation then work on a steady picture. Stronger also smooths very "
           "small movements, and Strong softens some lines: choose Normal if the drawing looks blurry in "
           "places. Speed at half size, which keeps the full detail, at 1080p on an RTX 4070 "
           "Ti: the whole stage takes about 12.6 ms per frame in playback with Vulkan (not measured "
           "with CUDA), of which the network alone 2.1 ms (1.7 ms with CUDA). In Auto, "
           "the calibrated profile stays followed; after turning it on or off, or changing its size, "
           "the Calibration box in Video > General says so, and Calibrate now measures again. "
           "Recommended: Normal with CUDA (an RTX card), otherwise Off."),
       .apply = panel::Apply::Reload});
  // The size it works at, just below: the same trade-off of cost against fineness as the level.
  const std::array<panel::Option<bool>, 2> sizes{{
      {false, i18n::tr("Half size"), i18n::tr("Works at half size and keeps the full detail. Recommended.")},
      {true, i18n::tr("Full size"),
       i18n::tr("Also steadies the finest grain and lines, for about four times the network's cost: the "
                "network alone takes about 6.2 ms per frame with CUDA and 7.3 ms with Vulkan at 1080p (RTX "
                "4070 Ti); the whole stage at this size is not measured. For a card with time to spare.")},
  }};
  panel::choice(
      i18n::tr("Size"), d.temporal_fix_full, panel::defaults().temporal_fix_full, std::span(sizes),
      {.title = i18n::tr("Stabilization size"),
       .body = i18n::tr("The size at which the stabilization works."),
       .apply = panel::Apply::Reload,
       .unavailable = panel::unless(d.temporal_fix != TemporalFix::Off, i18n::tr("stabilization is off"))});
}

// --- Precision ---

// The levels of our kernels this machine provides for this network: nothing when Balance is the only one. A
// level chosen in play.toml then no longer available reads as Balance: the chain takes it.
void precision_choice(PrecisionTier& tier, const TierSupport& support) {
  std::array<std::string, kPrecisionTierCount> names;
  std::array<panel::Option<PrecisionTier>, kPrecisionTierCount> tiers{};
  for (int i = 0; i < kPrecisionTierCount; ++i) {
    const auto at = static_cast<std::size_t>(i);
    const auto each = static_cast<PrecisionTier>(i);
    names[at] = i18n::tr_view(label(each));
    tiers[at] = {.value = each, .name = names[at].c_str(), .text = i18n::tr_view(precision_text(each))};
  }
  PrecisionTier chosen = support.effective(tier);
  if (panel::choice(
          i18n::tr("Precision"), chosen, panel::defaults().span_precision,
          std::span<const panel::Option<PrecisionTier>>(tiers),
          {.body = i18n::tr(
               "Quality sums in full precision (FP32) instead of FP16, with the same weights. Against "
               "the exact model, AnimeJaNai then gives 78 to 82 dB, instead of 74 to 78: no difference "
               "shows, the rounding of a 10-bit screen alone is worth 71 dB. Speed: about twice the "
               "time per frame on an RTX 30 or later, three times on an RTX 20 (1080p to 4K, measured "
               "on an L4 and a T4, the chips of the RTX 4070 Ti and of the RTX 2080). Recommended: "
               "Balance."),
           .apply = panel::Apply::Reload}))
    tier = chosen;
}

// The precision under Vulkan, with the names of NVIDIA's levels: Balance lets the engine's gate take FP16
// where the loss cannot be seen (fast_precision, gpu::kStrictPrecision); Quality keeps full precision, except
// for ArtCNN's activations, in FP16 at both (vulkan/backend/net/build.cpp: its FP32 form cannot follow a 24
// fps source, docs/engines.md).
void vulkan_precision(PlaySettings& d) {
  const std::string balance(i18n::tr_view(label(PrecisionTier::Balanced)));
  const std::string quality(i18n::tr_view(label(PrecisionTier::Quality)));
  const std::array<panel::Option<bool>, 2> levels{{
      {.value = true,
       .name = balance.c_str(),
       .text = i18n::tr("Reduced precision where the player finds no visible difference (60 dB or more "
                        "against the full computation), full precision elsewhere. The gain depends on the "
                        "card and the network; the log gives the loss and the gain of what was reduced. "
                        "ArtCNN is the exception: its intermediate values are always in FP16. "
                        "Recommended.")},
      {.value = false,
       .name = quality.c_str(),
       .text = i18n::tr("Full precision everywhere, except for ArtCNN's intermediate values, which stay in "
                        "FP16: in FP32 it takes 18.8 ms per 3 × 3 layer at 1080p (RTX 4070 Ti) and cannot "
                        "follow the video. Only if you see banding or artifacts.")},
  }};
  panel::choice(i18n::tr("Precision"), d.fast_precision, panel::defaults().fast_precision,
                std::span<const panel::Option<bool>>(levels),
                {.body = i18n::tr("How precisely the Vulkan engine computes the networks."),
                 .apply = panel::Apply::Restart});
}

// The height the chain works at, and what comes out of it.
void working_resolution(PlaySettings& d, const SettingsChoices& choices) {
  // The source without reduction, with its height when it is known: "1080p", not "4K", which the output only
  // reaches when upscaled by SPAN.
  const auto label_of = [&](const HeightChoice& choice) {
    if (choice.lines == 0 && choices.source_height > 0)
      return i18n::tr_format("Source, no downscale ({})", resolution_text(choices.source_height));
    return std::string(i18n::tr(choice.label));
  };
  // The height that applies: the upscaler's, or that of the chain without upscaling.
  const bool upscaling = upscale_on(d, choices);
  int& lines = upscaling ? d.work_height : d.work_height_off;
  const int usual = upscaling ? panel::defaults().work_height : panel::defaults().work_height_off;
  const int before = lines;
  const auto height = std::ranges::find(kHeights, lines, &HeightChoice::lines);
  const std::string height_label = height != kHeights.end() ? label_of(*height) : resolution_text(lines);
  if (panel::combo(i18n::tr("Resolution"), height_label.c_str(), lines != usual)) {
    for (const HeightChoice& choice : kHeights) {
      if (panel::option(label_of(choice).c_str(), choice.lines == before)) lines = choice.lines;
    }
    // A play.toml height outside the list stays visible and selected, instead of disappearing.
    if (height == kHeights.end()) panel::option(height_label.c_str(), true);
    ImGui::EndCombo();
  }
  panel::rename_row(i18n::tr("Working resolution"));
  panel::reset_on_right_click(lines, usual);
  // Without an upscaler installed, the menu shows Off: the height chosen under it makes it the setting.
  if (!upscaling && lines != before) d.upscale = false;
  panel::tip(
      i18n::tr("Working resolution"),
      upscaling
          ? std::string(
                i18n::tr("The size the upscaler works at, then doubles (720p gives 1440p). Higher keeps "
                         "more detail but asks much more of the card: lower it first if the video "
                         "stutters. Speed: 1080p costs about 2× 720p. Quality impact: modest.")) +
                " " + advice_line(card_advice(d, choices, panel::state().exporting), Advised::WorkHeight)
          : std::string(
                i18n::tr("Without upscaling, the video is shrunk to this size for the whole chain, then "
                         "enlarged by the display. For a card that does not hold stabilization or "
                         "interpolation at the size of the video. Speed: 1080p costs about 2× 720p. "
                         "Quality impact: the picture is less sharp. Recommended: Source.")),
      panel::Apply::Reload);
  if (choices.source_height > 0) output_notes(d, choices);
}

}  // namespace

// --- Upscaling tab ---

void image_tab(PlaySettings& d, const SettingsChoices& choices) {
  // What enlarges the picture on one side; on the other what steadies it before and finishes it after.
  if (!panel::begin_boxes(1.3F)) return;  // four engines side by side
  panel::next_box();
  section(i18n::tr("Upscaling"));
  // Disabled greys out what only applies to upscaling.
  upscale_choice(d, choices);
  upscale_variant(d, choices);
  lines_choice(d, choices);
  working_resolution(d, choices);
  panel::check(i18n::tr("Restore line art"), d.restore_lines, panel::defaults().restore_lines,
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
  stability_section(d);
  section(i18n::tr("Finishing"));
  panel::slider(
      i18n::tr("Sharpness"), d.sharpness, panel::defaults().sharpness, limits::kSharpness.lo,
      limits::kSharpness.hi, std::format("{} %", d.sharpness),
      {.body = i18n::tr("Makes lines crisper after upscaling, without halos. Too high makes the picture "
                        "look harsh. Speed: imperceptible cost. Recommended: 0 %, to taste.")},
      i18n::tr("Off##sharpness"), i18n::tr("Strong"));
  panel::slider(i18n::tr("Film grain"), d.grain, panel::defaults().grain, limits::kGrain.lo,
                limits::kGrain.hi, std::format("{} %", d.grain),
                {.body = i18n::tr(
                     "For AV1 sources that carry film grain: the grain is always removed before upscaling "
                     "and interpolation, then drawn again on the displayed picture at this strength. 0 %: no "
                     "grain; 100 %: the grain the encoder meant. Other sources are not affected. Speed: 144 "
                     "frames per second in motion instead of 158 without grain, 95th percentile from 6.3 to "
                     "12.2 ms (SPAN, stabilization, RIFE and grade, RTX 4070 Ti): the grain also makes the "
                     "grade run on every displayed frame. Recommended: 100 %.")},
                i18n::tr("None"), i18n::tr("As encoded"));
  panel::end_boxes();
}

void upscale_advanced(PlaySettings& d, const SettingsChoices& choices) {
  section(i18n::tr("Filter and precision"));
  const PlaySettings played = fit_upscaling(d, choices.source_hdr);
  const bool reduces =
      choices.source_height <= 0 ||
      chain_work_size(played, choices.source_width, choices.source_height).height < choices.source_height;
  // Each filter's name carries its badge ("Finest"…): strings kept for the duration of the call.
  std::array<std::string, kDownscaleCount> names;
  std::array<panel::Option<Downscale>, kDownscaleCount> filters{};
  for (int i = 0; i < kDownscaleCount; ++i) {
    const auto filter = static_cast<Downscale>(i);
    auto& name = names[static_cast<std::size_t>(i)];
    name = label(filter);
    if (const auto mark = badge_of(filter)) name += " · " + std::string(badge_text(*mark));
    filters[static_cast<std::size_t>(i)] = {.value = filter, .name = name.c_str()};
  }
  if (!panel::begin_grid("##filter")) return;
  panel::cell();
  panel::choice(
      i18n::tr("Downscaler"), d.downscale, panel::defaults().downscale,
      std::span<const panel::Option<Downscale>>(filters),
      {.body = i18n::tr("How the video is shrunk to the working resolution. Hermite keeps lines clean, "
                        "with no halos; Spline36 keeps a little more detail. Quality impact: minor. "
                        "Recommended: Hermite."),
       .unavailable = panel::unless(reduces, i18n::tr("the video is not shrunk"))},
      panel::Form::List);
  panel::cell();
  // A single Precision control: the notches of our kernels under NVIDIA, the FP16 gate under Vulkan.
  const bool vulkan = !choices.engine_in_use || *choices.engine_in_use == core::EngineId::Vulkan;
  if (vulkan) {
    vulkan_precision(d);
  } else if (choices.span_tiers.quality && !anime4k_size(d.model)) {
    ImGui::BeginDisabled(!upscale_on(d, choices));
    precision_choice(d.span_precision, choices.span_tiers);
    ImGui::EndDisabled();
  }
  panel::end_grid();
}

}  // namespace kirari::app::play
