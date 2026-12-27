// Output, colours and HDR of the settings menu (settings_color_tabs.h).
#include "app/play/ui/menu/settings_color_tabs.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <string>
#include <string_view>

#include <imgui.h>

#include "app/play/i18n/i18n.h"
#include "app/play/ui/menu/panel_controls.h"
#include "app/play/ui/menu/panel_style.h"
#include "render/grade_params.h"

namespace kirari::app::play {

using panel::note;
using panel::section;
using render::grade_limits::kAnimePercent;

// --- Video > General: output ---

void output_section(PlaySettings& d, const SettingsChoices& choices) {
  section(i18n::tr("Output"));
  const std::array<panel::Option<HdrMode>, 3> modes{{
      {HdrMode::Auto, i18n::tr("Auto"),
       i18n::tr("HDR when the system is in HDR and the display is bright enough (350 nits). Recommended.")},
      {HdrMode::On, i18n::tr("On"), i18n::tr("HDR whenever the system is in HDR.")},
      {HdrMode::Off, i18n::tr("Off"), i18n::tr("SDR, even on an HDR display.")},
  }};
  panel::choice(
      i18n::tr("HDR"), d.hdr_mode, panel::defaults().hdr_mode, std::span(modes),
      {.body = i18n::tr("The picture sent to the display. HDR needs HDR turned on in the system.")});
  note(choices.hdr_output ? i18n::tr("Now: HDR10.") : i18n::tr("Now: SDR."));
#if !defined(__APPLE__)
  std::string_view unavailable;
  if (!choices.hdr_switch) unavailable = i18n::tr("Needs KDE Plasma 6 or GNOME 48, on Wayland.");
  if (d.hdr_mode == HdrMode::Off) unavailable = i18n::tr("HDR is off above.");
  panel::check(
      i18n::tr("System HDR during playback"), d.system_hdr, panel::defaults().system_hdr,
      {.body = i18n::tr("Turns on HDR for the display of the window when a video starts, and puts it back as "
                        "it was when the video ends, when the window moves to another display, and at the "
                        "next start after a crash. Only that display changes. Recommended: on if the desktop "
                        "stays in SDR, off otherwise."),
       .unavailable = unavailable});
#endif
}

// Under KDE, the peak is in content nits: KWin displays them × SDR brightness / 203 (system_peak.cpp).
// Windows and the other desktops display a PQ picture as it is: content = screen, nothing to say.
const char* display_peak_tip(bool kde_session) {
  return kde_session
             ? i18n::tr(
                   "How bright the brightest lights get, in content nits: KDE shows them brighter (× its SDR "
                   "brightness / 203). Auto reads it from the display; set it by hand if highlights look "
                   "clipped or dull. Recommended: auto.")
             : i18n::tr(
                   "How bright the brightest lights get. Auto reads it from the display; set it by hand if "
                   "highlights look clipped or dull. Recommended: auto.");
}

// Why the settings of the anime grade do nothing; empty when it plays. A source already in HDR is not graded
// (source_fit.h): its colours stay those of the disc.
static std::string_view ungraded(const PlaySettings& d, bool source_hdr) {
  if (source_hdr) return i18n::tr("the source is already HDR");
  return panel::unless(d.grade, i18n::tr("the anime grade is off"));
}

// A slider in % of the anime grade (100 %: the method as tuned), which fades out the panel while it is held.
static void percent_slider(const char* label, int& value, int reference, const char* body,
                           std::string_view unavailable) {
  panel::slider(label, value, reference, kAnimePercent.lo, kAnimePercent.hi, std::format("{} %", value),
                {.body = body, .unavailable = unavailable});
}

static void colors_section(PlaySettings& d, bool source_hdr) {
  // The anime HDR method (guided, per shot) does the rendering, in HDR as in SDR. What remains are its three
  // doses and the deep blacks (the slider is their maximum, in a very bright episode); the LUT strength is in
  // Advanced (lut_section).
  section(i18n::tr("Colors"));
  panel::check(i18n::tr("Anime grade"), d.grade, panel::defaults().grade,
               {.body = i18n::tr(
                    "Denser colors, deeper blacks and brighter highlights, on an HDR display as on an SDR "
                    "one: the \"HDR colours\" of the wizard. Off, the video keeps its own colors. "
                    "Recommended: on."),
                .unavailable = source_hdr ? i18n::tr("the source is already HDR") : std::string_view()});
  const std::string_view reason = ungraded(d, source_hdr);
  ImGui::BeginDisabled(!reason.empty());
  render::GradeSettings& g = d.grade_values;
  // Two sliders per row, as in Dolphin.
  if (!panel::begin_grid("##couleurs")) {
    ImGui::EndDisabled();
    return;
  }
  panel::cell();
  percent_slider(i18n::tr("Saturation"), g.anime_saturation, panel::defaults().grade_values.anime_saturation,
                 i18n::tr("Color intensity. Recommended: 100 %."), reason);
  panel::cell();
  percent_slider(i18n::tr("Contrast"), g.anime_contrast, panel::defaults().grade_values.anime_contrast,
                 i18n::tr("Gap between dark and bright areas. Recommended: 100 %."), reason);
  panel::cell();
  {
    const panel::BoldIf bold(g.shadows != panel::defaults().grade_values.shadows);
    grade_slider(i18n::tr("Deep blacks"), g.shadows, render::grade_limits::kShadows);
  }
  panel::live_preview();
  panel::reset_on_right_click(g.shadows, panel::defaults().grade_values.shadows);
  panel::tip(i18n::tr("Deep blacks"),
             i18n::tr("Makes dark scenes deeper and richer, less so in episodes that are dark throughout. "
                      "Lower it if shadows lose detail. Recommended: 0.50."),
             panel::Apply::Live, reason);
  panel::end_grid();
  if (panel::button(i18n::tr("Defaults##couleurs"))) {
    const PlaySettings& defaults = panel::defaults();
    g.anime_saturation = defaults.grade_values.anime_saturation;
    g.anime_contrast = defaults.grade_values.anime_contrast;
    g.shadows = defaults.grade_values.shadows;
  }
  ImGui::EndDisabled();
  if (source_hdr)
    note(i18n::tr("Greyed out: the video is already HDR, it is shown without the anime grade."));
  else if (!d.grade)
    note(i18n::tr("Greyed out: the anime grade is off, the video keeps its own colors."));
}

// The flash limiter (docs/flash-limiter.md): outside the HDR area, it attenuates in SDR output as in HDR, on
// any source (render/flash_dim.h, before the grade).
static void flashes_section(PlaySettings& d) {
  section(i18n::tr("Flashes"));
  const PlaySettings& defaults = panel::defaults();
  panel::check(i18n::tr("Limit rapid flashes"), d.flash_guard, defaults.flash_guard,
               {.body = i18n::tr("Dims the whole picture during flashing that could trigger seizures "
                                 "(more than three flashes a second, red flashes, long flashing sequences), "
                                 "from just before it starts once the analysis ahead has reached that spot. "
                                 "Right after opening or a jump, it dims from the first flashes it sees and "
                                 "does not yet spot red flashes. SDR and HDR output. Recommended: on.")});
}

// The strength of the contrast and bright-light LUTs (0: the reference stack), in the Image tab's Advanced: a
// fine tuning of the look, touched after the colours.
static void lut_section(PlaySettings& d, bool source_hdr) {
  section(i18n::tr("LUT"));
  const std::string_view reason = ungraded(d, source_hdr);
  ImGui::BeginDisabled(!reason.empty());
  // One slider per row: in a half box, two side by side no longer had room for their value.
  // In bold away from the default, reset by a right click, like the other sliders.
  const PlaySettings& defaults = panel::defaults();
  {
    {
      const panel::BoldIf bold(d.look_contrast != defaults.look_contrast);
      const std::string contrast = panel::left(i18n::tr("LUT contrast"));
      panel::slider_int(contrast.c_str(), &d.look_contrast, -100, 100, std::to_string(d.look_contrast));
    }
    panel::live_preview();
    panel::reset_on_right_click(d.look_contrast, defaults.look_contrast);
    panel::tip(
        i18n::tr("LUT contrast"),
        i18n::tr(
            "More or less contrast than the reference look. Higher makes colors punchier; lower is softer "
            "and "
            "closer to the source. 0: the reference look; −100: removed; 100: doubled. Recommended: 0."),
        panel::Apply::Live, reason);
    {
      const panel::BoldIf bold(d.look_highlight != defaults.look_highlight);
      const std::string highlight = panel::left(i18n::tr("LUT highlights"));
      panel::slider_int(highlight.c_str(), &d.look_highlight, -100, 100, std::to_string(d.look_highlight));
    }
    panel::live_preview();
    panel::reset_on_right_click(d.look_highlight, defaults.look_highlight);
    panel::tip(
        i18n::tr("LUT highlights"),
        i18n::tr("How much lights, sparks and skies shine. Higher makes them brighter; lower stays closer to "
                 "the source. 0: the reference look; −100: removed; 100: doubled. Recommended: 0."),
        panel::Apply::Live, reason);
  }
  if (panel::button(i18n::tr("Defaults##lut"))) {
    d.look_contrast = defaults.look_contrast;
    d.look_highlight = defaults.look_highlight;
  }
  ImGui::EndDisabled();
}

// --- Grade slider ---

// A slider on a grade setting (double); true if it moved. The value comes back rounded to the hundredth and
// bounded: the slider's float at 0.8 is 0.800000012 as a double, above check_grade_settings's bound, and a
// value entered on the keyboard (Ctrl + click) can leave the range; either one would make the whole grade
// refused.
bool grade_slider(const char* label, double& value, core::Range<double> range) {
  auto shown = static_cast<float>(value);
  const std::string id = panel::left(label);
  if (!panel::slider_float(id.c_str(), &shown, static_cast<float>(range.lo), static_cast<float>(range.hi),
                           std::format("{:.2f}", i18n::LocalDecimal{value})))
    return false;
  value = std::clamp(std::round(static_cast<double>(shown) * 100.0) / 100.0, range.lo, range.hi);
  return true;
}

// --- Video > Image ---

// Video > Image: the colours and the flash limiter (SDR as HDR), then the screen's peak, the surface white
// and the bright lights, greyed in SDR output; in Advanced, the LUTs.

void image_page(PlaySettings& d, const SettingsChoices& choices) {
  colors_section(d, choices.source_hdr);
  flashes_section(d);
  panel::end_group();  // before the greyed HDR area: a box does not close in another area
  if (!choices.hdr_output)
    panel::wrapped(
        i18n::tr("The output is SDR: the HDR settings below apply when it is HDR (Video > General)."));
  ImGui::BeginDisabled(!choices.hdr_output);
  section(i18n::tr("Brightness"));
  // Two settings per row, as in Dolphin. The surface white and the bright lights are the anime grade's, and
  // greyed without it, the reason in the tooltip.
  if (panel::begin_grid("##luminosite")) {
    panel::cell();
    // A single slider: its left end, below the lowest adjustable peak, is "Auto", the peak the screen
    // announces.
    constexpr int kAutoNotch = limits::kTrueHdrPeak.lo - 100;
    int peak = d.true_hdr_peak == 0 ? kAutoNotch : d.true_hdr_peak;
    const std::string peak_id = panel::left(i18n::tr("Display peak"));
    {
      const panel::BoldIf bold(d.true_hdr_peak != 0);
      const std::string automatic = i18n::tr_format("Auto ({} nits)", choices.auto_peak);
      if (panel::slider_int(peak_id.c_str(), &peak, kAutoNotch, limits::kTrueHdrPeak.hi,
                            d.true_hdr_peak == 0 ? automatic : i18n::tr_format("{} nits", d.true_hdr_peak),
                            ImGuiSliderFlags_AlwaysClamp, automatic))
        d.true_hdr_peak = peak < limits::kTrueHdrPeak.lo ? 0 : peak;
    }
    panel::live_preview();
    panel::reset_on_right_click(d.true_hdr_peak, 0);
    panel::tip(i18n::tr("Display peak"), display_peak_tip(choices.kde_session));
    panel::slider_ends(i18n::tr("Auto"), i18n::tr("Bright"));
    const std::string_view reason = ungraded(d, choices.source_hdr);
    const PlaySettings& defaults = panel::defaults();
    ImGui::BeginDisabled(!reason.empty());
    panel::cell();
    int white = d.white_level;
    const std::string white_id = panel::left(i18n::tr("Surface white"));
    {
      const panel::BoldIf bold(white != defaults.white_level);
      if (panel::slider_int(white_id.c_str(), &white, kWhiteLevel.lo, kWhiteLevel.hi,
                            std::format("{} %", white)))
        d.white_level = white;
    }
    panel::live_preview();
    panel::reset_on_right_click(d.white_level, defaults.white_level);
    panel::tip(i18n::tr("Surface white"),
               i18n::tr("How bright white surfaces and skin are, in % of the display peak. The purest "
                        "whites, those of lights, go up to half more. 40 % keeps colours dense. Higher is "
                        "brighter but paler, and the brightest highlights clip at the peak. Lower makes the "
                        "picture calmer, and spares OLED panels that dim large bright areas, but never goes "
                        "below SDR white. Recommended: 40 %."),
               panel::Apply::Live, reason);
    panel::slider_ends(i18n::tr("Calm"), i18n::tr("Bright"));
    ImGui::EndDisabled();
    panel::cell();
    panel::check(
        i18n::tr("Bright lights (experimental)"), d.grade_values.emitters, defaults.grade_values.emitters,
        {.body = i18n::tr("Makes lights, sparks and magic shine above the picture's white, up to the "
                          "display peak. Experimental: skin and white areas are still often mistaken for "
                          "lights and brightened. Recommended: off."),
         .unavailable = reason});
    panel::end_grid();
    if (panel::button(i18n::tr("Defaults##hdr"))) {
      d.true_hdr_peak = defaults.true_hdr_peak;
      d.white_level = defaults.white_level;
      d.grade_values.emitters = defaults.grade_values.emitters;
    }
  }
  panel::end_group();  // the box closes in the greyed area
  ImGui::EndDisabled();

  panel::advanced_header();
  if (panel::begin_boxes()) {
    panel::next_box();
    lut_section(d, choices.source_hdr);
    panel::end_boxes();
  }
}

}  // namespace kirari::app::play
