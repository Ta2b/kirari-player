// Sortie, couleurs et HDR du menu des paramètres (settings_color_tabs.h).
#include "app/play/ui/menu/settings_color_tabs.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <string>

#include <imgui.h>

#include "app/play/i18n/i18n.h"
#include "app/play/ui/menu/panel_controls.h"
#include "app/play/ui/menu/panel_style.h"
#include "render/grade_params.h"

namespace kirari::app::play {

using panel::note;
using panel::section;
using render::grade_limits::kAnimePercent;

namespace {
// Les valeurs par défaut du grade : un curseur qui s'en écarte s'écrit en gras.
const render::GradeSettings kGradeDefaults = PlaySettings{}.grade_values;
}  // namespace

// --- Vidéo > Général : sortie ---

void output_section(PlaySettings& d, const SettingsChoices& choices) {
  section(i18n::tr("Output"));
  const std::array<panel::Option<HdrMode>, 3> modes{{
      {HdrMode::Auto, i18n::tr("Auto"),
       i18n::tr("HDR when the system is in HDR and the display is bright enough (350 nits). Recommended.")},
      {HdrMode::On, i18n::tr("On"), i18n::tr("HDR whenever the system is in HDR.")},
      {HdrMode::Off, i18n::tr("Off"), i18n::tr("SDR, even on an HDR display.")},
  }};
  panel::choice(
      i18n::tr("HDR"), d.hdr_mode, PlaySettings{}.hdr_mode, std::span(modes),
      {.body = i18n::tr("The picture sent to the display. HDR needs HDR turned on in the system.")});
  note(choices.hdr_output ? i18n::tr("Now: HDR10.") : i18n::tr("Now: SDR."));
#if defined(_WIN32)
  panel::check(
      i18n::tr("Turn on the system's HDR during playback"), d.system_hdr, PlaySettings{}.system_hdr,
      {.body = i18n::tr("Turns on HDR for the display of the window when a video starts, and puts it back as "
                        "it was when the video ends, when the window moves to another display, and at the "
                        "next start after a crash. Only that display changes. Recommended: on if the desktop "
                        "stays in SDR, off otherwise."),
       .unavailable = d.hdr_mode == HdrMode::Off ? i18n::tr("HDR is off above.") : std::string_view()});
#endif
}

// Un curseur en % du grade anime (100 % : la méthode telle que réglée), qui efface le panneau tant qu'il est
// tenu.
void percent_slider(const char* label, int& value, int reference, const char* body) {
  panel::slider(label, value, reference, kAnimePercent.lo, kAnimePercent.hi, std::format("{} %", value),
                {.body = body});
}

static void colors_section(PlaySettings& d, bool source_hdr) {
  // Tri de l'ADR 0012 : la méthode HDR anime (guidée, par plan) fait le rendu, en HDR comme en SDR. Restent
  // ses trois dosages et les noirs profonds (le curseur est leur maximum, dans un épisode très clair :
  // A38-16) ; l'intensité des LUT est dans l'Avancé (lut_section).
  section(i18n::tr("Colors"));
  // Une source déjà HDR n'est pas gradée (source_fit.h) : ses couleurs restent celles du disque.
  ImGui::BeginDisabled(source_hdr);
  render::GradeSettings& g = d.grade_values;
  // Deux curseurs par ligne, comme chez Dolphin.
  if (!panel::begin_grid("##couleurs")) {
    ImGui::EndDisabled();
    return;
  }
  panel::cell();
  percent_slider(i18n::tr("Saturation"), g.anime_saturation, kGradeDefaults.anime_saturation,
                 i18n::tr("Color intensity. Recommended: 100 %."));
  panel::cell();
  percent_slider(i18n::tr("Contrast"), g.anime_contrast, kGradeDefaults.anime_contrast,
                 i18n::tr("Gap between dark and bright areas. Recommended: 100 %."));
  panel::cell();
  percent_slider(i18n::tr("Highlights"), g.anime_highlights, kGradeDefaults.anime_highlights,
                 i18n::tr("Brightness of lights and glints. Recommended: 100 %."));
  panel::cell();
  grade_slider(i18n::tr("Deep blacks"), g.shadows, render::grade_limits::kShadows);
  panel::live_preview();
  panel::tip(i18n::tr("Deep blacks"),
             i18n::tr("Makes dark scenes deeper and richer, less so in episodes that are dark throughout. "
                      "Lower it if shadows lose detail. Recommended: 0.50."));
  panel::end_grid();
  if (ImGui::Button(i18n::tr("Defaults##couleurs"))) {
    const PlaySettings defaults;
    g.anime_saturation = defaults.grade_values.anime_saturation;
    g.anime_contrast = defaults.grade_values.anime_contrast;
    g.anime_highlights = defaults.grade_values.anime_highlights;
    g.shadows = defaults.grade_values.shadows;
  }
  ImGui::EndDisabled();
  if (source_hdr)
    note(i18n::tr("Greyed out: the video is already HDR, it is shown without the anime grade."));
}

// L'intensité des LUT de contraste et d'éclats (0 : la pile de référence), dans l'Avancé de l'onglet Image :
// un réglage fin du look, qu'on touche après les couleurs.
static void lut_section(PlaySettings& d, bool source_hdr) {
  section(i18n::tr("LUT"));
  ImGui::BeginDisabled(source_hdr);
  // Un curseur par ligne : dans un demi-encadré, deux côte à côte n'avaient plus la place de leur valeur.
  {
    const std::string contrast = panel::left(i18n::tr("LUT contrast"));
    panel::slider_int(contrast.c_str(), &d.look_contrast, -100, 100, std::to_string(d.look_contrast));
    panel::live_preview();
    panel::tip(
        i18n::tr("LUT contrast"),
        i18n::tr(
            "More or less contrast than the reference look. Higher makes colors punchier; lower is softer "
            "and "
            "closer to the source. 0: the reference look; −100: removed; 100: doubled. Recommended: 0."));
    const std::string highlight = panel::left(i18n::tr("LUT highlights"));
    panel::slider_int(highlight.c_str(), &d.look_highlight, -100, 100, std::to_string(d.look_highlight));
    panel::live_preview();
    panel::tip(
        i18n::tr("LUT highlights"),
        i18n::tr("How much lights, sparks and skies shine. Higher makes them brighter; lower stays closer to "
                 "the source. 0: the reference look; −100: removed; 100: doubled. Recommended: 0."));
  }
  if (ImGui::Button(i18n::tr("Defaults##lut"))) {
    const PlaySettings defaults;
    d.look_contrast = defaults.look_contrast;
    d.look_highlight = defaults.look_highlight;
  }
  ImGui::EndDisabled();
}

// --- Curseur du grade ---

// Un curseur sur un réglage du grade (double) ; true s'il a bougé. La valeur revient arrondie au
// centième et bornée : le float du curseur à 0,8 vaut 0,800000012 en double, au-dessus de la borne
// de check_grade_settings, et une valeur saisie au clavier (Ctrl + clic) peut sortir de la plage ;
// l'une comme l'autre ferait refuser tout le grade.
bool grade_slider(const char* label, double& value, core::Range<double> range) {
  auto shown = static_cast<float>(value);
  const std::string id = panel::left(label);
  if (!panel::slider_float(id.c_str(), &shown, static_cast<float>(range.lo), static_cast<float>(range.hi),
                           std::format("{:.2f}", i18n::LocalDecimal{value})))
    return false;
  value = std::clamp(std::round(static_cast<double>(shown) * 100.0) / 100.0, range.lo, range.hi);
  return true;
}

// --- Vidéo > Image ---

// Vidéo > Image : les couleurs (SDR comme HDR), puis le pic de l'écran, le blanc des surfaces et le limiteur
// de flashs, grisés en sortie SDR ; en avancé, les LUT et ce qui touche au calcul du grade.
static void grade_section(PlaySettings& d, const SettingsChoices& choices);

void image_page(PlaySettings& d, const SettingsChoices& choices) {
  colors_section(d, choices.source_hdr);
  panel::end_group();  // avant la zone grisée du HDR : un encadré ne se ferme pas dans une autre zone
  if (!choices.hdr_output)
    panel::wrapped(
        i18n::tr("The output is SDR: the HDR settings below apply when it is HDR (Video > General)."));
  ImGui::BeginDisabled(!choices.hdr_output);
  section(i18n::tr("Brightness"));
  // Deux réglages par ligne, comme chez Dolphin. Le blanc des surfaces et le limiteur de flashs sont ceux
  // du grade anime : grisés sur une source déjà HDR, qu'il ne retouche pas.
  if (panel::begin_grid("##luminosite")) {
    panel::cell();
    // Un seul curseur : son bout gauche, sous le plus bas des pics réglables, est « Auto », la crête que
    // l'écran annonce.
    constexpr int kAutoNotch = limits::kTrueHdrPeak.lo - 100;
    int peak = d.true_hdr_peak == 0 ? kAutoNotch : d.true_hdr_peak;
    const std::string peak_id = panel::left(i18n::tr("Display peak"));
    {
      const panel::BoldIf bold(d.true_hdr_peak != 0);
      if (panel::slider_int(peak_id.c_str(), &peak, kAutoNotch, limits::kTrueHdrPeak.hi,
                            d.true_hdr_peak == 0 ? i18n::tr_format("Auto ({} nits)", choices.auto_peak)
                                                 : i18n::tr_format("{} nits", d.true_hdr_peak)))
        d.true_hdr_peak = peak < limits::kTrueHdrPeak.lo ? 0 : peak;
    }
    panel::live_preview();
    panel::reset_on_right_click(d.true_hdr_peak, 0);
#if defined(__linux__)
    // Sous KDE, le pic est en nits du contenu : KWin les affiche × luminosité SDR / 203 (system_peak.cpp).
    // Windows affiche le PQ d'une application tel quel : contenu = écran, rien à dire.
    const char* peak_text = i18n::tr(
        "How bright the brightest lights get, in content nits: KDE shows them brighter (× its SDR "
        "brightness / 203). Auto reads it from the display; set it by hand if highlights look "
        "clipped or dull. Recommended: auto.");
#else
    const char* peak_text = i18n::tr(
        "How bright the brightest lights get. Auto reads it from the display; set it by hand if "
        "highlights look clipped or dull. Recommended: auto.");
#endif
    panel::tip(i18n::tr("Display peak"), peak_text);
    panel::slider_ends(i18n::tr("Auto"), i18n::tr("Bright"));
    // Grisés sur une source HDR, la raison dans l'infobulle.
    const std::string_view source_hdr =
        choices.source_hdr ? std::string_view(i18n::tr("the source is already HDR")) : std::string_view();
    const PlaySettings defaults;
    ImGui::BeginDisabled(choices.source_hdr);
    panel::cell();
    // Même forme que le pic : le bout gauche, sous 30 %, est « Auto », deux fois le blanc SDR du système.
    constexpr int kWhiteAutoNotch = kSurfaceWhite.lo - 10;
    int white = d.surface_white == 0 ? kWhiteAutoNotch : d.surface_white;
    const std::string white_id = panel::left(i18n::tr("Surface white"));
    {
      const panel::BoldIf bold(d.surface_white != defaults.surface_white);
      if (panel::slider_int(
              white_id.c_str(), &white, kWhiteAutoNotch, kSurfaceWhite.hi,
              d.surface_white == 0 ? std::string(i18n::tr("Auto")) : std::format("{} %", d.surface_white)))
        d.surface_white = white < kSurfaceWhite.lo ? 0 : white;
    }
    panel::live_preview();
    panel::reset_on_right_click(d.surface_white, defaults.surface_white);
    panel::tip(
        i18n::tr("Surface white"),
        i18n::tr("How bright walls and skin are. Auto puts them one stop above the system's SDR white, "
                 "so they follow the desktop. Lower makes the picture calmer and lets lights stand out "
                 "more; they still reach the peak. Recommended: auto."),
        panel::Apply::Live, source_hdr);
    panel::slider_ends(i18n::tr("Auto"), i18n::tr("Bright"));
    ImGui::EndDisabled();
    panel::cell();
    panel::check(i18n::tr("Limit rapid flashes"), d.flash_guard, defaults.flash_guard,
                 {.body = i18n::tr("Dims bursts of more than three flashes a second for one second, for "
                                   "photosensitive viewers. Recommended: on."),
                  .unavailable = source_hdr});
    panel::end_grid();
  }
  panel::end_group();  // l'encadré se ferme dans la zone grisée
  ImGui::EndDisabled();

  panel::advanced_header();
  if (panel::begin_boxes()) {
    panel::next_box();
    lut_section(d, choices.source_hdr);
    panel::next_box();
    grade_section(d, choices);
    panel::end_boxes();
  }
}

// Ce qui touche au calcul du grade, et le retour aux valeurs par défaut de l'onglet.
static void grade_section(PlaySettings& d, const SettingsChoices& choices) {
  section(i18n::tr("Grade"));
  // Rien du grade ne tourne sur une source déjà HDR. Le grade avant le warp et le look en une table n'ont
  // pas de case : toujours pris là où ils s'appliquent (source_grade.h, look_table.h).
  const std::string_view source_hdr =
      choices.source_hdr ? std::string_view(i18n::tr("the source is already HDR")) : std::string_view();
  const PlaySettings defaults;
  // Une case par ligne (deux côte à côte coupaient la seconde en français) ; l'éclat, activé, d'abord.
  panel::check(
      i18n::tr("Enhance local glows"), d.experimental.effect_glow, defaults.experimental.effect_glow,
      {.body = i18n::tr(
           "Lets glows that stand out from their surroundings (magic, lamps, screens) shine above the "
           "surfaces instead of being held at their level. Applies to playback and export. Speed: "
           "negligible cost. Recommended: on."),
       .apply = panel::Apply::Reload,
       .unavailable = source_hdr});
  panel::check(i18n::tr("Skin from faces (test)"), d.face_skin, defaults.face_skin,
               {.body = i18n::tr(
                    "Warm lamps in scenes with faces light up again, instead of being toned down like skin. "
                    "A trial: some faces can be missed. Quality impact: minor gain, not yet judged. "
                    "Recommended: off."),
                .apply = panel::Apply::Reload,
                .unavailable = source_hdr});
  if (ImGui::Button(i18n::tr("Defaults##hdr"))) {
    d.true_hdr_peak = defaults.true_hdr_peak;
    d.surface_white = defaults.surface_white;
    d.flash_guard = defaults.flash_guard;
    d.face_skin = defaults.face_skin;
    d.experimental.effect_glow = defaults.experimental.effect_glow;
  }
}

}  // namespace kirari::app::play
