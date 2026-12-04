// Les onglets Général > Application, Général > À l'écran et Vidéo > Général (settings_pages.h).
#include "app/play/ui/menu/settings_pages.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>

#include <imgui.h>

#include "app/play/i18n/i18n.h"
#include "app/play/session/tracks.h"
#include "app/play/ui/chain_labels.h"
#include "app/play/ui/menu/panel_controls.h"
#include "app/play/ui/menu/panel_style.h"
#include "app/play/ui/menu/settings_color_tabs.h"
#include "app/play/ui/menu/settings_engines.h"
#include "chain/plan/auto_config.h"
#include "render/grade_params.h"

namespace kirari::app::play {

using panel::kWarn;
using panel::note;
using panel::section;

// --- Encadrés de Vidéo > Général ---

namespace {

// Les valeurs par défaut : un réglage qui s'en écarte s'écrit en gras (panel::check).
const PlaySettings kDefaults{};

// Vidéo > Général : le niveau, d'Économe à Ultra, refait la chaîne (réduction, SPAN, interpolation) pour
// cette machine, cet écran et cette vidéo (auto_config.h : apply_preset). Auto prend le niveau de la
// machine ; un réglage fait à la main ailleurs passe en Personnalisé, montré seulement quand il est en cours.
void preset_section(PlaySettings& d, const SettingsChoices& choices) {
  section(i18n::tr("Preset"));
  const auto detected = static_cast<Tier>(std::clamp(choices.machine_tier, 0, kTierCount - 1));
  // Le préréglage qui porte le niveau de la machine : le nom qu'Auto affiche entre parenthèses.
  constexpr std::array<Preset, kTierCount> kByTier{Preset::Economy, Preset::Fast, Preset::Normal,
                                                   Preset::Quality, Preset::Ultra};
  const auto text = [&](Preset preset) {
    if (preset != Preset::Auto) return std::string(label(preset));
    if (choices.calibrated) return std::string(i18n::tr("Auto (calibrated)"));
    return i18n::tr_format("Auto ({})", label(kByTier[static_cast<std::size_t>(detected)]));
  };
  if (panel::combo(i18n::tr("Quality preset"), text(d.preset).c_str(), d.preset != kDefaults.preset)) {
    for (int i = 0; i < kPresetCount; ++i) {
      const auto preset = static_cast<Preset>(i);
      if (preset == Preset::Custom && d.preset != Preset::Custom) continue;
      if (ImGui::Selectable(text(preset).c_str(), preset == d.preset) && preset != d.preset &&
          preset != Preset::Custom) {
        PlaySettings next = d;
        next.preset = preset;
        d = with_chain(next, apply_preset(next,
                                          Machine{.tier = detected,
                                                  .display_height = choices.display_height,
                                                  .display_hz = choices.display_hz,
                                                  .explored_work_height = choices.explored_work_height,
                                                  .explored_rife_model = choices.explored_rife_model,
                                                  .calibrated = choices.calibrated,
                                                  .display_width = choices.display_width},
                                          core::SourceInfo{.width = choices.source_width,
                                                           .height = choices.source_height,
                                                           .fps = choices.source_fps}));
      }
    }
    ImGui::EndCombo();
  }
  panel::tip(
      i18n::tr("Quality preset"),
      i18n::tr("Sets upscaling and interpolation together, from Economy (light) to Ultra. Auto picks the "
               "level of this machine. Changing a setting by hand switches to Custom. Recommended: "
               "Auto."),
      panel::Apply::Reload);
}

}  // namespace

// --- Général ---

void application_page(PlaySettings& d, const SettingsChoices& choices, UpdateNote& updates,
                      SystemNote& system, std::vector<Input>& actions) {
  // Des encadrés deux par deux, comme les onglets de Dolphin : chaque section ouvre la case suivante.
  if (!panel::begin_boxes()) return;
  panel::next_box();
  language_section(d);
  panel::next_box();
  section(i18n::tr("Playback"));
  panel::check(
      i18n::tr("Autoplay next episode"), d.autoplay_next, kDefaults.autoplay_next,
      {.body = i18n::tr("Plays the next file of the folder at the end. N: next, Shift+N: previous, O: "
                        "skip credits. Recommended: on.")});
  panel::check(i18n::tr("Offer to skip the opening and ending"), d.skip_button, kDefaults.skip_button,
               {.body = i18n::tr(
                    "During an opening or an ending, a button offers to skip it, like Netflix. The player "
                    "finds them from the chapters, or else by comparing the episode with its neighbour in "
                    "the folder, in the background and without the Internet. Enter presses the button; O "
                    "skips at any time. Recommended: on.")});
  if (!choices.themes_note.empty()) note(choices.themes_note);
  panel::next_box();
  updates_page(d, choices.place, updates);
  panel::next_box();
  default_player_page(choices.place, system, choices.default_player_is_kirari);
  panel::next_box();
  section(i18n::tr("This machine"));
  panel::wrapped(choices.gpu_name.empty() ? i18n::tr("Unknown graphics card") : choices.gpu_name.c_str());
  if (choices.display_hz > 0.0) note(i18n::tr_format("Display {:.0f} Hz", choices.display_hz));
  if (ImGui::Button(i18n::tr("Run the wizard again"))) actions.emplace_back(OpenWizard{});
  panel::tip(i18n::tr("Run the wizard again"), i18n::tr("Nothing changes until \"Start\"."));
  panel::next_box();
  report_problem_section(choices.place, choices.gpu_name);
  panel::end_boxes();
}

void application_advanced(PlaySettings& d, FolderField& screenshots, ListsNote& lists, ListTracker* tracker,
                          const std::filesystem::path& settings_dir) {
  section(i18n::tr("Opening and ending"));
  const std::string_view no_offer = d.skip_button
                                        ? std::string_view()
                                        : i18n::tr("Turn on \"Offer to skip the opening and ending\" first.");
  panel::check(
      i18n::tr("Skip automatically"), d.auto_skip, kDefaults.auto_skip,
      {.body = i18n::tr("Skips the opening and the ending by itself, after the delay below. The button "
                        "fills up meanwhile, and Escape cancels. A theme you go back into is not skipped "
                        "again. Recommended: off."),
       .unavailable = no_offer});
  panel::slider(
      i18n::tr("Delay before skipping"), d.auto_skip_delay_s, kDefaults.auto_skip_delay_s,
      limits::kAutoSkipDelayS.lo, limits::kAutoSkipDelayS.hi, std::format("{} s", d.auto_skip_delay_s),
      {.body = i18n::tr("Seconds of the theme played before it is skipped; 0 skips it as soon as it "
                        "starts. Paused, the count waits. Recommended: 3 s."),
       .unavailable = !no_offer.empty() ? no_offer
                      : d.auto_skip     ? std::string_view()
                                        : i18n::tr("Turn on \"Skip automatically\" first.")});
  // Ce qui passe par Internet ou se montre ailleurs, toujours désactivé par défaut : les génériques demandés
  // en ligne quand les chapitres et la comparaison d'épisodes ne suffisent pas, l'activité Discord.
  section(i18n::tr("Internet"));
  panel::check(
      i18n::tr("Ask AniSkip online"), d.online_themes, kDefaults.online_themes,
      {.body = i18n::tr(
           "When chapters and the comparison find nothing, the player asks AniSkip, a shared database "
           "of skip times. The series title read from the file name goes to AniList, then its "
           "MyAnimeList number, the episode number and the video length go to AniSkip; nothing else "
           "leaves the computer. Recommended: off, it uses the Internet.")});
  panel::check(
      i18n::tr("Find them with AnimeThemes"), d.animethemes, kDefaults.animethemes,
      {.body = i18n::tr(
           "When the rest finds nothing, the player downloads the opening and ending music of the "
           "series from AnimeThemes (a few MB each) and finds it in the sound of the episode. Only the "
           "series title (to AniList) and its MyAnimeList number (to AnimeThemes) leave the computer. "
           "Recommended: off, it uses the Internet.")});
  panel::check(
      i18n::tr("Show on Discord what I watch"), d.discord, kDefaults.discord,
      {.body = i18n::tr(
           "Your Discord friends see \"Watching Kirari\", the series and the episode, with the time left. "
           "The series name comes from AniList (the title read from the file name goes there), else from "
           "the file name. The Discord app must run on this computer; it is found again when it starts "
           "later. Recommended: off, your friends see it.")});
  lists_section(d, lists, tracker, settings_dir);
  // Le format (SDR seul) n'a pas de liste : une capture HDR (PNG marqué PQ) n'est pas encore écrite.
  section(i18n::tr("Screenshots"));
  ImGui::TextUnformatted(i18n::tr("Screenshot folder"));
  folder_field("captures", d.screenshot_dir, screenshots);
  panel::tip(
      i18n::tr("Screenshot folder"),
      i18n::tr("Where S (with subtitles) and Shift+S (without) save the picture, in SDR PNG that shows "
               "right everywhere, one folder per series. Recommended: the default folder, Kirari "
               "in your Pictures."));
}

bool reset_section(PlaySettings& draft) {
  bool reset_all = false;
  section(i18n::tr("All settings"));
  // Une confirmation avant de tout perdre (A23-05) : le premier clic demande, le second réinitialise.
  ImGuiStorage* storage = ImGui::GetStateStorage();
  const ImGuiID asking_id = ImGui::GetID("reset-all-asking");
  if (!storage->GetBool(asking_id, false)) {
    if (ImGui::Button(i18n::tr("Reset all settings"))) storage->SetBool(asking_id, true);
    panel::tip(i18n::tr("Reset all settings"),
               i18n::tr("Every setting goes back to its default. The engines folder and the language are "
                        "kept."),
               panel::Apply::Reload);
  } else {
    ImGui::PushStyleColor(ImGuiCol_Text, kWarn);
    panel::wrapped(i18n::tr("Every setting goes back to its default. This cannot be undone."));
    ImGui::PopStyleColor();
    if (ImGui::Button(i18n::tr("Yes, reset everything"))) {
      PlaySettings fresh;
      fresh.engines_dir = draft.engines_dir;
      fresh.language = draft.language;
      draft = fresh;
      reset_all = true;
      storage->SetBool(asking_id, false);
    }
    ImGui::SameLine();
    if (ImGui::Button(i18n::tr("Keep my settings"))) storage->SetBool(asking_id, false);
  }
  return reset_all;
}

void statistics_page(PlaySettings& d) {
  section(i18n::tr("Progress bar"));
  panel::check(
      i18n::tr("Previews on the progress bar"), d.seek_previews, kDefaults.seek_previews,
      {.body = i18n::tr("Shows a small picture of the video when the mouse is over the progress bar. "
                        "The picture is the nearest keyframe, a few seconds before or at the pointed "
                        "time. It uses one processor core while the mouse is over "
                        "the bar, nothing otherwise. Not for HDR videos. Recommended: off on a laptop, "
                        "on otherwise.")});
  section(i18n::tr("On-screen statistics"));
  panel::check(
      i18n::tr("Show FPS"), d.stats.fps, kDefaults.stats.fps,
      {.body = i18n::tr("The frame rate on screen, top left. Tab shows every statistic. Recommended: "
                        "off.")});
  panel::check(i18n::tr("All statistics (Tab)"), d.stats.all, kDefaults.stats.all, {});
  // « Toutes les statistiques » cochée, le détail ne sert pas : grisé, deux cases par ligne.
  ImGui::BeginDisabled(d.stats.all);
  if (panel::begin_grid("##stats")) {
    const StatsSettings& base = kDefaults.stats;
    const std::array<std::tuple<const char*, bool*, bool>, 7> boxes{{
        {i18n::tr("Pipeline"), &d.stats.chain, base.chain},
        {i18n::tr("Frames"), &d.stats.frames, base.frames},
        {i18n::tr("Interpolation"), &d.stats.rife, base.rife},
        {i18n::tr("Tracks"), &d.stats.tracks, base.tracks},
        {i18n::tr("HDR output"), &d.stats.output, base.output},
        {i18n::tr("Exact position"), &d.stats.position, base.position},
        {i18n::tr("Video memory"), &d.stats.memory, base.memory},
    }};
    for (const auto& [label, value, reference] : boxes) {
      panel::cell();
      panel::check(label, *value, reference, {});
    }
    panel::end_grid();
  }
  ImGui::EndDisabled();
  panel::advanced_header();
  section(i18n::tr("Debugging"));
  panel::check(
      i18n::tr("Show held and cut pairs"), d.stats.pairs, kDefaults.stats.pairs,
      {.body = i18n::tr(
           "Each pair judged a held drawing (blue) or a scene cut (red) tints the screen for a moment "
           "and goes to kirari.log, to check what the player detects. This session only. Recommended: "
           "off.")});
}

// --- Vidéo > Général ---

void video_general_page(PlaySettings& d, const SettingsChoices& choices, std::vector<Input>& actions) {
  stages_note(choices, actions);
  // Le préréglage et la sortie, côte à côte ; le moteur a son onglet, les couleurs sont dans Image, les FPS
  // dans Général > À l'écran.
  if (panel::begin_boxes()) {
    panel::next_box();
    preset_section(d, choices);
    panel::next_box();
    output_section(d, choices);
    panel::end_boxes();
  }
}

// Le soin d'un écran OLED : vrai noir et son seuil, barre cachée en pause, cadence fixe sous VRR.
static void oled_section(PlaySettings& d, const SettingsChoices& choices);

bool display_section(PlaySettings& d, const SettingsChoices& choices, const std::function<bool()>& below) {
  // L'image et ce qui la suit d'un côté, le soin de l'écran de l'autre, comme les encadrés de Dolphin : seul,
  // l'encadré Affichage (deux lignes) restait à moitié vide face à l'OLED.
  if (!panel::begin_boxes()) return false;
  panel::next_box();
  section(i18n::tr("Display"));
  // NOLINTBEGIN(bugprone-suspicious-stringview-data-usage) : les libellés sont des littéraux, terminés par un
  // zéro
  const std::array<panel::Option<FinalScaler>, 3> scalers{{
      {FinalScaler::Default, label(FinalScaler::Default).data(),
       i18n::tr("Light and clean. Speed: no cost.")},
      {FinalScaler::EwaLanczos, label(FinalScaler::EwaLanczos).data(),
       i18n::tr("Sharper edges when the picture is enlarged. Speed: a few % of card time in 4K.")},
      {FinalScaler::EwaLanczosSharp, label(FinalScaler::EwaLanczosSharp).data(),
       i18n::tr("Sharper still, with a slight risk of halos. Speed: a few % of card time in 4K.")},
  }};
  // NOLINTEND(bugprone-suspicious-stringview-data-usage)
  panel::choice(i18n::tr("Scaler"), d.final_scaler, kDefaults.final_scaler, std::span(scalers),
                {.body = i18n::tr("How the picture is stretched to the window. Recommended: the default.")});
  panel::check(
      i18n::tr("Debanding"), d.deband, kDefaults.deband,
      {.body = i18n::tr("Smooths visible steps in skies and dark gradients. Can soften fine grain. "
                        "Speed: minor cost. Quality impact: minor; can soften fine grain. Recommended: "
                        "off.")});
  const bool changed = below();
  panel::next_box();
  oled_section(d, choices);
  panel::end_boxes();
  return changed;
}

static void oled_section(PlaySettings& d, const SettingsChoices& choices) {
  section(i18n::tr("OLED screen"));
  // NOLINTBEGIN(bugprone-suspicious-stringview-data-usage) : les libellés sont des littéraux, terminés par un
  // zéro
  const std::array<panel::Option<OledBlack>, 3> blacks{{
      {OledBlack::Auto, label(OledBlack::Auto).data(),
       i18n::tr("On when the display says it is an OLED, off otherwise.")},
      {OledBlack::On, label(OledBlack::On).data(),
       i18n::tr("Always on, for an OLED the player does not recognize.")},
      {OledBlack::Off, label(OledBlack::Off).data(), i18n::tr("Blacks as in the video.")},
  }};
  // NOLINTEND(bugprone-suspicious-stringview-data-usage)
  panel::choice(i18n::tr("True black"), d.oled_black, kDefaults.oled_black, std::span(blacks),
                {.body = i18n::tr(
                     "On an OLED, near-black areas become truly black: deeper blacks, no grey glow. The very "
                     "darkest details can merge into black. Recommended: Auto.")});
  // Le vrai noir ne joue que sur un OLED (dit par l'EDID, ou forcé par Activé) : son seuil et le soin de la
  // barre se grisent ailleurs ; la cadence fixe ne sert qu'avec le VRR.
  const bool oled =
      d.oled_black == OledBlack::On || (d.oled_black == OledBlack::Auto && choices.display_oled);
  // Le seuil ne se montre que là où il agit.
  if (oled) {
    grade_slider(i18n::tr("Threshold (code steps)"), d.oled_black_steps, render::grade_limits::kBlackSteps);
    panel::live_preview();
  }
  panel::check(
      i18n::tr("Hide the bar when paused (burn-in)"), d.oled_care, kDefaults.oled_care,
      {.body = i18n::tr("On an OLED display, the bar fades after 20 s of pause. Recommended: on."),
       .unavailable = panel::unless(oled || choices.display_oled, i18n::tr("the display is not an OLED"))});
  panel::check(
      i18n::tr("Steady frame rate (VRR flicker)"), d.steady_cadence, kDefaults.steady_cadence,
      {.body = i18n::tr("On an OLED with VRR, keeps the refresh rate constant so dark scenes stop "
                        "flickering. Costs a little card work. Speed: one more composition per refresh. "
                        "Recommended: off; on if dark scenes flicker."),
       .unavailable = panel::unless(choices.display_vrr, i18n::tr("the display has no VRR"))});
  // L'état, en fin d'encadré et en gris : ce que le lecteur sait de l'écran et ce qu'il en fait.
  note((i18n::tr("Display: ") + choices.display_text).c_str());
  if (!choices.black_status.empty()) note(choices.black_status.c_str());
}

}  // namespace kirari::app::play
