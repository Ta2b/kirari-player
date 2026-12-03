// L'onglet Vidéo > Interpolation du menu des paramètres (settings_chain_tabs.h) : le multiplicateur,
// l'Auto, le niveau et ses options ; en avancé, GMFSS et les essais. L'onglet Export le
// reprend (exporting) pour la chaîne de l'export.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <format>
#include <string>
#include <utility>
#include <vector>

#include <imgui.h>

#include "app/play/engines/drba_model.h"
#include "app/play/engines/gmfss_model.h"
#include "app/play/engines/motion_model.h"
#include "app/play/export/export_job.h"
#include "app/play/player/gpu_telemetry.h"
#include "app/play/ui/chain_labels.h"
#include "app/play/ui/menu/card_advice.h"
#include "app/play/ui/menu/panel_controls.h"
#include "app/play/ui/menu/panel_style.h"
#include "app/play/ui/menu/settings_chain_tabs.h"
#include "app/play/ui/visible_error.h"
#include "chain/plan/source_fit.h"
#include "core/auto_limits.h"

namespace kirari::app::play {

using panel::note;
using panel::section;

namespace {

// Les valeurs par défaut : un réglage qui s'en écarte s'écrit en gras (panel::check).
const PlaySettings kDefaults{};

// --- Cases des options ---

// Le warp de Catmull-Rom (PlaySettings::cubic_warp) : allumé par défaut.
void cubic_warp_checkbox(PlaySettings& d) {
  panel::check(
      i18n::tr("Sharper interpolation warp (Catmull-Rom)"), d.cubic_warp, kDefaults.cubic_warp,
      {.body = i18n::tr("In-between frames keep finer lines, for a few percent of speed. Speed: about "
                        "−3 %. Quality impact: minor gain. Recommended: on. RIFE only."),
       .apply = panel::Apply::Reload,
       .unavailable = panel::unless(d.motion_engine == MotionEngine::Rife, i18n::tr("RIFE only"))});
}

// Le mouvement d'ensemble (PlaySettings::pan_lock) : éteint par défaut.
void pan_lock_checkbox(PlaySettings& d) {
  const bool warp = d.motion_engine == MotionEngine::Rife || d.motion_engine == MotionEngine::DistilDrba;
  panel::check(
      i18n::tr("Steady slow pans"), d.pan_lock, kDefaults.pan_lock,
      {.body = i18n::tr("On slow pans, the motion of the whole picture, measured to a hundredth of a "
                        "pixel, replaces small uneven motion. Available for DistilDRBA Motion and for "
                        "RIFE frames that use the regular warp. RIFE frames using Keep poses keep "
                        "their own warp."),
       .apply = panel::Apply::Reload,
       .unavailable = panel::unless(warp, i18n::tr("RIFE or DistilDRBA only"))});
}

// --- Précision du mouvement ---

// Un seul réglage pour le mouvement estimé moins grand (choix de Tatoub) : Pleine (la taille de travail),
// 720p (motion_720p, toutes les paires), ou 720p et les paires rapides de RIFE à demi-taille (pair_scale en
// plus). Grisé à 720 lignes de travail et moins, où une copie 720p ne change rien ; le troisième cran n'est
// que pour RIFE.
void motion_precision_combo(PlaySettings& d, const SettingsChoices& choices) {
  const bool already_small =
      choices.source_height > 0 &&
      !rife_motion_reduced(chain_work_size(d, choices.source_width, choices.source_height), true);
  const bool rife = d.motion_engine == MotionEngine::Rife;
  const bool motion_warp = rife || d.motion_engine == MotionEngine::DistilDrba;
  const std::string_view why = !motion_warp ? std::string_view(i18n::tr("RIFE or DistilDRBA only"))
                               : already_small
                                   ? std::string_view(i18n::tr("working resolution of 720p or below"))
                                   : std::string_view();
  const std::array<const char*, 3> names{i18n::tr("Full"), i18n::tr("720p"),
                                         i18n::tr("720p, lighter on fast motion")};
  const std::size_t now = d.pair_scale ? 2 : d.motion_720p ? 1 : 0;
  ImGui::BeginDisabled(!why.empty());
  bool open = false;
  {
    const panel::BoldIf bold(now != 0);
    open = ImGui::BeginCombo(panel::left(i18n::tr("Motion precision")).c_str(), names[now]);
  }
  if (open) {
    for (std::size_t i = 0; i < names.size(); ++i) {
      if (i == 2 && !rife) continue;
      if (ImGui::Selectable(names[i], i == now)) {
        d.motion_720p = i >= 1;
        d.pair_scale = i == 2;
      }
    }
    ImGui::EndCombo();
  }
  ImGui::EndDisabled();
  if (why.empty() && now != 0 && ImGui::BeginPopupContextItem()) {
    if (ImGui::MenuItem(i18n::tr("Reset to default"))) {
      d.motion_720p = false;
      d.pair_scale = false;
    }
    ImGui::EndPopup();
  }
  const std::array<panel::ChoiceLine, 3> lines{{
      {.name = names[0],
       .text = i18n::tr("Motion is estimated at the working size: the most precise. Recommended.")},
      {.name = names[1],
       .text = i18n::tr("Motion is estimated on a 720p copy for every pair; the warp keeps the working "
                        "size. Saves GPU time, with less precise fine motion; slow pans can waver.")},
      {.name = names[2],
       .text = i18n::tr("As 720p, and fast pairs are estimated at half that size. Saves more on fast "
                        "motion, where the loss shows in playback. RIFE only.")},
  }};
  panel::tip(i18n::tr("Motion precision"),
             i18n::tr("The size at which RIFE and DistilDRBA estimate motion. Only above 720p of work."),
             panel::Apply::Reload, why, lines);
}

// Moins de passes RIFE sur les paires fortes (PlaySettings::strong_middle) : un essai, éteint par défaut.
void strong_middle_checkbox(PlaySettings& d) {
  panel::check(
      i18n::tr("Fewer RIFE passes on fast motion"), d.strong_middle, kDefaults.strong_middle,
      {.body = i18n::tr("Long pans are made faster by reusing the middle in-between frame for its "
                        "neighbors, which are then a little less accurate. A trial. Speed: up to +30 % "
                        "on long pans. Quality impact: minor loss. Recommended: off. RIFE with Keep "
                        "poses only."),
       .unavailable = panel::unless(d.motion_engine == MotionEngine::Rife && poses_kept(d),
                                    i18n::tr("RIFE with Keep poses only"))});
}

// --- État de la chaîne et niveaux ---

std::string motion_description(const InterpChoice& choice) {
  switch (choice.level) {
    case InterpLevel::DistilDrba:
      return i18n::tr(
          "Keeps the rhythm of the animation: characters drawn on twos hold their poses while the background "
          "moves. Solid on fine repeating patterns (bars, grids). Lighter than RIFE up to ×5, heavier above. "
          "One frame of delay.");
    case InterpLevel::Rife422Lite:
      return i18n::tr(
          "The lightest RIFE, with fine lines. Recommended on graphics cards other than NVIDIA RTX.");
    case InterpLevel::Rife425:
      return i18n::tr(
          "The most precise RIFE, for about 15 % more computation than RIFE 4.22 lite. Recommended on NVIDIA "
          "RTX.");
    case InterpLevel::GmfssUnion:
      return i18n::tr(
          "Uses GMFSS for every interpolated frame. Heavier than RIFE: on a mid-range card it may not keep "
          "up in "
          "real time (a message says so); DistilDRBA does. NVIDIA RTX (TensorRT) only.");
  }
  return {};
}

// L'état réel de DistilDRBA dans la chaîne ouverte (A23-07) : fusionné ou entier, variante mouvement, et
// pourquoi il n'est pas fusionné quand la case est cochée.
void drba_state_notes(const PlaySettings& d, const SettingsChoices& choices) {
  const OpenedChain* chain = choices.chain();
  if (chain == nullptr || !chain->drba) return;
  note(chain->drba_fused ? i18n::tr("DistilDRBA is running: fused engines.")
                         : i18n::tr("DistilDRBA is running: whole network."));
  if (chain->drba_motion) note(i18n::tr("Motion variant: one SPAN pass per source frame."));
  if (chain->drba_fused || !d.drba_fused) return;
  if (!chain->drba_fused_capable) {
    note(i18n::tr("Not fused: this engine cannot run it fused."));
  } else if (d.motion_precision != PrecisionTier::Balanced) {
    note(i18n::tr("Not fused: fused engines need Balanced precision."));
  } else if (chain->drba_fused_refused) {
    note(i18n::tr_format("Not fused: the fused engines were refused ({}); details in the log.",
                         visible_error(Refusal{*chain->drba_fused_refused, ""})));
  } else {
    note(i18n::tr("Not fused: the fused engines were refused (see the log)."));
  }
}

// RIFE fusionné demandé puis refusé (A03-21) : la case reste cochée, le panneau dit ce qui tourne.
void rife_state_notes(const PlaySettings& d, const SettingsChoices& choices) {
  const OpenedChain* chain = choices.chain();
  if (chain == nullptr || !d.rife_fused || !chain->rife_fused_refused) return;
  note(i18n::tr_format("RIFE is not fused: the fused engines were refused ({}); details in the log.",
                       visible_error(Refusal{*chain->rife_fused_refused, ""})));
}

void fused_state_notes(const PlaySettings& d, const SettingsChoices& choices) {
  drba_state_notes(d, choices);
  rife_state_notes(d, choices);
}

// Le nom du modèle dans la liste : les modèles par leur nom, pas par niveau.
std::string level_name(InterpLevel level) {
  switch (level) {
    case InterpLevel::DistilDrba:
      return std::string("DistilDRBA v2 lite");
    case InterpLevel::Rife422Lite:
      return std::string("RIFE 4.22 lite");
    case InterpLevel::Rife425:
      return std::string("RIFE 4.25");
    case InterpLevel::GmfssUnion:
      return std::string("GMFSS Fortuna Union");
  }
  return {};
}

bool gmfss_available(const SettingsChoices& choices) {
  return choices.gmfss_available;
}

bool interpolation_available(const SettingsChoices& choices) {
  return choices.rife_available || gmfss_available(choices) || choices.rife_loaded;
}

void gmfss_state_note(const PlaySettings& d, const SettingsChoices& choices) {
  const auto* chain = choices.chain();
  if (chain == nullptr || !chain->loaded || choices.gmfss_loaded || !choices.rife_loaded) return;
  const auto& loaded = *chain->loaded;
  if (d.motion_engine != loaded.motion_engine) return;
  if (loaded.motion_engine == MotionEngine::Gmfss)
    note(i18n::tr("GMFSS could not load for this video. RIFE is running instead."));
}

// Le choix se montre : son moteur est proposé ici, son modèle est là.
bool level_present(const InterpChoice& choice, const SettingsChoices& choices) {
  if (!offered(choice.engine)) return false;
  if (choice.engine == MotionEngine::Gmfss && !gmfss_available(choices)) return false;
  if (choice.engine == MotionEngine::DistilDrba) return choices.distil_drba_available;
  if (choice.engine == MotionEngine::Rife)
    return std::ranges::find(choices.rife_models, choice.rife_model) != choices.rife_models.end();
  return true;
}

// Les niveaux de la liste Interpolation ; choisir un niveau quand elle est désactivée l'allume.
template <class Text>
void level_items(PlaySettings& d, const SettingsChoices& choices, bool exporting, bool on,
                 std::optional<InterpLevel> level_now, const Text& level_text) {
  for (const InterpChoice& choice : kInterpLevels) {
    if (!level_present(choice, choices)) continue;
    if (ImGui::Selectable(level_text(choice).c_str(), on && level_now == choice.level)) {
      d.motion_engine = choice.engine;
      if (choice.engine == MotionEngine::Rife)
        d.rife_model =
            choice.rife_model == choices.default_rife_model ? std::string() : std::string(choice.rife_model);
      if (!on) {
        // En lecture, l'Auto jusqu'à ×10 (C12-06) ; à l'export, ×2 en attendant le multiplicateur.
        d.rife_auto = !exporting;
        d.rife_factor = exporting ? 2 : core::kAutoMaxStep;
        d.rife_factor_den = 1;
      }
    }
    panel::tip(level_name(choice.level).c_str(), motion_description(choice));
  }
}

// --- Liste Interpolation et GMFSS ---

// L'interpolation : Désactivée ou un niveau, en tête de l'onglet. Un niveau allume l'Auto en lecture (un
// facteur fixe à l'export) ; Désactivée garde le niveau pour la fois suivante.
void interpolation_combo(PlaySettings& d, const SettingsChoices& choices, bool exporting) {
  const bool chosen_here =
      choices.default_rife_model.empty() || std::ranges::contains(choices.rife_models, d.rife_model);
  const std::string& rife_now = chosen_here ? d.rife_model : choices.default_rife_model;
  const std::optional<InterpLevel> level_now = interp_level(d.motion_engine, rife_now);
  const Factor now = exporting ? export_factor(d, choices.source_fps) : factor_of(d);
  const bool on = now.num > now.den;
  const auto level_text = [&](const InterpChoice& choice) {
    std::string text = level_name(choice.level);
    if (choice.engine == MotionEngine::Rife && choice.rife_model == choices.default_rife_model)
      text += i18n::tr(" (recommended)");
    return text;
  };
  std::string shown = level_now ? std::string() : rife_label(rife_now);
  if (d.motion_engine != MotionEngine::Rife && !level_now) shown = std::string(label(d.motion_engine));
  for (const InterpChoice& choice : kInterpLevels) {
    if (level_now == choice.level) shown = level_text(choice);
  }
  const bool available = interpolation_available(choices) && (!exporting || anime_rate(choices.source_fps));
  if (!on || !available ||
      (!choices.rife_available && !choices.rife_loaded && d.motion_engine != MotionEngine::Gmfss))
    shown = i18n::tr("Off");
  ImGui::BeginDisabled(!available);
  if (panel::combo(i18n::tr("Interpolation"), shown.c_str())) {
    if (ImGui::Selectable(i18n::tr("Off"), !on)) {
      d.rife_auto = false;
      d.rife_factor = 0;
      d.rife_factor_den = 1;
    }
    level_items(d, choices, exporting, on, level_now, level_text);
    ImGui::EndCombo();
  }
  ImGui::EndDisabled();
  // Chaque niveau proposé, expliqué dans l'infobulle de la liste, du plus léger au plus lourd.
  std::vector<std::string> names;
  std::vector<std::string> texts;
  for (const InterpChoice& choice : kInterpLevels) {
    if (!level_present(choice, choices)) continue;
    names.push_back(level_name(choice.level));
    texts.push_back(motion_description(choice));
  }
  std::vector<panel::ChoiceLine> lines;
  for (std::size_t i = 0; i < names.size(); ++i) lines.push_back({.name = names[i], .text = texts[i]});
  const std::string body =
      std::string(
          i18n::tr("Adds frames between the video's own frames for smoother motion, as many as the "
                   "display and the graphics card allow. Listed roughly from lightest to heaviest; each "
                   "model has its strengths, the heaviest is not best everywhere.")) +
      " " + advice_line(choices, interpolation_level_advice);
  panel::tip(i18n::tr("Interpolation"), body, panel::Apply::Reload, {}, lines);
}

// Les options de GMFSS, dans l'Avancé de l'onglet.
void gmfss_options(PlaySettings& d, const SettingsChoices& choices) {
  section(i18n::tr("GMFSS"));
  // Le demi-flot n'est pris qu'à partir de 720 lignes de travail (le chargement l'écarte en dessous,
  // kHalfMotionMinHeight, motion_model.h) : la case le montre grisée, pour que le menu ne dise pas autre
  // chose que la chaîne.
  const int work = chain_work_size(d, choices.source_width, choices.source_height).height;
  const bool size_ok = choices.source_height <= 0 || work >= kHalfMotionMinHeight;
  panel::check(
      i18n::tr("GMFSS motion at half size"), d.gmfss_half_flow, kDefaults.gmfss_half_flow,
      {.body = i18n::tr("GMFlow measures motion at half size to save GPU time. Very small movements can be "
                        "less precise. Not available below 720 working lines. Even at 720p it lowers "
                        "quality a lot: motion is measured at 360 lines, where it gets lost and leaves "
                        "artifacts, especially on text. If GMFSS does not keep up, a lighter model is better "
                        "than halving its motion."),
       .apply = panel::Apply::Reload,
       .unavailable = !size_ok ? std::string_view(i18n::tr("working resolution below 720p"))
                               : panel::unless(choices.gmfss_half_flow_available || d.gmfss_half_flow,
                                               i18n::tr("not available for this GMFSS model"))});
}

// --- Dessins tenus ---

// Les dessins tenus (deux, trois images par dessin) avec RIFE : une liste pour deux cases qui s'excluaient,
// « Garder les poses » (keep_poses) et « Lisser les dessins tenus » (smooth_drawings, qui l'emporte).
enum class HeldDrawings : std::uint8_t { Keep, Smooth, Plain };

HeldDrawings held_of(const PlaySettings& d) {
  if (d.smooth_drawings) return HeldDrawings::Smooth;
  return d.keep_poses ? HeldDrawings::Keep : HeldDrawings::Plain;
}

void set_held(PlaySettings& d, HeldDrawings held) {
  d.keep_poses = held == HeldDrawings::Keep;
  d.smooth_drawings = held == HeldDrawings::Smooth;
}

const char* held_label(HeldDrawings held) {
  switch (held) {
    case HeldDrawings::Keep:
      return i18n::tr("Keep poses");
    case HeldDrawings::Smooth:
      return i18n::tr("Smooth");
    case HeldDrawings::Plain:
      return i18n::tr("Plain warp");
  }
  return i18n::tr("Keep poses");
}

void held_drawings_combo(PlaySettings& d) {
  const HeldDrawings now = held_of(d);
  const HeldDrawings reference = held_of(kDefaults);
  const bool rife = d.motion_engine == MotionEngine::Rife;
  ImGui::BeginDisabled(!rife);
  bool open = false;
  {
    const panel::BoldIf bold(now != reference);
    open = ImGui::BeginCombo(panel::left(i18n::tr("Held drawings")).c_str(), held_label(now));
  }
  if (open) {
    for (const HeldDrawings held : {HeldDrawings::Keep, HeldDrawings::Smooth, HeldDrawings::Plain})
      if (ImGui::Selectable(held_label(held), held == now)) set_held(d, held);
    ImGui::EndCombo();
  }
  ImGui::EndDisabled();
  HeldDrawings chosen = now;
  if (rife && panel::reset_on_right_click(chosen, reference)) set_held(d, chosen);
  const std::array<panel::ChoiceLine, 3> lines{{
      {held_label(HeldDrawings::Keep),
       i18n::tr("Characters animated on twos keep their rhythm while the background moves. Speed: slightly "
                "faster (held poses skip a pass).")},
      {held_label(HeldDrawings::Smooth),
       i18n::tr("A drawing held for 2 to 6 frames glides into the next one. Changes the timing of the "
                "animation and reads more frames ahead.")},
      {held_label(HeldDrawings::Plain), i18n::tr("Every frame is interpolated the same way.")},
  }};
  panel::tip(i18n::tr("Held drawings"),
             i18n::tr("How RIFE treats drawings held for several frames. Recommended: Keep poses."),
             panel::Apply::Reload, panel::unless(rife, i18n::tr("RIFE only")), lines);
}

// --- Limite, VRR et cadence ---

// La limite d'images par seconde de l'interpolation : un curseur jusqu'à la fréquence de l'écran, comme dans
// les jeux, et la phrase qui dit où l'Auto s'arrête.
void fps_limit_row(PlaySettings& d, const SettingsChoices& choices) {
  // Tout en haut, le maximum de l'écran : auto_cap vaut 0 et suit l'écran s'il change.
  const int top = choices.display_hz > 0.0 ? static_cast<int>(std::lround(choices.display_hz)) : 240;
  const int bottom = std::min(48, top);
  int shown = d.auto_cap == 0 ? top : std::clamp(d.auto_cap, bottom, top);
  const std::string value =
      shown >= top ? i18n::tr_format("Max ({} fps)", top) : i18n::tr_format("{} fps", shown);
  // La valeur est écrite au bout du rail : le panneau tient la colonne du libellé (left), sans champ.
  const std::string id = panel::left(i18n::tr("FPS limit"));
  ImGui::SetNextItemWidth(-1.0F);
  // Le texte le plus long, réservé au bout, pour que le rail ne bouge pas quand la valeur change.
  if (panel::slider_int(id.c_str(), &shown, bottom, top, value)) d.auto_cap = shown >= top ? 0 : shown;
  panel::tip(i18n::tr("FPS limit"),
             i18n::tr("The highest frame rate interpolation aims for; a lower limit saves power and heat. "
                      "Recommended: the display maximum."));
}

// L'Auto au-dessus de ×1 : ce que le VRR de l'écran lui permet, et comment l'armer.
void vrr_notes(const SettingsChoices& choices) {
  if (!choices.display_vrr) {
    note(i18n::tr("Without VRR, motion may judder at a fixed refresh rate."));
    panel::tip(i18n::tr("VRR unavailable: turn on G-Sync / FreeSync / Adaptive Sync to avoid judder."));
  } else if (choices.window_fullscreen && !choices.display_vrr_armed) {
    note(i18n::tr("VRR is turned off by the system: motion may judder."));
#ifdef _WIN32
    panel::tip(
        i18n::tr("VRR is off in the system: turn on Variable refresh rate in Settings > System > "
                 "Display > Graphics."));
#else
    panel::tip(i18n::tr("VRR is off in the system: turn on adaptive sync (KDE: Display > Adaptive sync)."));
#endif
  }
#ifndef _WIN32
  else if (!choices.window_fullscreen && !choices.display_vrr_armed) {
    // Hors plein écran, KDE n'arme pas le VRR (C23-09).
    note(i18n::tr("VRR only works in full screen here: motion may judder in a window."));
  }
#endif
}

// Un facteur fixe en lecture (ligne de commande, calibration, repli) : la ligne le montre et ramène à l'Auto.
// En Auto, rien : l'Auto vise les instants de présentation (core/free_rate.h), sans autre mode.
void fixed_combo(PlaySettings& d) {
  const std::string shown = i18n::tr_format("Fixed ({})", factor_text(factor_of(d)));
  if (ImGui::BeginCombo(panel::left(i18n::tr("Mode")).c_str(), shown.c_str())) {
    if (ImGui::Selectable(i18n::tr("Auto"), false)) {
      d.rife_auto = true;
      d.rife_factor = core::kAutoMaxStep;
      d.rife_factor_den = 1;
    }
    ImGui::EndCombo();
  }
  panel::tip(i18n::tr("Mode"),
             i18n::tr("Auto renders each frame for the moment it is shown and repeats the "
                      "previous one when the graphics card falls behind. Recommended: Auto."));
}

// En Auto, la coupure de l'interpolation quand la carte ne suit pas (motion_cut.h) ; grisée à facteur fixe.
void keep_up_checkbox(PlaySettings& d) {
  panel::check(
      i18n::tr("Turn off if the graphics card can't keep up"), d.auto_off, kDefaults.auto_off,
      {.body = i18n::tr("If the card can't keep up for about 10 s, interpolation stops for this video "
                        "and upscaling keeps running, instead of stuttering. Recommended: on. Auto only."),
       .unavailable = panel::unless(d.rife_auto, i18n::tr("Auto mode only"))});
}

// En Auto, la cadence quand la carte ne tient pas chaque rafraîchissement
// (FreeInputs::steady).
void pacing_combo(PlaySettings& d) {
  const char* shown = d.steady_pacing ? i18n::tr("Steady") : i18n::tr("Highest rate");
  if (ImGui::BeginCombo(panel::left(i18n::tr("Frame pacing")).c_str(), shown)) {
    if (ImGui::Selectable(i18n::tr("Steady"), d.steady_pacing)) d.steady_pacing = true;
    if (ImGui::Selectable(i18n::tr("Highest rate"), !d.steady_pacing)) d.steady_pacing = false;
    ImGui::EndCombo();
  }
  panel::tip(
      i18n::tr("Frame pacing"),
      i18n::tr("When the card can't render every refresh, Steady shows each frame for the same number "
               "of refreshes (a lower but even rate); Highest rate keeps as many frames as possible, at "
               "uneven intervals, which can look like stutter. No effect with VRR. Recommended: Steady."));
}

// Le multiplicateur de l'export : toujours fixe, indépendant de l'écran.
void multiplier_combo(PlaySettings& d, double source_fps) {
  // Une liste déroulante plutôt qu'un bouton par facteur : ×1,5 puis ×2 à ×8 tiennent sur une ligne.
  // Jusqu'à ×8 : au-delà, le profil (core::limits::kInterpFactor) refuserait la règle, et le choix
  // ne survivrait pas au fichier suivant.
  constexpr std::array<Factor, 9> kFactors{{{.num = 0, .den = 1},
                                            {.num = 3, .den = 2},
                                            {.num = 2, .den = 1},
                                            {.num = 3, .den = 1},
                                            {.num = 4, .den = 1},
                                            {.num = 5, .den = 1},
                                            {.num = 6, .den = 1},
                                            {.num = 7, .den = 1},
                                            {.num = 8, .den = 1}}};
  const auto factor_label = [](Factor factor) {
    if (factor.num <= factor.den) return std::string(i18n::tr("Off"));
    std::string text = factor_text(factor);
    if (factor == Factor{.num = kDefaultRifeFactor, .den = 1}) text += i18n::tr(" (recommended)");
    return text;
  };
  const Factor now = export_factor(d, source_fps);
  const std::string factor_shown = factor_label(now);
  if (ImGui::BeginCombo(panel::left(i18n::tr("Multiplier")).c_str(), factor_shown.c_str())) {
    for (const Factor factor : kFactors) {
      const bool chosen = now == factor || (factor.num == 0 && now.num <= now.den);
      if (ImGui::Selectable(factor_label(factor).c_str(), chosen)) {
        d.rife_factor = factor.num;
        d.rife_factor_den = factor.den;
        d.rife_auto = false;
      }
    }
    ImGui::EndCombo();
  }
  panel::tip(i18n::tr("Multiplier"), i18n::tr("How many frames per source frame the export makes."));
}

}  // namespace

// --- Notes de charge ---

namespace {

// Ce que la carte aura du mal à tenir : DistilDRBA au-delà de ×5, la sortie 4K, la copie 720p de RIFE.
void load_notes(const PlaySettings& d, const SettingsChoices& choices, Factor now, bool exporting) {
  // Sortie 4K : une source 1080p (ou plus) sans réduction, agrandie par SPAN.
  const bool four_k = d.upscale && (d.work_height == 0 || d.work_height >= choices.source_height) &&
                      choices.source_height >= 1080;
  if (d.motion_engine == MotionEngine::DistilDrba && now.num > 5 * now.den) {
    note(i18n::tr("Above ×5 DistilDRBA computes more than RIFE: RIFE 4.22 lite is lighter."));
  }
  // La copie 720p de RIFE : la même condition que la chaîne, sur la taille de travail réellement jouée
  // (C23-04).
  const bool reduced_motion =
      d.motion_engine == MotionEngine::Rife && now.num > now.den && choices.source_height > 0 &&
      rife_motion_reduced(chain_work_size(d, choices.source_width, choices.source_height), d.motion_720p);
  if (exporting) {
    // Les limites de la lecture en direct ne valent pas à l'export.
  } else if (four_k && now.num >= 3 * now.den) {
    note(i18n::tr(
        "4K output: ×3 and above need a high-end GPU. A 720p working resolution lightens everything."));
  } else if (reduced_motion) {
    // Le gain de vitesse n'est pas mesuré : la note le dit, sans chiffre inventé (C23-03).
    note(
        i18n::tr("Above 720p of working resolution, RIFE estimates motion on a lighter 720p copy (Estimate "
                 "motion at 720p): slow pans can ripple."));
  }
}

// Le plafond réel (A23-09) tient compte de l'écran, de la source et du mode.
void auto_limit_note(const PlaySettings& d, const SettingsChoices& choices) {
  const double limit_hz = core::auto_limit_hz(choices.display_hz, d.auto_cap);
  int gmfss_cap = 0;
  if (d.motion_engine == MotionEngine::Gmfss) {
    gmfss_cap = choices.gmfss_only_auto_cap;
    if (choices.chain() == nullptr && gmfss_available(choices))
      gmfss_cap =
          gmfss_frame_limit(choices.source_fps, d.gmfss_half_flow && choices.gmfss_half_flow_available);
  }
  if (gmfss_cap > 0) {
    note(i18n::tr_format("GMFSS frame rate limit: {:.0f} fps.", core::auto_limit_hz(limit_hz, gmfss_cap)));
  } else {
    note(i18n::tr_format("Here interpolation goes up to ×{} ({:.0f} fps limit).",
                         top_factor(d, choices.display_hz, choices.source_fps), limit_hz));
  }
}

}  // namespace

// --- L'onglet ---

// NOLINTNEXTLINE(readability-function-cognitive-complexity,readability-function-size)
void fluidity_tab(PlaySettings& d, const SettingsChoices& choices, bool exporting) {
  section(i18n::tr("Interpolation"));
  // La chaîne ne l'allume qu'à une cadence d'anime (source_fit.h) : le choix reste, pour la vidéo suivante.
  if (choices.source_fps > 0.0 && motion_off_for_rate(d, choices.source_fps))
    note(i18n::tr_format(
        "Off for this video: {:.2f} fps is not an anime frame rate (23.976, 24, 25, 29.97 or 30).",
        choices.source_fps));
  const Factor now = exporting ? export_factor(d, choices.source_fps) : factor_of(d);
  const bool on = now.num > now.den && interpolation_available(choices);
  // Deux réglages par ligne, comme chez Dolphin : l'interpolation et sa coupure, le mode et la limite
  // d'images par seconde, puis les deux options de rendu. Désactivée, tout le reste est grisé.
  if (panel::begin_grid("##interpolation")) {
    panel::cell();
    interpolation_combo(d, choices, exporting);
    panel::cell();
    ImGui::BeginDisabled(!on);
    if (exporting) {
      multiplier_combo(d, choices.source_fps);
    } else {
      keep_up_checkbox(d);
      panel::cell();
      if (d.rife_auto)
        pacing_combo(d);
      else
        fixed_combo(d);
      panel::cell();
      ImGui::BeginDisabled(!d.rife_auto);
      fps_limit_row(d, choices);
      ImGui::EndDisabled();
    }
    // « Lisser les dessins tenus » (upscale_smooth.cpp) : RIFE seulement, à la place des poses gardées.
    panel::cell();
    held_drawings_combo(d);
    panel::cell();
    cubic_warp_checkbox(d);
    panel::cell();
    pan_lock_checkbox(d);
    panel::cell();
    motion_precision_combo(d, choices);
    ImGui::EndDisabled();
    panel::end_grid();
  }
  if (on && d.rife_auto && !exporting && choices.display_hz > 0.0 && choices.source_fps > 0.0)
    auto_limit_note(d, choices);
  if (on && !exporting) vrr_notes(choices);
  if (exporting && on) {
    note(i18n::tr("Export skips no frames: each created frame costs a pass."));
  } else if (now.num > 4 * now.den && !d.rife_auto) {
    note(
        i18n::tr("Above ×4 each pair needs a RIFE pass per created frame; a fast GPU is needed or frames are "
                 "skipped."));
  }
  if (!interpolation_available(choices))
    note(i18n::tr("No interpolation model found: put a RIFE model in the models folder."));
  if (d.motion_engine == MotionEngine::DistilDrba && !choices.distil_drba_available) {
    note(i18n::tr_format("DistilDRBA model not found in {} ({}); RIFE is used instead.", choices.rife_folder,
                         kDistilDrbaFile));
  }
  fused_state_notes(d, choices);
  if (on && !exporting) gmfss_state_note(d, choices);
  load_notes(d, choices, now, exporting);
}

// --- L'Avancé ---

// L'Avancé de l'onglet : GMFSS et les essais côte à côte. Les moteurs fusionnés, la
// précision et l'ordre du warp n'ont pas de place au menu : leur réglage par défaut est le bon partout, et
// play.toml les garde (fused, motion_precision, span_order).
void motion_advanced(PlaySettings& d, const SettingsChoices& choices, bool exporting) {
  if (!panel::begin_boxes()) return;
  const Factor now = exporting ? export_factor(d, choices.source_fps) : factor_of(d);
  const bool on = now.num > now.den && interpolation_available(choices);
  // Les options de GMFSS ne se montrent que si ce moteur peut être choisi.
  const bool gmfss = d.motion_engine == MotionEngine::Gmfss && gmfss_available(choices);
  if (gmfss) {
    panel::next_box();
    ImGui::BeginDisabled(!on);
    gmfss_options(d, choices);
    panel::check(i18n::tr("Fast GMFlow (test)"), d.experimental.gmflow_fast,
                 kDefaults.experimental.gmflow_fast,
                 {.body = i18n::tr("Tries the faster motion estimator for GMFSS. Motion can differ slightly. "
                                   "Turning it off restores the stricter quality check."),
                  .apply = panel::Apply::Reload});
    panel::end_group();
    ImGui::EndDisabled();
  }
  ImGui::BeginDisabled(!on);
  panel::next_box();
  section(i18n::tr("Trials"));
  strong_middle_checkbox(d);
  panel::end_group();
  ImGui::EndDisabled();
  panel::end_boxes();
}

}  // namespace kirari::app::play
