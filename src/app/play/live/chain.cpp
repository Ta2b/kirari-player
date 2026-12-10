// Les actions de l'utilisateur sur la chaîne ouverte (le contrat est dans chain.h) : raccourcis de séance,
// pistes, réglages en direct du menu, réouvertures (moteurs, relance, épisode voisin, fichier glissé) et
// bilan de fin de --stats.
#include "app/play/live/chain.h"

#include <algorithm>
#include <array>
#include <format>
#include <tuple>
#include <utility>
#include <variant>

#include "app/play/i18n/i18n.h"
#include "app/play/player/gpu_telemetry.h"
#include "app/play/player/pumped_task.h"
#include "app/play/screen/look_catalog.h"
#include "app/play/session/chapters.h"
#include "app/play/session/episodes.h"
#include "app/play/session/present_stats.h"
#include "app/play/session/resume.h"
#include "app/play/ui/chain_labels.h"
#include "app/play/ui/visible_error.h"
#include "audio/devices.h"
#include "chain/plan/source_fit.h"
#include "core/clock.h"
#include "core/log.h"
#include "onnx/utf8.h"

namespace kirari::app::play {

// --- Outils ---

namespace {

template <class... F>
struct Overloaded : F... {
  using F::operator()...;
};

i18n::Translated volume_text(const Controls& controls) {
  if (controls.muted()) return i18n::ui_tr("Muted");
  return i18n::ui_tr_format("Volume {} %", std::lround(controls.volume() * 100.0F));
}

// Un fichier dans le journal : son nom seul, le rapport public ne dit ni le dossier ni l'utilisateur
// (A39-03).
std::string file_for_log(const std::filesystem::path& file) {
  return file.empty() ? std::string("l'accueil") : onnx::utf8_path(file.filename());
}

std::string label_of(const std::vector<TrackEntry>& entries, int track) {
  const auto found = std::ranges::find(entries, track, &TrackEntry::index);
  return found != entries.end() ? found->label : i18n::tr_format("track {}", track);
}

}  // namespace

double fps_of(const media::Rational& rate) {
  return rate.den > 0 ? static_cast<double>(rate.num) / static_cast<double>(rate.den) : 0.0;
}

// --- Raccourcis de séance ---

PlaySettings with_kept_choices(const KeptChoices& kept, PlaySettings settings) {
  if (kept.grade) settings.grade = *kept.grade;
  if (kept.rife) {
    settings.rife_factor = kept.rife->first;
    settings.rife_factor_den = kept.rife->second;
  }
  return settings;
}

PlaySettings with_kept_choices(const Chain& to, PlaySettings settings) {
  return with_kept_choices(to.kept, std::move(settings));
}

namespace {

// Ce qui recompose le grade : une seule liste pour la pose du grade et pour la recomposition en pause.
bool grade_changed(const PlaySettings& a, const PlaySettings& b) {
  return a.grade != b.grade || a.grade_values != b.grade_values || a.hdr_native != b.hdr_native ||
         a.true_hdr_peak != b.true_hdr_peak || a.oled_black != b.oled_black ||
         a.oled_black_steps != b.oled_black_steps || a.look_contrast != b.look_contrast ||
         a.look_highlight != b.look_highlight || a.surface_white != b.surface_white;
}

}  // namespace

std::pair<int, int> toggled_interpolation(int factor, int den,
                                          const std::optional<std::pair<int, int>>& kept) {
  if (factor >= 2) return {0, den};
  if (kept && kept->first >= 2) return *kept;
  return {kDefaultRifeFactor, 1};
}

namespace {

// Ce que dit l'écran après « Skip » : le générique passé, d'après le chapitre où l'on était.
i18n::Translated skipped_toast(const ControlsView& view) {
  const auto here = chapter_at(view.chapters, view.position_us);
  switch (here ? chapter_kind(view.chapters[*here]) : ChapterKind::Other) {
    case ChapterKind::Opening:
      return i18n::ui_tr("Opening skipped");
    case ChapterKind::Ending:
      return i18n::ui_tr("Ending skipped");
    default:
      return i18n::ui_tr("Credits skipped");
  }
}

// Un raccourci change la chaîne pour la séance : play.toml garde ce qu'il avait avant.
void keep_for_file(Chain& to, bool grade, bool rife) {
  if (grade && !to.kept.grade) to.kept.grade = to.running.grade;
  if (rife && !to.kept.rife) to.kept.rife = std::pair{to.running.rife_factor, to.running.rife_factor_den};
}

// --- Pistes ---

// Piste audio : le pont change de piste à l'époque du seek qui suit, à la position courante.
void switch_audio(Chain& to, int track, std::int64_t now_us) {
  if (to.pipeline.tracks().audio_selected == track) return;
  const std::int64_t position = std::max<std::int64_t>(to.session.view().position_us, 0);
  auto switched = to.pipeline.select_audio(track, to.session.epoch() + 1, [&] {
    to.session.command(cmd::Seek{.target_us = position, .exact = true});
  });
  if (!switched) {
    log_channel("app")->warn("piste audio {} : {}", track, switched.error().detail);
    to.ui.controls().notify(i18n::ui_tr("Audio track refused"), now_us);
    return;
  }
  if (to.manual_tracks != nullptr) {
    const auto& playing = to.pipeline.audio_playing();
    to.manual_tracks->audio = playing ? track_like(*playing) : std::nullopt;
  }
  to.ui.set_tracks(to.pipeline.tracks());
  to.session.set_tracks(to.pipeline.describe());
  to.ui.controls().notify(i18n::ui_tr_format("Audio: {}", label_of(to.pipeline.tracks().audio, track)),
                          now_us);
}

// Sous-titres : subs prend la nouvelle piste, un seek à la position courante relit ses paquets. Un fichier
// externe est lu en entier : pas de seek, l'image ne saute pas (P3.80).
void switch_subtitles(Chain& to, std::optional<int> track, std::int64_t now_us) {
  if (to.pipeline.tracks().subtitle_selected == track) return;
  auto switched = to.pipeline.select_subtitles(track);
  if (!switched) {
    log_channel("app")->warn("sous-titres : {}", switched.error().detail);
    to.ui.controls().notify(i18n::ui_tr("Subtitle track refused"), now_us);
    return;
  }
  to.session.set_subtitles(track.has_value());
  // Coupés : la règle vaut partout ; une piste sans langue ne se reconnaît pas ailleurs, les préréglages
  // reprennent la main à la vidéo suivante.
  if (to.manual_tracks != nullptr) {
    const auto& playing = to.pipeline.subtitles_playing();
    if (!track) {
      to.manual_tracks->subtitles = std::optional<TrackLike>{};
    } else if (auto like = playing ? track_like(*playing) : std::nullopt) {
      to.manual_tracks->subtitles = std::move(like);
    } else {
      to.manual_tracks->subtitles.reset();
    }
  }
  if (track && *track < kExternalSubtitleBase) {
    const std::int64_t position = std::max<std::int64_t>(to.session.view().position_us, 0);
    to.session.command(cmd::Seek{.target_us = position, .exact = true});
  }
  to.ui.set_tracks(to.pipeline.tracks());
  to.session.set_tracks(to.pipeline.describe());
  to.ui.controls().notify(
      track ? i18n::ui_tr_format("Subtitles: {}", label_of(to.pipeline.tracks().subtitles, *track))
            : i18n::ui_tr(("Subtitles off")),
      now_us);
}

// --- Réglages en direct ---

// B08-14 : la finition (filtre final, débandage, netteté) se pose une fois, même quand plusieurs changent.
void apply_finish(Chain& to, const PlaySettings& wanted, std::int64_t now_us) {
  const PlaySettings& r = to.running;
  const bool sharpness = wanted.sharpness != r.sharpness;
  const bool filter = wanted.final_scaler != r.final_scaler || wanted.deband != r.deband;
  if (wanted.grain != r.grain) {
    to.screen.set_grain(wanted.grain);
    to.ui.controls().notify(i18n::ui_tr_format("Film grain: {} %", wanted.grain), now_us);
  }
  if (!sharpness && !filter) return;
  to.screen.set_finish(wanted.final_scaler, wanted.deband, wanted.sharpness);
  Controls& controls = to.ui.controls();
  if (sharpness) controls.notify(i18n::ui_tr_format("Sharpness: {} %", wanted.sharpness), now_us);
  if (filter) {
    to.live.set_deband_source(wanted.deband);
    controls.notify(i18n::ui_tr_format("Scaler: {}, deband {}", label(wanted.final_scaler),
                                       wanted.deband ? i18n::tr("on") : i18n::tr("off")),
                    now_us);
  }
}

// C08-10 : l'interpolation demandée est refusée pour la séance et ce fichier (StageMemory) : la rallumer
// rouvrirait la chaîne (écran « Chargement », seek) pour la voir refusée de nouveau ; un avis à la place.
// « Réessayer » du panneau l'oublie.
// La source hors des cadences d'anime (source_fit.h) : la réouverture la laisserait aussi sans interpolation.
bool motion_held_off(Chain& to, const PlaySettings& wanted, std::int64_t now_us) {
  if (!to.opened.rife_loaded && motion_off_for_rate(wanted, to.opened.source_fps)) {
    to.ui.controls().notify(
        i18n::ui_tr_format("Interpolation off: {:.2f} fps is not an anime frame rate", to.opened.source_fps),
        now_us);
    return true;
  }
  if (wanted.rife_factor < 2 || to.opened.rife_loaded || to.stages == nullptr ||
      !to.stages->holds(ChainStage::Motion, to.file))
    return false;
  to.ui.controls().notify(i18n::ui_tr("Smoothing unavailable: playing without it"), now_us);
  return true;
}

// Le multiplicateur changé en direct. C08-10 : l'interpolation refusée à l'ouverture ne tourne pas ; un autre
// facteur n'y change rien, le panneau garde « Réessayer ».
void apply_factor(Chain& to, const PlaySettings& wanted, std::int64_t now_us) {
  Controls& controls = to.ui.controls();
  if (wanted.rife_factor >= 2 && !to.opened.rife_loaded) {
    log_channel("app")->info("interpolation {} demandée, aucun moteur chargé",
                             factor_text(factor_of(wanted)));
    controls.notify(i18n::ui_tr("Smoothing unavailable: playing without it"), now_us);
    return;
  }
  log_channel("app")->info("interpolation en direct : {}", factor_text(factor_of(wanted)));
  to.live.set_rife_factor(factor_of(wanted));
  controls.notify(wanted.rife_factor >= 2
                      ? i18n::ui_tr_format("Interpolation {}", factor_text(factor_of(wanted)))
                      : i18n::ui_tr(("Interpolation off")),
                  now_us);
}

namespace {

// Les choix de l'interpolation qui passent en direct : poses gardées, moins de passes sur les paires fortes.
void apply_live_motion(Chain& to, const PlaySettings& wanted, std::int64_t now_us) {
  const PlaySettings& r = to.running;
  Controls& controls = to.ui.controls();
  if (wanted.keep_poses != r.keep_poses) {
    // « Lisser les dessins tenus » l'emporte sur les poses ; il recharge la chaîne, qui les reprend alors.
    to.live.set_keep_poses(wanted.keep_poses && !smooth_drawings_requested(r));
    controls.notify(wanted.keep_poses ? i18n::ui_tr(("Keep poses: on")) : i18n::ui_tr(("Keep poses: off")),
                    now_us);
  }
  if (wanted.steady_pacing != r.steady_pacing) {
    to.live.set_steady_pacing(wanted.steady_pacing);
    controls.notify(wanted.steady_pacing ? i18n::ui_tr("Frame pacing: steady")
                                         : i18n::ui_tr("Frame pacing: highest rate"),
                    now_us);
  }
  if (wanted.strong_middle != r.strong_middle) {
    to.live.set_strong_middle(wanted.strong_middle);
    controls.notify(wanted.strong_middle ? i18n::ui_tr("Reuse the middle frame on long pans: on")
                                         : i18n::ui_tr("Reuse the middle frame on long pans: off"),
                    now_us);
  }
}

// Grade et finition agissent sur l'image tenue : sans cette demande, en pause (ou entre deux images neuves)
// rien ne la recomposerait et le réglage n'apparaîtrait qu'au mouvement suivant. La réduction, et le grade ou
// le débandage faits avant l'anneau, demandent en pause que la chaîne la recalcule.
void show_held(Chain& to, const PlaySettings& wanted, std::int64_t now_us) {
  const PlaySettings& r = to.running;
  if (wanted.downscale != r.downscale || grade_changed(wanted, r) || wanted.deband != r.deband) {
    to.session.refresh_held(now_us, wanted.downscale != r.downscale);
  } else if (wanted.final_scaler != r.final_scaler || wanted.sharpness != r.sharpness ||
             wanted.grain != r.grain) {
    to.session.request_present();
  }
}

}  // namespace

// Réglages en direct du menu des paramètres : RIFE, réduction, HDR, son, statistiques.
void apply_live(Chain& to, const PlaySettings& wanted, std::int64_t now_us) {
  PlaySettings& r = to.running;
  Controls& controls = to.ui.controls();
  i18n::set_language(interface_language(wanted.language));
  if (factor_of(wanted) != factor_of(r)) apply_factor(to, wanted, now_us);
  if (wanted.rife_auto != r.rife_auto) {
    if (wanted.rife_auto) controls.notify(i18n::ui_tr("Interpolation: Auto"), now_us);
  }
  if (to.header_text && (factor_of(wanted) != factor_of(r) || wanted.downscale != r.downscale ||
                         wanted.hdr_native != r.hdr_native)) {
    to.session.set_header({to.header_text(wanted)});
  }
  apply_live_motion(to, wanted, now_us);
  if (wanted.downscale != r.downscale) {
    log_channel("app")->info("réduction en direct : {}", label(wanted.downscale));
    to.live.set_reduction(reduction_of(wanted.downscale));
    controls.notify(i18n::ui_tr_format("Downscale: {}", label(wanted.downscale)), now_us);
  }
  if (!same_look_files(wanted, r)) {
    start_looks(to, wanted);  // lues en fond, posées au tour suivant (tend_looks)
  }
  const bool grade_moved = grade_changed(wanted, r);
  if (grade_moved) {
    // SDR ou HDR en direct : la swapchain change d'espace de couleur à la présentation suivante.
    if (wanted.hdr_native != r.hdr_native) to.screen.set_sdr_output(!wanted.hdr_native);
    set_grade(to, wanted);
    to.black_dirty = true;
    to.session.set_output(output_text(to.screen, wanted, to.source_hdr));
    if (wanted.grade != r.grade)
      controls.notify(wanted.grade ? i18n::ui_tr("Grade on") : i18n::ui_tr("Grade off"), now_us);
  }
  apply_finish(to, wanted, now_us);
  if (wanted.audio_delay_ms != r.audio_delay_ms) {
    to.session.command(cmd::SetAudioDelay{.delay_us = std::int64_t{wanted.audio_delay_ms} * 1000});
    controls.notify(i18n::ui_tr_format("Audio delay: {} ms", wanted.audio_delay_ms), now_us);
  }
  if (wanted.display_sync != r.display_sync) to.session.set_display_sync(wanted.display_sync);
  if (wanted.video_latency_ms != r.video_latency_ms)
    to.session.set_video_latency(std::int64_t{wanted.video_latency_ms} * 1000);
  if (wanted.stats != r.stats) to.session.set_stats(wanted.stats);
  if (wanted.stats.pairs != r.stats.pairs) {
    log_channel("app")->info("débogage des paires : {}", wanted.stats.pairs ? "allumé" : "éteint");
    to.live.set_pair_marks(wanted.stats.pairs);
  }
  if (wanted.oled_care != r.oled_care || wanted.steady_cadence != r.steady_cadence ||
      wanted.oled_black != r.oled_black)
    apply_oled_care(to, wanted);
  if (wanted.subtitle_delay_ms != r.subtitle_delay_ms) {
    to.session.set_subtitle_delay(std::int64_t{wanted.subtitle_delay_ms} * 1000);
    controls.notify(i18n::ui_tr_format("Subtitle delay: {} ms", wanted.subtitle_delay_ms), now_us);
  }
  if (wanted.subtitle_scale != r.subtitle_scale) {
    to.session.set_subtitle_scale(wanted.subtitle_scale);
    controls.notify(i18n::ui_tr_format("Subtitle size: {} %", std::lround(wanted.subtitle_scale * 100.0F)),
                    now_us);
  }
  show_held(to, wanted, now_us);
  r = wanted;
  r.volume = controls.volume();
  to.ui.set_running(r);
  to.dirty = true;
}

// Raccourcis Ctrl+G, Ctrl+I, Ctrl+0 : la chaîne voulue, en direct si elle le permet.
void switch_chain(Chain& to, const PlaySettings& wanted, std::int64_t now_us) {
  const Change change = change_between(to.running, wanted, to.opened.rife_loaded, &to.opened);
  if (change.cost == ChangeCost::Reopen) {
    to.reopen = wanted;
  } else if (change.cost == ChangeCost::Live) {
    apply_live(to, wanted, now_us);
  }
}

// --- Réouvertures : moteurs, relance, épisode voisin, fichier glissé ---

// « Appliquer » du panneau, ou des réglages directs qui ne tiennent pas dans la chaîne ouverte : le panneau
// ne livre en direct que ce qui y tient, ce garde-fou rouvre si un autre chemin en sortait (A08-03).
bool must_reopen(const Chain& to, const ApplySettings& apply) {
  return apply.reopen || !fits(to.opened, apply.settings);
}

// Onglet Moteurs : la chaîne se ferme pour changer de moteur ou relancer l'assistant, puis se rouvre avec
// les mêmes réglages au même endroit.
void ask_engines(Chain& to, EngineChange request) {
  log_channel("app")->info("moteurs : {}", std::holds_alternative<UseEngine>(request)
                                               ? "changement du moteur des réseaux"
                                               : "assistant relancé");
  if (std::holds_alternative<OpenWizard>(request)) to.ui.close_settings();
  to.engines = request;
  to.reopen = to.running;
}

// « Appliquer (relance le lecteur) » : la chaîne se ferme, play.toml s'écrit, puis le lecteur se relance sur
// cette vidéo, à cet instant (player.cpp).
void ask_restart(Chain& to, const PlaySettings& settings) {
  log_channel("app")->info("paramètres : le lecteur se relance pour les appliquer");
  to.ui.close_settings();
  to.restart = true;
  to.reopen = settings;
}

}  // namespace

// L'épisode voisin dans le dossier. Hors du thread de la fenêtre, borné comme la fin d'épisode : un dossier
// sur un NAS lent ou endormi ne fige pas l'image ni l'interface le temps du parcours.
void step_episode(Chain& to, int direction, std::int64_t now_us) {
  Controls& controls = to.ui.controls();
  constexpr std::chrono::milliseconds kFolderLimit{5000};
  auto searched = run_pumped_for<std::optional<std::filesystem::path>>(
      "next-episode", kFolderLimit, true,
      [file = to.file, direction] { return sibling_episode(file, direction); });
  if (!searched) {
    log_channel("app")->warn("épisode voisin : {}", searched.error().detail);
    controls.notify(i18n::ui_tr("The folder does not answer"), now_us);
    return;
  }
  const std::optional<std::filesystem::path> neighbour = std::move(*searched);
  if (!neighbour) {
    controls.notify(direction > 0 ? i18n::ui_tr("No next episode in this folder")
                                  : i18n::ui_tr("No previous episode in this folder"),
                    now_us);
    return;
  }
  log_channel("app")->info("épisode {} : {}", direction > 0 ? "suivant" : "précédent",
                           file_for_log(*neighbour));
  to.next_file = *neighbour;
  to.reopen = to.running;
}

void take_drop(Chain& to, const Dropped& drop, std::int64_t now_us) {
  const std::string name = onnx::utf8_path(drop.path.filename());
  if (drop.kind == DropKind::Video && same_video_file(drop.path, to.file)) {
    // La vidéo en cours, glissée ou transmise encore une fois : rouvrir la chaîne ne changerait rien.
    log_channel("app")->info("fichier glissé déjà en lecture, ignoré : {}", name);
    return;
  }
  if (drop.kind == DropKind::Video) {  // une autre vidéo : la chaîne se ferme pour elle
    log_channel("app")->info("fichier glissé : {}", name);
    to.next_file = drop.path;
    to.reopen = to.running;
    return;
  }
  if (drop.kind == DropKind::Subtitles) {
    auto added = to.pipeline.add_subtitle_file(drop.path);
    if (added) {
      if (to.dropped_subtitles != nullptr) to.dropped_subtitles->push_back(drop.path);
      switch_subtitles(to, *added, now_us);
      return;
    }
    // B08-11 : des sous-titres illisibles ne sont pas « ni une vidéo ni des sous-titres » ; la raison va au
    // journal.
    log_channel("app")->warn("sous-titres glissés refusés : {} ({})", name, added.error().detail);
    to.ui.controls().notify(
        i18n::ui_tr_format("Subtitles refused ({}): {}", visible_error(added.error()), name), now_us);
    return;
  }
  log_channel("app")->info("fichier glissé refusé : {}", name);
  to.ui.controls().notify(i18n::ui_tr_format("Not a video or subtitles: {}", name), now_us);
}

void carry_session(Chain& to, StageMemory* stages, std::vector<std::filesystem::path>& dropped,
                   std::optional<std::optional<int>> wanted, ManualTracks* manual) {
  to.stages = stages;
  to.manual_tracks = manual;
  to.dropped_subtitles = &dropped;
  std::erase_if(*to.dropped_subtitles, [&](const std::filesystem::path& file) {
    auto added = to.pipeline.add_subtitle_file(file);
    if (!added) {
      log_channel("app")->warn("sous-titres glissés, à la réouverture : {}", added.error().detail);
      return true;
    }
    if (wanted && *wanted == *added && to.pipeline.select_subtitles(*added)) to.session.set_subtitles(true);
    return false;
  });
  to.ui.set_tracks(to.pipeline.tracks());
  to.session.set_tracks(to.pipeline.describe());
}

// --- Actions de l'utilisateur ---

namespace {

void start_calibration(Chain& to) {
  log_channel("app")->info("banc demandé : la lecture se ferme pendant la calibration");
  to.ui.close_settings();
  to.calibrate = true;
  to.reopen = to.running;
}

// « Réessayer » (décision 10) : les étages refusés sont oubliés, la chaîne se rouvre telle qu'elle est
// demandée.
void retry_stages(Chain& to) {
  log_channel("app")->info("réessayer : les étages refusés sont oubliés, la chaîne se rouvre");
  if (to.stages != nullptr) to.stages->forget();
  to.ui.close_settings();
  to.reopen = to.running;
}

// Le bouton « précédent » de la barre : au début de l'épisode s'il a joué plus de 3 s, sinon l'épisode
// d'avant, comme une piste de lecteur audio. Maj+N va toujours à l'épisode d'avant.
void step_episode_from(Chain& to, const StepEpisode& step, std::int64_t now_us) {
  if (const ControlsView view = to.session.view();
      step.restart_first && step.direction < 0 && view.position_us > kChapterRestartUs) {
    to.session.command(Command{cmd::Seek{.target_us = 0}});
    to.ui.controls().activity(now_us);
    to.ui.controls().notify(i18n::ui_tr("Start of the episode"), now_us);
    return;
  }
  step_episode(to, step.direction, now_us);
}

// Chapitre voisin ; aux bords, le début ou la fin de l'épisode.
void step_chapter(Chain& to, int direction, std::int64_t now_us) {
  const ControlsView view = to.session.view();
  const auto target = chapter_step_target(view.chapters, view.position_us, view.duration_us, direction);
  if (!target) return;
  to.session.command(Command{cmd::Seek{.target_us = *target}});
  Controls& controls = to.ui.controls();
  controls.activity(now_us);
  const auto chapter = chapter_at(view.chapters, *target);
  if (view.duration_us > 0 && *target >= view.duration_us) {
    controls.notify(i18n::ui_tr("End of the episode"), now_us);
  } else if (chapter && view.chapters[*chapter].start_us == *target) {
    controls.notify(chapter_label(view.chapters, *chapter), now_us);
  } else {
    controls.notify(i18n::ui_tr("Start of the episode"), now_us);
  }
}

// Un autre fichier à ouvrir (accueil, glisser-déposer, épisode choisi) : la chaîne se rouvre avec lui.
void play_file(Chain& to, const PlayFile& play) {
  log_channel("app")->info("lecture de {}", file_for_log(play.file));
  to.next_file = play.file;
  to.next_start_us = play.start_us;
  to.next_paused = play.paused;
  to.reopen = to.running;
}

}  // namespace

// Une action du clavier ou de l'interface. La barre paraît aussi après un seek au clavier.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
void apply(const Input& input, Chain& to, std::int64_t now_us) {
  Session& session = to.session;
  PlaceboScreen& screen = to.screen;
  Controls& controls = to.ui.controls();
  const auto volume_changed = [&] {
    to.running.volume = controls.volume();
    to.ui.set_running(to.running);
    to.dirty = true;
    controls.notify(volume_text(controls), now_us);
  };
  std::visit(
      Overloaded{
          [&](const Command& command) {
            if (std::holds_alternative<cmd::ToggleGrade>(command)) {
              PlaySettings wanted = to.running;
              wanted.grade = !wanted.grade;
              keep_for_file(to, true, false);
              switch_chain(to, wanted, now_us);
              return;
            }
            if (std::holds_alternative<cmd::ToggleInterpolation>(command)) {
              PlaySettings wanted = to.running;
              keep_for_file(to, false, true);
              std::tie(wanted.rife_factor, wanted.rife_factor_den) =
                  toggled_interpolation(wanted.rife_factor, wanted.rife_factor_den, to.kept.rife);
              if (!motion_held_off(to, wanted, now_us)) switch_chain(to, wanted, now_us);
              return;
            }
            if (std::holds_alternative<cmd::ProcessingOff>(command)) {  // B08-05 : SPAN et finition restent
              PlaySettings wanted = to.running;
              wanted.grade = false;
              wanted.rife_factor = 0;
              keep_for_file(to, true, true);
              switch_chain(to, wanted, now_us);
              return;
            }
            if (std::holds_alternative<cmd::StepFrame>(command)) controls.activity(now_us);
            if (std::holds_alternative<cmd::TogglePause>(command)) {
              log_channel("app")->info("action : {}", session.paused() ? "lecture" : "pause");
            } else if (const auto* seek = std::get_if<cmd::Seek>(&command)) {
              log_channel("app")->info("action : seek {}{}", format_position(seek->target_us),
                                       seek->exact ? "" : " (point clé)");
            }
            session.command(command);
            if (std::holds_alternative<cmd::SeekRelative>(command)) controls.activity(now_us);
            if (std::holds_alternative<cmd::SetVolume>(command)) {  // curseur de la barre
              to.running.volume = controls.volume();
              to.ui.set_running(to.running);
              to.dirty = true;
            }
            if (std::holds_alternative<cmd::ToggleOsd>(command)) {
              to.running.stats.all = session.stats_settings().all;
              to.ui.set_running(to.running);
              to.dirty = true;
              controls.notify(
                  to.running.stats.all ? i18n::ui_tr("Statistics shown") : i18n::ui_tr("Statistics hidden"),
                  now_us);
            }
          },
          [&](const ToggleFullscreen&) { session.toggle_fullscreen(); },
          [&](const LeaveFullscreen&) {
            if (to.ui.settings_open()) {
              to.ui.close_settings();
            } else if (screen.fullscreen()) {
              session.toggle_fullscreen();
            }
          },
          [&](const ToggleMute&) {
            session.command(Command{controls.toggle_mute()});
            volume_changed();
          },
          [&](const SubtitleDelayStep& step) {
            PlaySettings wanted = to.running;
            if (step.audio) {
              wanted.audio_delay_ms = std::clamp(wanted.audio_delay_ms + step.delta_ms,
                                                 limits::kAudioDelayMs.lo, limits::kAudioDelayMs.hi);
            } else {
              wanted.subtitle_delay_ms = std::clamp(wanted.subtitle_delay_ms + step.delta_ms,
                                                    limits::kSubtitleDelayMs.lo, limits::kSubtitleDelayMs.hi);
            }
            apply_live(to, wanted, now_us);
          },
          [&](const VolumeStep& step) {
            session.command(Command{controls.step_volume(step.delta)});
            volume_changed();
          },
          [&](const SelectAudio& select) { switch_audio(to, select.track, now_us); },
          [&](const SelectSubtitles& select) { switch_subtitles(to, select.track, now_us); },
          [&](const CycleAudio&) {
            if (auto next = next_audio(to.pipeline.tracks())) switch_audio(to, *next, now_us);
          },
          [&](const CycleSubtitles&) { switch_subtitles(to, next_subtitle(to.pipeline.tracks()), now_us); },
          [&](const StepEpisode& step) { step_episode_from(to, step, now_us); },
          [&](const PlayFile& play) { play_file(to, play); },
          [&](const TakeScreenshot& shot) { screen.screenshot_next(shot.subtitles); },
          [&](const SkipCredits&) {
            const ControlsView view = session.view();
            // P3.82 : seulement dans un chapitre de générique, jamais un saut à l'aveugle.
            const auto credits = credits_skip_target(view.chapters, view.position_us, view.duration_us);
            if (!credits) {
              controls.notify(i18n::ui_tr("No credits chapter here"), now_us);
              return;
            }
            std::int64_t target = *credits;
            controls.notify(skipped_toast(view), now_us);
            if (view.duration_us > 0) target = std::min(target, view.duration_us);
            session.command(Command{cmd::Seek{.target_us = target}});
            controls.activity(now_us);
          },
          [&](const StepChapter& step) { step_chapter(to, step.direction, now_us); },
          [&](const ToggleRemainingTime&) {
            PlaySettings wanted = to.running;
            wanted.remaining_time = !wanted.remaining_time;
            apply_live(to, wanted, now_us);
          },
          [&](const ToggleSettings&) { to.ui.toggle_settings(); },
          [&](const ApplySettings& apply) {
            // Le menu qui change un de ces réglages le choisit pour de bon ; sinon le raccourci reste.
            if (apply.settings.grade != to.running.grade) to.kept.grade.reset();
            if (apply.settings.rife_factor != to.running.rife_factor ||
                apply.settings.rife_factor_den != to.running.rife_factor_den)
              to.kept.rife.reset();
            if (must_reopen(to, apply)) {
              // Le raccourci de séance tient, play.toml n'en garde rien (Player::kept, A08-04).
              log_channel("app")->info("paramètres : réouverture de la chaîne");
              to.reopen = apply.settings;
            } else {
              apply_live(to, apply.settings, now_us);
            }
          },
          [&](const RestartPlayer& restart) { ask_restart(to, restart.settings); },
          [&](const UseEngine& use) { ask_engines(to, use); },
          [&](const OpenWizard& open) { ask_engines(to, open); },
          [&](const StartExport& start) {
            log_channel("app")->info("export demandé : la lecture se ferme pendant l'export");
            to.ui.close_settings();
            to.export_job = start.job;
            // P3.90 : les pistes et le délai audio de la lecture passent dans le fichier.
            const TrackMenu& tracks = to.pipeline.tracks();
            to.export_job->copies = {.audio = tracks.audio_selected.value_or(-1),
                                     .subtitle = tracks.subtitle_selected.value_or(-1) < kExternalSubtitleBase
                                                     ? tracks.subtitle_selected.value_or(-1)
                                                     : -1,
                                     .subtitles_off = !tracks.subtitle_selected,
                                     .audio_delay_us = std::int64_t{to.running.audio_delay_ms} * 1000};
            to.reopen = to.running;
          },
          [&](const StartCalibration&) { start_calibration(to); },
          [&](const RetryStages&) { retry_stages(to); }},
      input);
}

// --- Bilan de fin (--stats) ---

void log_summary(const Session& session) {
  const FrameStats& stats = session.stats();
  log_channel("app")->info(
      "fin : {} images neuves, {} présentations, {} sautées, {} manquées, {} sans interpolation à "
      "dessein (coupes, dessins tenus), {} jetées au seek, {} sans sous-titres en attente ; "
      "temps par image médian {} (σ {}), p95 {} ; retard p95 {} ; composition médiane {}",
      stats.new_frames, stats.presents, stats.dropped, stats.missing, stats.uninterpolated, stats.stale,
      stats.subtitle_gaps, format_ms(stats.all_interval.median()),
      format_ms(static_cast<std::int64_t>(stats.all_interval.stddev())),
      format_ms(stats.all_interval.percentile(95)), format_ms(stats.all_lag.percentile(95)),
      format_ms(stats.all_render.median()));
  if (stats.ui_wait.count() > 0)
    log_channel("app")->info("interface : changement présenté en {} (médiane), p95 {}, au pire {}",
                             format_ms(stats.ui_wait.median()), format_ms(stats.ui_wait.percentile(95)),
                             format_ms(stats.ui_wait.percentile(100)));
  if (const std::string range = take_gpu_range_text(); !range.empty()) log_channel("app")->info("{}", range);
}

}  // namespace kirari::app::play
