// The user's actions on the open chain (the contract is in chain.h): session shortcuts, tracks, live settings
// from the menu, reopenings (engines, restart, neighbouring episode, dropped file) and the end-of---stats
// summary.
#include "app/play/live/chain.h"

#include <algorithm>
#include <array>
#include <format>
#include <utility>
#include <variant>

#include "app/play/i18n/i18n.h"
#include "app/play/live/chain_setup.h"
#include "app/play/live/motion_cut.h"
#include "app/play/player/gpu_telemetry.h"
#include "app/play/screen/host_facts.h"
#include "app/play/screen/look_catalog.h"
#include "app/play/session/chapters.h"
#include "app/play/session/present_stats.h"
#include "app/play/settings/settings_options.h"
#include "app/play/ui/chain_labels.h"
#include "app/play/ui/visible_error.h"
#include "audio/devices.h"
#include "chain/plan/source_fit.h"
#include "core/clock.h"
#include "core/log.h"
#include "core/overloaded.h"
#include "core/utf8_path.h"
#include "subs/subtitle_track.h"

namespace kirari::app::play {

// --- Helpers ---

namespace {

using core::Overloaded;

std::string label_of(const std::vector<TrackEntry>& entries, int track) {
  const auto found = std::ranges::find(entries, track, &TrackEntry::index);
  return found != entries.end() ? found->label : i18n::tr_format("track {}", track);
}

}  // namespace

double fps_of(const media::Rational& rate) {
  return rate.den > 0 ? static_cast<double>(rate.num) / static_cast<double>(rate.den) : 0.0;
}

// --- Session shortcuts ---

MotionRate motion_rate(const PlaySettings& settings) {
  return {.factor = settings.rife_factor, .den = settings.rife_factor_den, .automatic = settings.rife_auto};
}

void set_motion_rate(PlaySettings& settings, const MotionRate& rate) {
  settings.rife_factor = rate.factor;
  settings.rife_factor_den = rate.den;
  settings.rife_auto = rate.automatic;
}

namespace {

PlaySettings without_shortcuts(const KeptChoices& kept, PlaySettings settings) {
  if (kept.grade) settings.grade = *kept.grade;
  if (kept.rife) set_motion_rate(settings, *kept.rife);
  return settings;
}

}  // namespace

PlaySettings with_kept_choices(const KeptChoices& kept, PlaySettings settings) {
  settings = without_shortcuts(kept, std::move(settings));
  if (kept.fit) {
    const ChainSettings chain = without_source_fit(settings, *kept.fit);
    settings = with_chain(std::move(settings), chain);
  }
  return settings;
}

void keep_shortcut(KeptChoices& kept, const PlaySettings& running, const PlaySettings& wanted, bool grade,
                   bool motion) {
  // Pressed again, it comes back to play.toml: the next videos follow the file.
  const auto choice = [](bool now, bool asked, bool filed) -> std::optional<bool> {
    if (asked != now && asked == filed) return std::nullopt;
    return asked;
  };
  if (grade) {
    if (!kept.grade) kept.grade = running.grade;
    kept.shortcuts.grade = choice(running.grade, wanted.grade, *kept.grade);
  }
  if (motion) {
    if (!kept.rife) kept.rife = motion_rate(running);
    kept.shortcuts.motion = choice(running.rife_factor >= 2, wanted.rife_factor >= 2, kept.rife->factor >= 2);
  }
}

PlaySettings with_shortcuts(KeptChoices& kept, const ShortcutChoices& shortcuts, PlaySettings settings) {
  // Kept even where they change nothing (a 60 fps source): the video after may need them.
  kept.shortcuts = shortcuts;
  if (shortcuts.grade && *shortcuts.grade != settings.grade)
    kept.grade = std::exchange(settings.grade, *shortcuts.grade);
  if (shortcuts.motion && *shortcuts.motion != (settings.rife_factor >= 2)) {
    kept.rife = motion_rate(settings);
    set_motion_rate(settings, toggled_interpolation(*kept.rife, std::nullopt));
  }
  return settings;
}

void follow_menu(KeptChoices& kept, const PlaySettings& running, const PlaySettings& wanted) {
  // The menu that changes one of these settings chooses it for good; otherwise the shortcut stays.
  if (wanted.grade != running.grade) {
    kept.grade.reset();
    kept.shortcuts.grade.reset();
  }
  if (motion_rate(wanted) != motion_rate(running)) {
    kept.rife.reset();
    kept.shortcuts.motion.reset();
  }
  // A preset that gives this video the same chain applies live: it is the one Custom would leave.
  if (kept.fit && wanted.preset != Preset::Custom) kept.fit->preset = wanted.preset;
}

std::vector<std::string> options_left(const KeptChoices& kept, PlaySettings running,
                                      const PlaySettings& started, const PlayOptions& options) {
  return options_left(without_shortcuts(kept, std::move(running)), started, options);
}

void set_live_picture(LiveSettings& live, const PlaySettings& settings) {
  live.set_reduction(reduction_of(settings.downscale));
  live.set_deband_source(settings.deband);
  set_live_motion(live, settings);
}

namespace {

// What recomposes the grade: a single list for applying the grade and for recomposing while paused.
bool grade_changed(const PlaySettings& a, const PlaySettings& b) {
  return a.grade != b.grade || a.grade_values != b.grade_values || a.hdr_native != b.hdr_native ||
         a.true_hdr_peak != b.true_hdr_peak || a.oled_black != b.oled_black ||
         a.oled_black_steps != b.oled_black_steps || a.look_contrast != b.look_contrast ||
         a.look_highlight != b.look_highlight || a.white_level != b.white_level;
}

}  // namespace

MotionRate toggled_interpolation(const MotionRate& now, const std::optional<MotionRate>& kept) {
  if (now.factor >= 2) return {.factor = 0, .den = now.den, .automatic = now.automatic};
  if (kept && kept->factor >= 2) return *kept;
  return {.factor = kAutoFactor, .den = 1, .automatic = true};
}

namespace {

// What the screen says after "Skip": the credits skipped, according to the chapter one was in.
i18n::Translated skipped_toast(const ControlsView& view) {
  const auto here = chapter_at(view.chapters, view.chapter_us());
  switch (here ? chapter_kind(view.chapters, *here) : ChapterKind::Other) {
    case ChapterKind::Opening:
      return i18n::ui_tr("Opening skipped");
    case ChapterKind::Ending:
      return i18n::ui_tr("Ending skipped");
    default:
      return i18n::ui_tr("Credits skipped");
  }
}

// --- Tracks ---

// Audio track: the bridge switches track at the epoch of the following seek, at the current position.
void switch_audio(Chain& to, int track, std::int64_t now_us) {
  if (to.pipeline.tracks().audio_selected == track) return;
  const std::int64_t position = to.session.shown_target_us();
  auto switched = to.pipeline.select_audio(track, to.session.epoch() + 1, [&] {
    to.session.command(cmd::Seek{.target_us = position, .exact = true});
  });
  if (!switched) {
    log_channel("app")->warn("audio track {}: {}", track, switched.error().detail);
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

// Subtitles: subs takes the new track, a seek to the current position reads its packets again. An external
// file is read whole: no seek, the frame does not jump.
void switch_subtitles(Chain& to, std::optional<int> track, std::int64_t now_us) {
  if (to.pipeline.tracks().subtitle_selected == track) return;
  auto switched = to.pipeline.select_subtitles(track);
  if (!switched) {
    log_channel("app")->warn("subtitles: {}", switched.error().detail);
    to.ui.controls().notify(i18n::ui_tr("Subtitle track refused"), now_us);
    return;
  }
  to.session.set_subtitles(track.has_value());
  // Turned off: the rule applies everywhere; a track without a language is not recognized elsewhere, the
  // presets take over again at the next video.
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
    to.session.command(cmd::Seek{.target_us = to.session.shown_target_us(), .exact = true});
  }
  to.ui.set_tracks(to.pipeline.tracks());
  to.session.set_tracks(to.pipeline.describe());
  to.ui.controls().notify(
      track ? i18n::ui_tr_format("Subtitles: {}", label_of(to.pipeline.tracks().subtitles, *track))
            : i18n::ui_tr(("Subtitles off")),
      now_us);
}

// --- Live settings ---

// The finishing (final filter, debanding, sharpening) is applied once, even when several change.
void apply_finish(Chain& to, const PlaySettings& wanted, std::int64_t now_us) {
  const PlaySettings& r = to.running;
  const bool sharpness = wanted.sharpness != r.sharpness;
  const bool filter = wanted.final_scaler != r.final_scaler || wanted.deband != r.deband;
  if (wanted.grain != r.grain) {
    to.screen.set_grain(wanted.grain);
    to.live.set_film_grain(wanted.grain > 0);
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

// The requested interpolation is refused for this chain (motion_refused): turning it back on would reopen the
// chain ("Loading" screen, seek) to see it refused again; a notice instead. The panel's "Retry" forgets it. A
// source outside the anime frame rates (source_fit.h): reopening would leave it without interpolation too.
bool motion_held_off(Chain& to, const PlaySettings& wanted, std::int64_t now_us) {
  if (!to.opened.rife_loaded && motion_off_for_rate(wanted, to.opened.source_fps)) {
    to.ui.controls().notify(
        i18n::ui_tr_format("Interpolation off: {:.2f} fps is not an anime frame rate", to.opened.source_fps),
        now_us);
    return true;
  }
  if (wanted.rife_factor < 2 || to.opened.rife_loaded || to.stages == nullptr ||
      !motion_refused(
          fit_upscaling(wanted, to.source_hdr), *to.stages, to.video.width, to.video.height, to.library,
          to.file,
          {.display_hz = display_refresh_hz(to.screen.window()), .source_fps = to.opened.source_fps}))
    return false;
  to.ui.controls().notify(i18n::ui_tr("Interpolation unavailable: playing without it"), now_us);
  return true;
}

// What the screen says of the interpolation that now plays.
i18n::Translated motion_toast(const PlaySettings& s) {
  if (s.rife_factor < 2) return i18n::ui_tr("Interpolation off");
  if (s.rife_auto) return i18n::ui_tr("Interpolation: Auto");
  return i18n::ui_tr_format("Interpolation {}", factor_text(factor_of(s)));
}

// The multiplier changed live. An interpolation refused at opening does not run; another factor changes
// nothing, the panel keeps "Retry".
void apply_factor(Chain& to, const PlaySettings& wanted, std::int64_t now_us) {
  Controls& controls = to.ui.controls();
  if (wanted.rife_factor >= 2 && !to.opened.rife_loaded) {
    log_channel("app")->info("interpolation {} requested, no engine loaded", factor_text(factor_of(wanted)));
    controls.notify(i18n::ui_tr("Interpolation unavailable: playing without it"), now_us);
    return;
  }
  log_channel("app")->info("live interpolation: {}", factor_text(factor_of(wanted)));
  to.live.set_rife_factor(factor_of(wanted));
  controls.notify(motion_toast(wanted), now_us);
}

namespace {

// The interpolation choices that apply live: held poses, fewer passes on strong pairs.
void apply_live_motion(Chain& to, const PlaySettings& wanted, std::int64_t now_us) {
  const PlaySettings& r = to.running;
  Controls& controls = to.ui.controls();
  if (wanted.keep_poses != r.keep_poses) {
    // "Smooth held drawings" wins over the poses; it reloads the chain, which then takes them back.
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

// Grade and finishing act on the held frame: without this request, while paused (or between two new frames)
// nothing would recompose it and the setting would only appear at the next movement. The reduction, and the
// grade or debanding done before the ring, ask the chain to recompute it while paused; so does the grain that
// comes back from 0 %, which cannot go on a frame graded before the ring.
void show_held(Chain& to, const PlaySettings& wanted, std::int64_t now_us) {
  const PlaySettings& r = to.running;
  const bool grain_back = r.grain == 0 && wanted.grain != 0;
  if (wanted.downscale != r.downscale || grade_changed(wanted, r) || wanted.deband != r.deband ||
      grain_back) {
    to.session.refresh_held(now_us, wanted.downscale != r.downscale);
  } else if (wanted.final_scaler != r.final_scaler || wanted.sharpness != r.sharpness ||
             wanted.grain != r.grain || wanted.flash_guard != r.flash_guard) {
    to.session.request_present();
  }
}

// The report's facts after a live change: the settings and the chain that play now.
void note_live_facts(const Chain& to) {
  note_running_facts(to.running, to.header_text ? to.header_text(to.running) : std::string(), to.source_hdr);
}

}  // namespace

// Live settings from the settings menu: RIFE, reduction, HDR, sound, statistics.
void apply_live(Chain& to, const PlaySettings& wanted, std::int64_t now_us) {
  PlaySettings& r = to.running;
  Controls& controls = to.ui.controls();
  i18n::set_language(interface_language(wanted.language));
  if (factor_of(wanted) != factor_of(r))
    apply_factor(to, wanted, now_us);
  else if (wanted.rife_auto && !r.rife_auto)
    controls.notify(motion_toast(wanted), now_us);
  if (to.osd_lines) to.session.set_chain(to.osd_lines(wanted));
  if (wanted.language != r.language) {  // the statistics' lines written at opening
    to.session.set_tracks(to.pipeline.describe());
    to.session.set_output(output_text(to.screen, wanted, to.source_hdr));
  }
  apply_live_motion(to, wanted, now_us);
  if (wanted.downscale != r.downscale) {
    log_channel("app")->info("live downscale: {}", label(wanted.downscale));
    to.live.set_reduction(reduction_of(wanted.downscale));
    controls.notify(i18n::ui_tr_format("Downscale: {}", label(wanted.downscale)), now_us);
  }
  const bool grade_moved = grade_changed(wanted, r);
  if (grade_moved) {
    // SDR or HDR live: the swapchain changes colour space at the next present.
    if (wanted.hdr_native != r.hdr_native) {
      to.screen.set_sdr_output(!wanted.hdr_native);
      apply_looks(to.screen, wanted, to.luts_dir);
    }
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
    log_channel("app")->info("pair debugging: {}", wanted.stats.pairs ? "on" : "off");
    to.live.set_pair_marks(wanted.stats.pairs);
  }
  if (wanted.oled_care != r.oled_care || wanted.steady_cadence != r.steady_cadence ||
      wanted.oled_black != r.oled_black)
    apply_oled_care(to, wanted);
  if (wanted.subtitle_delay_ms != r.subtitle_delay_ms) {
    to.session.set_subtitle_delay(std::int64_t{wanted.subtitle_delay_ms} * 1000);
    controls.notify(i18n::ui_tr_format("Subtitle delay: {} ms", wanted.subtitle_delay_ms), now_us);
  }
  to.session.set_viewer_subtitles(viewer_subtitles(wanted));
  if (wanted.subtitle_scale != r.subtitle_scale) {
    controls.notify(i18n::ui_tr_format("Subtitle size: {} %", std::lround(wanted.subtitle_scale * 100.0F)),
                    now_us);
  }
  show_held(to, wanted, now_us);
  r = wanted;
  r.volume = controls.volume();
  to.ui.set_running(r);
  note_live_facts(to);
  to.dirty = true;
}

// Ctrl+G, Ctrl+I, Ctrl+0 shortcuts: the wanted chain, live if it allows it.
void switch_chain(Chain& to, const PlaySettings& wanted, std::int64_t now_us) {
  const Change change = change_between(to.running, wanted, to.opened.rife_loaded, &to.opened);
  if (change.cost == ChangeCost::Reopen) {
    to.reopen = wanted;
  } else if (change.cost == ChangeCost::Live) {
    apply_live(to, wanted, now_us);
  }
}

// --- Reopenings: engines, restart, neighbouring episode, dropped file ---

// The panel's "Apply", or direct settings that do not fit in the open chain: the panel only delivers live
// what fits there, this safeguard reopens if another path let one out.
bool must_reopen(const Chain& to, const ApplySettings& apply) {
  return apply.reopen || !fits(to.opened, apply.settings);
}

// Another engine, a calibration or "Retry": an interpolation cut for lack of a card is tried again.
void try_motion_again(Chain& to) {
  if (to.motion != nullptr) *to.motion = {};
}

// The settings of a cut interpolation still say on: Ctrl+I asks for it again, and the guard's next round
// brings it back (MotionGuard::held).
bool motion_asked_again(Chain& to, std::int64_t now_us) {
  if (to.motion == nullptr || !cut_holds(*to.motion, to.running)) return false;
  try_motion_again(to);
  to.ui.controls().notify(motion_toast(to.running), now_us);
  return true;
}

// Ctrl+I.
void toggle_motion(Chain& to, std::int64_t now_us) {
  if (motion_asked_again(to, now_us)) return;
  PlaySettings wanted = to.running;
  set_motion_rate(wanted, toggled_interpolation(motion_rate(wanted), to.kept.rife));
  if (motion_held_off(to, wanted, now_us)) {
    to.kept.shortcuts.motion.reset();  // refused for this video only: the next ones follow play.toml
    return;
  }
  keep_shortcut(to.kept, to.running, wanted, false, true);
  switch_chain(to, wanted, now_us);
}

// Engines tab: the chain closes to change engine or rerun the wizard, then reopens with the same settings at
// the same place.
void ask_engines(Chain& to, EngineChange request) {
  log_channel("app")->info("engines: {}", std::holds_alternative<UseEngine>(request) ? "network engine change"
                                                                                     : "wizard relaunched");
  if (std::holds_alternative<OpenWizard>(request)) to.ui.close_settings();
  try_motion_again(to);
  to.engines = request;
  to.reopen = to.running;
}

// "Apply (restarts the player)": the chain closes, play.toml is written, then the player restarts on this
// video, at this instant (player.cpp).
void ask_restart(Chain& to, const PlaySettings& settings) {
  log_channel("app")->info("parameters: the player restarts to apply them");
  to.ui.close_settings();
  to.restart = true;
  to.reopen = settings;
}

}  // namespace

void land_step(Chain& to, const EpisodeSearch::Step& step, std::int64_t now_us) {
  Controls& controls = to.ui.controls();
  if (!step.answered) {
    log_channel("app")->warn("neighbour episode: the folder does not answer");
    controls.notify(i18n::ui_tr("The folder does not answer"), now_us);
    return;
  }
  if (!step.file) {
    controls.notify(step.direction > 0 ? i18n::ui_tr("No next episode in this folder")
                                       : i18n::ui_tr("No previous episode in this folder"),
                    now_us);
    return;
  }
  // Its name only: the public report says neither the folder nor the user.
  log_channel("app")->info("{} episode: {}", step.direction > 0 ? "next" : "previous",
                           core::to_utf8(step.file->filename()));
  to.next_file = *step.file;
  to.reopen = to.running;
}

void take_drop(Chain& to, const Dropped& drop, std::int64_t now_us) {
  const std::string name = core::to_utf8(drop.path.filename());
  if (drop.kind == DropKind::Video) {  // another video: the chain closes for it
    log_channel("app")->info("dropped file: {}", name);
    to.next_file = drop.path;
    to.reopen = to.running;
    return;
  }
  if (drop.kind == DropKind::Subtitles) {
    auto added = to.pipeline.add_subtitle_file(drop.path);
    if (added) {
      if (to.dropped_subtitles != nullptr && !std::ranges::contains(*to.dropped_subtitles, drop.path))
        to.dropped_subtitles->push_back(drop.path);
      // Already on screen: read again, the file may have been corrected since.
      if (to.pipeline.tracks().subtitle_selected == *added)
        std::ignore = to.pipeline.select_subtitles(std::nullopt);
      switch_subtitles(to, *added, now_us);
      return;
    }
    // Unreadable subtitles are not "neither a video nor subtitles"; the reason goes to the log.
    log_channel("app")->warn("dropped subtitles refused: {} ({})", name, added.error().detail);
    to.ui.controls().notify(
        i18n::ui_tr_format("Subtitles refused ({}): {}", visible_error(added.error()), name), now_us);
    return;
  }
  log_channel("app")->info("dropped file refused: {}", name);
  to.ui.controls().notify(i18n::ui_tr_format("Not a video or subtitles: {}", name), now_us);
}

void land_subtitles(Chain& to, const SubtitleAdd::File& added, std::int64_t now_us) {
  if (added) {
    const bool script = subs::external_script(*added);
    take_drop(to, Dropped{.path = *added, .kind = script ? DropKind::Subtitles : DropKind::Other}, now_us);
    return;
  }
  log_channel("app")->warn("subtitles to add: {}", added.error().detail);
  to.ui.controls().notify(i18n::ui_tr_format("No subtitles added: {}", visible_error(added.error())), now_us);
}

void carry_session(Chain& to, StageMemory* stages, std::vector<std::filesystem::path>& dropped,
                   std::optional<std::optional<int>> wanted, ManualTracks* manual) {
  to.stages = stages;
  to.manual_tracks = manual;
  to.dropped_subtitles = &dropped;
  std::erase_if(*to.dropped_subtitles, [&](const std::filesystem::path& file) {
    auto added = to.pipeline.add_subtitle_file(file);
    if (!added) {
      log_channel("app")->warn("dropped subtitles, at reopening: {}", added.error().detail);
      return true;
    }
    if (wanted && *wanted == *added && to.pipeline.select_subtitles(*added)) to.session.set_subtitles(true);
    return false;
  });
  to.ui.set_tracks(to.pipeline.tracks());
  to.session.set_tracks(to.pipeline.describe());
}

// --- User actions ---

namespace {

// Only in a credits chapter, never a blind jump.
void skip_credits(Chain& to, std::int64_t now_us) {
  Controls& controls = to.ui.controls();
  const ControlsView view = to.session.view();
  const auto credits = credits_skip_target(view.chapters, view.chapter_us(), view.duration_us);
  if (!credits) {
    controls.notify(i18n::ui_tr("No credits chapter here"), now_us);
    return;
  }
  std::int64_t target = *credits;
  controls.notify(skipped_toast(view), now_us);
  if (view.duration_us > 0) target = std::min(target, view.duration_us);
  to.session.command(Command{cmd::Seek{.target_us = target}});
  controls.activity(now_us);
}

void ask_subtitles(Chain& to, const AddSubtitles& add, std::int64_t now_us) {
  if (to.subtitle_add == nullptr) return;
  if (!add.link) {
    to.subtitle_add->ask_file(to.screen.window(), to.file);
    return;
  }
  to.ui.controls().notify(i18n::ui_tr("Downloading the subtitles…"), now_us);
  to.subtitle_add->ask_link(*add.link, to.linked_subtitles);
}

void start_calibration(Chain& to) {
  log_channel("app")->info("bench requested: playback closes during the calibration");
  to.ui.close_settings();
  try_motion_again(to);
  to.calibrate = true;
  to.reopen = to.running;
}

// "Retry": the refused stages are forgotten, the chain reopens as it is requested; CUDA set aside by the
// verdict or a kept crash is tried again, its kept refusals forgotten.
void retry_stages(Chain& to) {
  log_channel("app")->info("retry: the refused stages are forgotten, the chain reopens");
  if (to.stages != nullptr) to.stages->forget();
  try_motion_again(to);
  if (to.retry_cuda) {
    to.retry_cuda();
    to.engines = UseEngine{.id = core::EngineId::Cuda};
  }
  to.ui.close_settings();
  to.reopen = to.running;
}

// The bar's "previous" button: to the start of the episode if it has played more than 3 s, otherwise the
// episode before, like a track in an audio player. Shift+N always goes to the episode before.
void step_episode_from(Chain& to, const StepEpisode& step, std::int64_t now_us) {
  if (const ControlsView view = to.session.view();
      step.restart_first && step.direction < 0 && view.position_us > kChapterRestartUs) {
    to.session.command(Command{cmd::Seek{.target_us = 0}});
    to.ui.controls().activity(now_us);
    to.ui.controls().notify(i18n::ui_tr("Start of the episode"), now_us);
    return;
  }
  if (to.episodes != nullptr) to.episodes->step(step.direction);  // land_step, once the folder answers
}

// Neighbouring chapter; at the edges, the start or the end of the episode.
void step_chapter(Chain& to, int direction, std::int64_t now_us) {
  const ControlsView view = to.session.view();
  const auto target = chapter_step_target(view.chapters, view.chapter_us(), view.duration_us, direction);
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

// A volume key: the volume changes and play.toml keeps it (dirty).
void apply_volume(const Input& key, Chain& to, std::int64_t now_us) {
  if (const auto volume = change_volume(to.ui.controls(), key, now_us)) to.session.command(Command{*volume});
  to.running.volume = to.ui.controls().volume();
  to.ui.set_running(to.running);
  to.dirty = true;
}

void step_delay(Chain& to, const SubtitleDelayStep& step, std::int64_t now_us) {
  PlaySettings wanted = to.running;
  if (step.audio) {
    wanted.audio_delay_ms =
        std::clamp(wanted.audio_delay_ms + step.delta_ms, limits::kAudioDelayMs.lo, limits::kAudioDelayMs.hi);
  } else {
    wanted.subtitle_delay_ms = std::clamp(wanted.subtitle_delay_ms + step.delta_ms,
                                          limits::kSubtitleDelayMs.lo, limits::kSubtitleDelayMs.hi);
  }
  apply_live(to, wanted, now_us);
}

}  // namespace

// A keyboard or interface action. The bar also appears after a keyboard seek.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
void apply(const Input& input, Chain& to, std::int64_t now_us) {
  Session& session = to.session;
  PlaceboScreen& screen = to.screen;
  Controls& controls = to.ui.controls();
  std::visit(
      Overloaded{
          [&](const Command& command) {
            if (std::holds_alternative<cmd::ToggleGrade>(command)) {
              PlaySettings wanted = to.running;
              wanted.grade = !wanted.grade;
              keep_shortcut(to.kept, to.running, wanted, true, false);
              switch_chain(to, wanted, now_us);
              return;
            }
            if (std::holds_alternative<cmd::ToggleInterpolation>(command)) {
              toggle_motion(to, now_us);
              return;
            }
            if (std::holds_alternative<cmd::ProcessingOff>(command)) {  // SPAN and finishing stay
              PlaySettings wanted = to.running;
              wanted.grade = false;
              wanted.rife_factor = 0;
              keep_shortcut(to.kept, to.running, wanted, true, true);
              switch_chain(to, wanted, now_us);
              return;
            }
            if (std::holds_alternative<cmd::StepFrame>(command)) controls.activity(now_us);
            if (std::holds_alternative<cmd::TogglePause>(command)) {
              // The bar fades in at a pause and out after the usual delay at a resume, rather than popping.
              if (session.paused()) {
                controls.resumed(now_us);
              } else {
                controls.activity(now_us);
              }
              log_channel("app")->info("action: {}", session.paused() ? "play" : "pause");
            } else if (const auto* seek = std::get_if<cmd::Seek>(&command)) {
              log_channel("app")->info("action: seek {}{}", format_position(seek->target_us),
                                       seek->exact ? "" : " (keyframe)");
            }
            session.command(command);
            if (std::holds_alternative<cmd::SeekRelative>(command)) controls.activity(now_us);
            if (std::holds_alternative<cmd::SetVolume>(command)) {  // the bar's slider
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
          [&](const ToggleMute& mute) { apply_volume(mute, to, now_us); },
          [&](const SubtitleDelayStep& step) { step_delay(to, step, now_us); },
          [&](const VolumeStep& step) { apply_volume(step, to, now_us); },
          [&](const SelectAudio& select) { switch_audio(to, select.track, now_us); },
          [&](const SelectSubtitles& select) { switch_subtitles(to, select.track, now_us); },
          [&](const AddSubtitles& add) { ask_subtitles(to, add, now_us); },
          [&](const CycleAudio&) {
            if (auto next = next_audio(to.pipeline.tracks())) switch_audio(to, *next, now_us);
          },
          [&](const CycleSubtitles&) { switch_subtitles(to, next_subtitle(to.pipeline.tracks()), now_us); },
          [&](const StepEpisode& step) { step_episode_from(to, step, now_us); },
          [&](const TakeScreenshot& shot) { screen.screenshot_next(shot.subtitles); },
          [&](const SkipCredits&) { skip_credits(to, now_us); },
          [&](const StepChapter& step) { step_chapter(to, step.direction, now_us); },
          [&](const ToggleRemainingTime&) {
            PlaySettings wanted = to.running;
            wanted.remaining_time = !wanted.remaining_time;
            apply_live(to, wanted, now_us);
          },
          [&](const ToggleSettings& menu) { to.ui.toggle_settings(menu); },
          [&](const ToggleConsole&) { to.ui.toggle_console(); },
          [&](const ApplySettings& apply) {
            follow_menu(to.kept, to.running, apply.settings);
            if (must_reopen(to, apply)) {
              // The session shortcut holds, play.toml keeps nothing of it (Player::kept).
              log_channel("app")->info("parameters: reopening the chain");
              to.reopen = apply.settings;
            } else {
              apply_live(to, apply.settings, now_us);
            }
          },
          [&](const RestartPlayer& restart) { ask_restart(to, restart.settings); },
          [&](const UseEngine& use) { ask_engines(to, use); },
          [&](const OpenWizard& open) { ask_engines(to, open); },
          [&](const StartExport& start) {
            log_channel("app")->info("export requested: playback closes during the export");
            to.ui.close_settings();
            to.export_job = start.job;
            to.export_job->copies = export_copies(start.job, to.pipeline.tracks(), to.running);
            to.reopen = to.running;
          },
          [&](const StartCalibration&) { start_calibration(to); },
          [&](const RetryStages&) { retry_stages(to); }},
      input);
}

// --- End summary (--stats) ---

void log_summary(const Session& session) {
  const FrameStats& stats = session.stats();
  log_channel("app")->info(
      "end: {} new frames, {} presentations, {} skipped, {} missed, {} without interpolation by "
      "design (cuts, held drawings), {} dropped at seek, {} without pending subtitles; "
      "median time per frame {} (σ {}), p95 {}; lateness p95 {}; median composition {}",
      stats.new_frames, stats.presents, stats.dropped, stats.missing, stats.uninterpolated, stats.stale,
      stats.subtitle_gaps, format_ms(stats.all_interval.median()),
      format_ms(static_cast<std::int64_t>(stats.all_interval.stddev())),
      format_ms(stats.all_interval.percentile(95)), format_ms(stats.all_lag.percentile(95)),
      format_ms(stats.all_render.median()));
  if (stats.ui_wait.count() > 0)
    log_channel("app")->info("interface: change presented in {} (median), p95 {}, worst {}",
                             format_ms(stats.ui_wait.median()), format_ms(stats.ui_wait.percentile(95)),
                             format_ms(stats.ui_wait.percentile(100)));
  if (const std::string range = take_gpu_range_text(); !range.empty()) log_channel("app")->info("{}", range);
}

}  // namespace kirari::app::play
