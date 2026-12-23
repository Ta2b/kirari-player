// One opening of the chain: the contract is in player_run.h. run_chain reads in order: engines, HDR, file and
// threads, session, main loop, final writes, teardown.
#include "app/play/player/player_run.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <optional>
#include <stop_token>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <variant>

#include <SDL3/SDL_events.h>
#include <SDL3/SDL_timer.h>
#include <SDL3/SDL_video.h>

#include "app/play/bench/auto_bench.h"
#include "app/play/bench/bench_events.h"
#include "app/play/engines/backend_library.h"
#include "app/play/engines/cuda_loss.h"
#include "app/play/engines/drba_model.h"
#include "app/play/engines/engine_build.h"
#include "app/play/engines/engine_switch.h"
#include "app/play/engines/span_variants.h"
#include "app/play/export/export_job.h"
#include "app/play/export/export_run.h"
#include "app/play/i18n/i18n.h"
#include "app/play/live/chain.h"
#include "app/play/live/chain_retreat.h"
#include "app/play/live/chain_setup.h"
#include "app/play/live/chain_shots.h"
#include "app/play/live/chain_stats.h"
#include "app/play/live/chain_verdict.h"
#include "app/play/live/motion_cut.h"
#include "app/play/player/after_gap.h"
#include "app/play/player/chain_end.h"
#include "app/play/player/close_watch.h"
#include "app/play/player/crash_dump.h"
#include "app/play/player/disk_question.h"
#include "app/play/player/gpu_profile_out.h"
#include "app/play/player/gpu_telemetry.h"
#include "app/play/player/latest_writer.h"
#include "app/play/player/modal_repaint.h"
#include "app/play/player/pipeline.h"
#include "app/play/player/player_after.h"
#include "app/play/player/player_engines.h"
#include "app/play/player/player_screenshots.h"
#include "app/play/player/problem_report.h"
#include "app/play/player/pumped_task.h"
#include "app/play/player/relaunch_target.h"
#include "app/play/player/resource_usage.h"
#include "app/play/player/single_instance.h"
#include "app/play/player/sleep_notice.h"
#include "app/play/player/sleep_watch.h"
#include "app/play/player/source_return.h"
#include "app/play/screen/display_edid.h"
#include "app/play/screen/display_follow.h"
#include "app/play/screen/host_facts.h"
#include "app/play/screen/placebo_screen.h"
#include "app/play/session/cadence_watch.h"
#include "app/play/session/episodes.h"
#include "app/play/session/input.h"
#include "app/play/session/interaction_yield.h"
#include "app/play/session/loop_wait.h"
#include "app/play/session/present_stats.h"
#include "app/play/session/resume.h"
#include "app/play/session/scripted_input.h"
#include "app/play/session/session.h"
#include "app/play/session/user_keys.h"
#include "app/play/settings/paths.h"
#include "app/play/settings/save_failure.h"
#include "app/play/settings/settings_options.h"
#include "app/play/system/default_player.h"
#include "app/play/system/update_thread.h"
#include "app/play/system/updater.h"
#include "app/play/ui/build_progress.h"
#include "app/play/ui/chain_labels.h"
#include "app/play/ui/engine_screen.h"
#include "app/play/ui/first_run.h"
#include "app/play/ui/home_screen.h"
#include "app/play/ui/menu/chain_choices.h"
#include "app/play/ui/menu/host_choices.h"
#include "app/play/ui/recent_list.h"
#include "app/play/ui/ui.h"
#include "app/play/ui/visible_error.h"
#include "audio/devices.h"
#include "chain/plan/auto_config.h"
#include "chain/plan/model_choice.h"
#include "chain/run/upscale_stage.h"
#include "core/ansi_path.h"
#include "core/auto_limits.h"
#include "core/clock.h"
#include "core/log.h"
#include "core/settings.h"
#include "core/sha256.h"
#include "core/utf8_path.h"
#include "core/vrr_floor.h"
#include "core/wall_clock.h"
#include "media/demuxer.h"
#include "media/selection.h"

namespace kirari::app::play {

// --- Small steps of run_chain ---

namespace {

// The screen's flash limiter reads the chain at each shown frame (flash_dim_at); the link goes before it.
using FlashDimsLink = std::unique_ptr<PlaceboScreen, void (*)(PlaceboScreen*)>;
FlashDimsLink link_flash_dims(PlaceboScreen& screen, const Chain& chain) {
  screen.set_flash_dims(
      [&chain](std::int64_t pts_us, std::int64_t at_us) { return flash_dim_at(chain, pts_us, at_us); });
  return {&screen, [](PlaceboScreen* linked) { linked->set_flash_dims({}); }};
}

// The Fast reading in the log, at most every 5 s.
constexpr std::int64_t kFreeLogEveryUs = 5'000'000;
// The first seconds of a chain, at each screen reading (500 ms), with the OSD counter: the startup ramp
// (engines loaded, CUDA graphs captured) can be read without --stats.
constexpr std::int64_t kFreeStartLogUs = 8'000'000;

// A reduced round of the loop during Windows's modal loop (modal_repaint.h): the received frames, then a
// presentation without the interface. The gap watch is fed, so that a long gesture does not pass for a freeze
// realigned by a seek. An error only stops these rounds: the loop's next round finds it again (Session::tick)
// and follows its usual path.
struct ModalTurn {
  SleepWatch& watch;
  Pipeline& pipeline;
  Session& session;
  LiveSettings& live;
  PlaceboScreen& screen;
  std::optional<StatsSink>& stats;

  bool operator()() {
    if (watch.turn(sleep_unaware_now_us(), suspend_aware_now_us()))
      log_channel("app")->warn("gap in the window's modal loop: ignored");
    pipeline.pump();
    while (auto message = try_take(pipeline.inbox())) session.handle(std::move(*message));
    auto record = session.tick(host_now_us(), UiFrame{});
    if (!record) {
      log_channel("app")->warn("presentation during the modal loop: {}", record.error().detail);
      return false;
    }
    if (*record && (*record)->fresh) live.vsync_note((*record)->vsync_us, screen.vblank_grid());
    if (*record && stats) stats->add(**record, host_now_us());
    return true;
  }
};

// The pace of the online services: a pause, a new position or a credits result shows within this delay.
constexpr std::int64_t kServicesPeriodUs = 250'000;

// The dropped video once the disk has answered: it takes the place of the current one, or playback goes on
// and says why it does not.
void follow_drop_check(Player& p, Chain& chain) {
  const auto answer = p.drop_check.take();
  if (!answer) return;
  if (!answer->refused) {
    take_drop(chain, Dropped{.path = answer->video, .kind = DropKind::Video}, host_now_us());
    return;
  }
  p.ui.controls().notify(refused_drop_text(answer->video, *answer->refused), host_now_us());
}

bool asks_to_quit(const std::vector<Input>& actions) {
  return std::ranges::any_of(actions, [](const Input& input) {
    const Command* command = std::get_if<Command>(&input);
    return command != nullptr && std::holds_alternative<cmd::Quit>(*command);
  });
}

void poll_chain_inputs(Player& p, Chain& chain, LoopWake& wake, const core::KeyMap& keys,
                       std::vector<Input>& actions, ModalRepaint& modal) {
  const ModalRepaint::Armed armed(modal);
  std::vector<std::string> after_quit;
  wake.drain([&](const SDL_Event& event) {
    // Another launch's video read after the quit of this same round: given back to the queue, for the player
    // that starts again on it (start_again_on_left_video).
    if (event.type == SDL_EVENT_DROP_FILE && event.drop.source != nullptr && event.drop.data != nullptr &&
        std::string_view(event.drop.source) == kForwardedDrop && asks_to_quit(actions)) {
      after_quit.emplace_back(event.drop.data);
      return;
    }
    if (auto drop = dropped(event)) {  // video, subtitles or refusal
      if (drop->kind == DropKind::Video)
        p.drop_check.start(std::move(drop->path), chain.file);
      else
        take_drop(chain, *drop, host_now_us());
      return;
    }
    if (p.ui.handle(event, host_now_us(), actions)) return;  // input in the interface
    if (auto input = input_of(event, keys)) actions.push_back(*input);
  });
  if (!after_quit.empty()) push_forwarded_files(after_quit);
  follow_drop_check(p, chain);
  follow_episodes(p, chain);
  // The online services (series, credits, Discord, lists) at a human pace: each round redid their
  // formatting, allocations and locks, up to a thousand times per second on the thread that presents.
  if (const std::int64_t now = host_now_us();
      now - p.services_at_us >= kServicesPeriodUs || now < p.services_at_us) {
    p.services_at_us = now;
    follow_series(p, chain);  // before the credits, which wait for it
    follow_themes(p, chain);
    follow_discord(p, chain);
    follow_lists(p, chain);
  }
  follow_screenshots(p, chain);
}

// True black thresholds readjusted at most 5 times per second while adjusting.
constexpr std::int64_t kBlackRefreshUs = 200'000;
// While paused, waiting for an SDL event at most (33 ms, the interface at 30 fps; a frame wakes it).
constexpr std::int32_t kPausedWaitMs = 33;

// The window's screen is read again twice per second (its refresh rate, its VRR: the frame rate adjusts to
// it), on DisplayProbe's thread; HDR and peak on an event, otherwise every 10 s (display_follow.cpp).
constexpr std::int64_t kDisplayPollUs = 500'000;
// Opening the file through the pipeline (demuxer, telecine, subtitles): the probe's bound.
constexpr std::chrono::seconds kSourceOpenLimit{20};
// Tearing down a healthy chain (CUDA engines included) takes seconds (placebo_open.cpp).
constexpr std::chrono::seconds kTeardownLimit{60};

// The end of the chain stuck past kTeardownLimit exits the process. tell: the user did not ask to quit (a
// reopening, a failure, the end of the video) and the run is not scripted; it then relaunches on the video
// wanted in place of this one, or received meanwhile, and otherwise says so.
void guard_chain_end(std::optional<CloseWatch>& guard, const Player& p, bool tell,
                     std::optional<RelaunchTarget> wanted) {
  guard.emplace(kTeardownLimit, [tell, &paths = p.paths, wanted = std::move(wanted),
                                 session = session_tracks(p.relaunch_tracks())] {
    if (tell) static_cast<void>(ask_stuck_relaunch(paths, wanted, session));
    exit_chain_stuck(tell);
  });
}

// The wait when nothing was presented. An interface animation (menu, bar, hover): one interface frame per
// kUiFrameUs, not at the video's pace nor the pause's 33 ms.
std::int64_t idle_wait(const PlayerUi& ui, Session& session) {
  const bool paused = session.view().paused;
  const std::int64_t wait_us =
      paused ? std::int64_t{kPausedWaitMs} * 1000 : session.idle_wait_us(host_now_us());
  return ui.animating(host_now_us(), paused) ? std::min(wait_us, kUiFrameUs) : wait_us;
}

// The settings of a requested reopening, written once the chain has reopened (Player::unsaved), without the
// session shortcuts.
void save_reopened(Player& p) {
  if (!p.unsaved) return;
  const PlaySettings kept = with_kept_choices(p.kept, *p.unsaved);
  if (auto saved = save_settings(p.settings_path, settings_to_save(kept, p.from_file, p.started, p.options));
      !saved)
    log_channel("app")->warn("{}", saved.error().detail);
  p.unsaved.reset();
}

// The ring refused when the pipeline opens: the retreat reads it under its key (links.h).
Refusal ring_refusal(Refusal refusal) {
  refusal.key = std::string(kRingRefusalKey);
  return refusal;
}

// The stage this refusal retires for the reopening (stage_fallback.h, retreat_stage); nothing for the
// benchmark, which measures the requested chain or nothing.
std::optional<ChainStage> retreat(Player& p, const ChainEngines& c, const Refusal& refusal) {
  return retreat_stage(p.options.bench_out ? nullptr : p.stages, refusal, c.played, c.interpolates(),
                       c.engine != nullptr, p.video.width, p.video.height, library_name(p), p.options.file,
                       {.display_hz = c.opened.display_hz, .source_fps = c.opened.source_fps});
}

// The start-of-playback announcements: resuming where it had stopped, and CUDA opened with a single compute
// lane for lack of free video memory.
void announce_start(Player& p, const ChainEngines& c, std::int64_t start_us, std::int64_t duration_us) {
  if (p.resumed) {
    p.ui.controls().notify(i18n::ui_tr_format("Resumed at {}", format_clock(start_us, duration_us)),
                           host_now_us());
    p.resumed = false;
  }
  if (take_single_lane_notice(c.one_lane, c.backend ? c.backend->capabilities().lanes : 0)) {
    note_report_fact("CUDA lanes", "one: not enough free video memory at opening (kirari.log)");
    p.ui.controls().notify(i18n::ui_tr("CUDA: one compute lane, not enough free video memory"),
                           host_now_us());
  }
}

// The screen before the first frame: the user's LUT folder (created at the first launch: they only have to
// drop their .cube files there), the looks of an HDR output, the grade, the finishing and the grain.
void prepare_screen(Player& p, const PlaySettings& settings, const render::GradeChoice& grade) {
  std::error_code made;
  std::filesystem::create_directories(paths::luts(p.paths), made);
  apply_looks(p.screen, settings, paths::luts(p.paths));
  p.screen.set_grade(grade);
  p.screen.set_finish(settings.final_scaler, settings.deband, settings.sharpness);
  p.screen.set_grain(settings.grain);
}

// The interface first, once per round: the window size and the menu, on a playback that struggles (missed
// frames), suspend the GPU thread's interpolation (interaction_yield.h).
void yield_tick(InteractionYield& interaction, Chain& chain, bool menu_open, std::int64_t missing) {
  SDL_Window* window = chain.screen.window();
  if (window == nullptr) return;
  int w = 0, h = 0;
  SDL_GetWindowSizeInPixels(window, &w, &h);
  const bool yield = interaction.tick(host_now_us(), w, h, menu_open, missing);
  if (yield != chain.live.yielding())
    log_channel("app")->info("interface first: interpolation {}", yield ? "suspended" : "resumed");
  chain.live.set_yield(yield);
}

// The Fast reading in the log: at each screen reading during the chain's startup, then when it says something
// new (free_status_news), so that hours of playback do not bury the rest of the log. --log-debug keeps every
// reading, for tuning.
class FreeLog {
 public:
  void show(const LiveSettings& live, double shown_fps) {
    const std::int64_t at = host_now_us();
    const bool starting = at - opened_us_ < kFreeStartLogUs;
    if (!live.free_active() || (!starting && at - logged_us_ < kFreeLogEveryUs)) return;
    logged_us_ = at;
    const core::FreeInfo info = live.free_info(at);
    const std::string line = free_status_text(info);
    if (starting) {
      log_channel("app")->info("{} · start, counter {:.0f}", line, shown_fps);
    } else if (free_status_news(written_, info)) {
      log_channel("app")->info("{}", line);
    } else {
      log_channel("app")->debug("{}", line);
      return;
    }
    written_ = info;
  }

 private:
  std::int64_t opened_us_ = host_now_us();
  std::int64_t logged_us_ = 0;
  core::FreeInfo written_;  // the last reading at the info level
};

// --- Preparing the chain ---

struct ChainColor {
  int auto_peak = 0;
  bool source_hdr = false;
  std::string label_text;
  std::string span_variant;
  std::shared_ptr<LiveSettings> live;
};

ChainColor configure_hdr_and_live(Player& p, PlaySettings& settings, const ChainEngines& c) {
  const auto log = log_channel("app");
  const PlaySettings& played = c.played;
  // The loaded SPAN variant, for the measurement of a bench run (--bench-out).
  const std::string span_variant = c.span_variant ? std::string(variant_text(c.span_variant->kind))
                                   : !c.model     ? std::string()
                                   : c.model->path.extension() == ".span8"
                                       ? std::string("direct SPAN package")
                                       : std::string("FP16");
  settings.stats.all = p.details;  // Tab during the preparation
  log->info("{}", describe_hdr(p.screen.window()));
  const std::optional<double> peak_seen = content_peak_nits(p.screen.window());
  const int auto_peak = auto_peak_nits(peak_seen);
  // HDR follows the system (system_hdr): HDR10 output if the screen accepts enough of it, otherwise graded
  // SDR, the swapchain in SDR as with --sdr.
  settings.hdr_native = hdr_wanted(settings.hdr_mode, p.options.sdr, peak_seen);
  p.screen.set_sdr_output(!settings.hdr_native);
  // The source's colour as the stream tags it: the screen converts gamut, curve, HDR10, HLG.
  const ColorInfo source = media::track_color(p.video).value_or(ColorInfo{});
  const bool source_hdr = source.transfer == Transfer::Pq || source.transfer == Transfer::Hlg;
  if (!settings.hdr_native)
    log->info("SDR output ({}): {}", sdr_cause(settings.hdr_mode, p.options.sdr),
              settings.grade && !source_hdr ? "graded SDR picture" : "no anime grade");
  p.screen.set_source_color(source);
  const std::string label_text = std::format("{}{}{}", c.motion_label(settings),
                                             // HDR, if it really runs on an HDR10 output.
                                             settings.hdr_native ? "HDR · " : "", c.span_label(settings));
  announce_playback(p, source, settings, label_text);
  auto live = std::make_shared<LiveSettings>();
  live->set_rife_factor(c.interpolates() ? factor_of(played) : Factor{});
  set_live_picture(*live, settings);
  live->set_pair_marks(settings.stats.pairs);
  live->set_film_grain(settings.grain > 0);
  return {.auto_peak = auto_peak,
          .source_hdr = source_hdr,
          .label_text = label_text,
          .span_variant = span_variant,
          .live = std::move(live)};
}

// The grade before the warp (source_grade.h): ready on any chain with a ring, it only grades if the setting
// and the screen ask for it.
UpscaleSetup graded(UpscaleSetup setup, const ChainEngines& c, Player& p) {
  if (!setup.slots.empty()) {
    setup.grader = p.screen.source_grader(c.backend_name == "cuda", setup.slots.front().generation);
  }
  return setup;
}

// The loss of the device behind a refusal that does not say it (the screen or its ring, NVDEC): playback is
// then handled as a GPU loss (message, relaunch). Nothing on a healthy device.
std::optional<Refusal> loss_behind(const Player& p, const ChainEngines& c, const Refusal& refusal) {
  if (refusal.code == RefusalCode::DeviceLost) return std::nullopt;
  std::optional<Refusal> lost = p.screen.device_lost();
  if (!lost) {
    if (auto healthy = c.backend->kernels()->health();
        !healthy && healthy.error().code == RefusalCode::DeviceLost)
      lost = std::move(healthy.error());
  }
  if (lost) log_channel("app")->warn("{}: the device is lost ({})", refusal.detail, lost->detail);
  return lost;
}

std::expected<std::unique_ptr<Pipeline>, Refusal> open_chain_pipeline(
    Player& p, const PlaySettings& settings, const ChainEngines& c, const std::shared_ptr<LiveSettings>& live,
    const PipelineConfig& config, std::int64_t start_us, bool start_paused, std::optional<Reopen>& reopen) {
  const auto log = log_channel("app");
  // The demuxer, the telecine measurement and the folder's subtitles off the window's thread, bounded like
  // the probe: a sleeping network share does not freeze the window.
  const std::chrono::seconds patience = p.began_us != 0 ? kSourceReturnLimit : std::chrono::seconds{0};
  std::stop_source given_up;
  auto read = run_pumped_for<Pipeline::SourceRead>(
      "source-open", kSourceOpenLimit, true, [config, patience, stop = given_up.get_token()] {
        return read_until_back(patience, stop, [&config] { return Pipeline::read_source(config); });
      });
  given_up.request_stop();
  if (!read &&
      read.error().code == RefusalCode::Cancelled) {  // the window closed while the file was being read
    p.quit = true;
    mark_instance_closing();  // the engines' teardown lasts seconds
    return nullptr;
  }
  if (!read) return std::unexpected(std::move(read.error()));
  // The session's frame rate is that of the opened track, measured again where the source has changed size.
  // The preset, the ring, the warp order, Auto's steps and ChainStats depend on it: a chain prepared for
  // another one reopens once.
  if (const media::TrackInfo* track = read->choice.video ? read->demuxer.track(*read->choice.video) : nullptr;
      track != nullptr) {
    if (const media::Rational measured = track->frame_rate;
        measured.num > 0 && measured.den > 0 && measured != p.video.frame_rate) {
      log->info("source cadence: {}/{} measured, the chain was prepared for {}/{}: it reopens", measured.num,
                measured.den, p.video.frame_rate.num, p.video.frame_rate.den);
      p.video.frame_rate = measured;
      reopen =
          Reopen{.settings = settings, .position_us = start_us, .paused = start_paused, .rederive = true};
      return nullptr;
    }
  }
  // The ring or the GPU stage (its tensors) does not fit in video memory.
  bool stage_refused = false;
  auto pipeline = Pipeline::open(
      config,
      [&](VideoStageInit stage) -> std::expected<std::unique_ptr<VideoStage>, Refusal> {
        const int width = stage.track->decoded_width();
        const int height = stage.track->decoded_height();
        const WorkSize sized = chain_work_size(c.played, width, height);
        // RGBA16 ring; RGB10A2 behind --ring-rgb10a2 as long as banding has not been measured.
        const RingFormat ring_format = p.options.ring_rgb10a2 && c.backend->capabilities().ring_rgb10a2
                                           ? RingFormat::Rgb10a2Unorm
                                           : RingFormat::Rgba16Unorm;
        auto slots = p.screen.create_ring(sized.width * c.factor, sized.height * c.factor,
                                          c.opened.shape.ring, c.backend_name == "cuda", ring_format);
        if (!slots) {
          stage_refused = true;
          return std::unexpected(std::move(slots.error()));
        }
        const MasterClock* clock = stage.clock;
        auto started = UpscaleStage::start(
            std::move(stage),
            graded(c.upscale(c.played, live, clock, width, height, std::move(*slots)), c, p));
        // A refused stage tensor (cudaMallocAsync under CachyOS, where VRAM does not overflow) is a stage
        // refusal like the ring; retreat_stage sets the lost device aside.
        stage_refused = !started;
        return started;
      },
      std::move(*read));
  if (!pipeline) {
    // A dead device refuses the ring too: retiring a stage would not bring it back.
    if (auto lost = loss_behind(p, c, pipeline.error())) return std::unexpected(std::move(*lost));
    // The refused ring or stage retires a stage, and the chain reopens at the same place without it; neither
    // names its stage: interpolation first (kRingRefusalKey).
    if (stage_refused && retreat(p, c, ring_refusal(pipeline.error()))) {
      reopen = Reopen{.settings = settings, .position_us = start_us, .paused = start_paused};
      return nullptr;
    }
    return std::unexpected(std::move(pipeline.error()));
  }
  p.ordered_edition = !(*pipeline)->session_config().parts.empty();
  if ((*pipeline)->chapters_flattened())
    p.add_notice(i18n::ui_tr("Chapters stored in other files are not played (linked opening or ending)"));
  return std::move(*pipeline);
}

SessionConfig make_session_config(Player& p, const PlaySettings& settings, const PlayOptions& options,
                                  const Pipeline& pipeline, const ChainColor& color, ChainStats& chain_stats,
                                  std::int64_t start_us) {
  const auto log = log_channel("app");
  const PlaceboScreen& out = p.screen;
  SessionConfig config = pipeline.session_config();
  config.start_us = start_us;
  config.stop_after_us = options.stop_after_us;
  // A benchmark run measures its steady state: the cold start of the child (engines, verdict, first
  // inferences) stays out of its reading (machine_calibration.h: kBenchWarmupUs).
  config.measure_after_us = options.bench_out ? kBenchWarmupUs : 0;
  config.fullscreen_after_us = options.fullscreen_after_us;
  config.vsync_index = true;
  config.header = {color.label_text};
  config.tracks = pipeline.describe();
  prepare_screen(p, settings, grade_of(settings, color.auto_peak, {}, {}, color.source_hdr));
  config.output = output_text(out, settings, color.source_hdr);
  config.display_period_us = display_period_us(out.window());
  config.display_hz = display_refresh_hz(out.window());
  config.display_sync = settings.display_sync;
  config.swapchain_depth = out.swapchain_depth();
  config.video_latency_us = std::int64_t{settings.video_latency_ms} * 1000;
  config.stats = settings.stats;
  config.subtitle_scale = settings.subtitle_scale;
  config.subtitle_delay_us = std::int64_t{settings.subtitle_delay_ms} * 1000;
  config.extra = &chain_stats;
  config.latency = &color.live->latency();
  config.on_written = [live = color.live](const RingFrame& frame, std::int64_t done_us) {
    live->auto_written(frame.pair.value, frame.submitted_us, done_us, frame.repeated);
  };
  log->info("{}", color.label_text);
  for (const std::string& line : config.tracks) log->info("{}", line);
  log->info("{}", config.output);
  return config;
}

void announce_chain_notices(Player& p, const ChainEngines& c, std::int64_t start_us,
                            std::int64_t duration_us) {
  save_reopened(p);
  announce_start(p, c, start_us, duration_us);
  p.prepared.clear();  // the next opening counts its steps again
  p.notice = joined_notices(stage_notice(c.stage_notes), p.notice);
  if (p.stages != nullptr) p.stages->note_said();
  if (!p.notice.empty()) {
    p.ui.controls().warn(p.notice, host_now_us());
    p.notice = {};
  }
}

struct OpenedFile {
  GrowingFile growing;
  std::optional<VideoIdentity> identity;  // what its position is kept under
};

// Asked off the window's thread, bounded (a silent network share): the first frame does not wait for it.
std::optional<PumpedTask<OpenedFile>> probe_opened_file(const Player& p) {
  if (p.options.file.empty() || p.options.bench_out) return std::nullopt;
  auto task = PumpedTask<OpenedFile>::start("file-size", true, [file = p.options.file] {
    return OpenedFile{.growing = GrowingFile::of(file), .identity = video_identity(file)};
  });
  return task ? std::optional(std::move(*task)) : std::nullopt;
}

void apply_auto_mode(const Player& p, const ChainEngines& c, Chain& chain, const Session& session,
                     MotionGuard& motion_guard, const DisplayState& screen_state, double source_fps) {
  const bool free = !motion_guard.held(chain) && chain.running.rife_auto && chain.opened.rife_loaded &&
                    chain.running.rife_factor >= 2;
  // Screen with an unknown refresh rate: 60 Hz assumed, without a vsync grid (like a VRR screen), so that
  // Auto runs everywhere; the chosen ceiling, or GMFSS's, bounds the frame rate.
  const bool display_known =
      screen_state.known_hz > 0.0 && (screen_state.vrr_armed || screen_state.known_period_us > 0);
  const double screen_hz = display_known ? screen_state.known_hz : kUnknownDisplayHz;
  const double limit_hz =
      core::auto_limit_hz(screen_hz, gmfss_auto_cap(c, chain.running.auto_cap, source_fps));
  const std::int64_t refresh_us =
      session.display_period_us() > 0 ? session.display_period_us() : screen_state.known_period_us;
  // Minimal gap: the period of the screen or of the ceiling, within 1 %; at a fixed refresh rate, on the
  // vsyncs.
  const bool vsync = free && !screen_state.vrr_armed && display_known;
  chain.live.set_free(
      free, std::llround(1e6 / (vsync ? limit_hz : limit_hz * (1.0 - p.options.vrr_margin_pct / 100.0))),
      host_now_us());
  chain.live.set_vsync(vsync ? refresh_us : 0, session.visible_delay_us());
}

void run_scripted_keys(Player& p, const Chain& chain, std::vector<Input>& actions) {
  for (; p.next_key < p.options.keys.size() && host_now_us() - p.began_us >= p.options.keys[p.next_key].first;
       ++p.next_key) {
    const std::string& name = p.options.keys[p.next_key].second;
    if (auto job = scripted_export(name, chain.running, p.video, p.options.file))
      actions.emplace_back(StartExport{.job = std::move(*job)});
    else
      press(name, p.screen.window());
  }
}

// --- Main loop ---

struct LoopRunner {
  Player& p;
  const ChainEngines& c;
  Chain& chain;
  Session& session;
  Pipeline& pipeline;
  LatestWriter& writer;
  std::optional<StatsSink>& stats_sink;
  LoopWake& wake;
  DisplayState& screen_state;
  const core::KeyMap& keys;
  std::vector<Input>& actions;
  double source_fps;
  OpenedFile opened_file;
  std::optional<PumpedTask<OpenedFile>> opened_look = probe_opened_file(p);

  MotionGuard motion_guard{p.motion};
  CadenceWatch cadence{{p.options.swap_mode, p.options.vrr_margin_pct}};
  FreeLog free_log;
  SleepWatch sleep_watch;
  SleepNotice sleep_notice{&LoopWake::push, &wake};  // the sleep announced before
  bool sleep_announced = false;
  bool played_before_sleep = false;  // the announcement paused a playback
  bool lost_paused = false;          // the sleep paused before the GPU loss
  bool lost_on_gap = false;          // the GPU loss was seen by after_gap: never held against CUDA
  const WindowEvents window_events;  // the title bar held under Windows is not a sleep
  ScreenSaverHold screen_saver;      // turned off only while a video advances
  InteractionYield interaction;      // resizing, menu on a struggling playback: interface first
  std::int64_t kept_us = kNoPts;
  std::optional<PlayingMarks> playing_marks;  // what follow_tracks last passed on
  DiskQuestion<std::filesystem::path, std::optional<VideoIdentity>> identity_look{&video_identity};
  std::int64_t remembered_at = host_now_us();
  std::int64_t saved_at = remembered_at;
  std::int64_t display_polled_at = remembered_at;

  PlaySettings saved_settings() const {
    return settings_to_save(with_kept_choices(chain, chain.running), p.from_file, p.started, p.options);
  }

  // What the disk said of the file when it opened. over: playback ends, its answer is waited for.
  void follow_opened_file(bool over = false) {
    if (!opened_look) return;
    std::optional<std::expected<OpenedFile, Refusal>> found;
    if (over)
      found = opened_look->wait(kFolderIoLimit, true, true);
    else
      found = opened_look->poll(kFolderIoLimit);
    if (!found) return;
    opened_look.reset();
    if (*found) opened_file = std::move(**found);
  }

  // leaving: the position is the last one, kept again if it did not move, under the size the file has now.
  void remember(bool leaving = false) {
    if (p.resume_path.empty()) return;
    const ControlsView view = session.view();
    const bool over = session.played_out();  // the last frame may be kept already, as a point to resume at
    if (view.position_us == kNoPts || (view.position_us == kept_us && !over && !leaving)) return;
    // A download still changes its size, and a video deleted meanwhile is not kept. A disk that does not
    // answer leaves what it last said.
    constexpr std::chrono::milliseconds kLookEvery{kResumeEveryUs / 1000};
    if (const auto* seen = identity_look.follow(p.options.file, kLookEvery)) opened_file.identity = *seen;
    if (leaving && !identity_look.silent())
      opened_file.identity = ask_once_more([file = p.options.file] { return video_identity(file); },
                                           std::move(opened_file.identity));
    if (!opened_file.identity) return;
    kept_us = view.position_us;
    writer.post("resume", [store = p.resume_path, video = *opened_file.identity, at = view.position_us,
                           duration = resume_duration(view.position_us, view.duration_us, over)] {
      return remember_position(store, video, at, duration);
    });
  }

  // The tracks now playing go to Player, and with the position and the pause to the guard of a frozen
  // presentation, whose relaunch reads nothing from this thread. Every round compares, only a change copies.
  void follow_tracks() {
    follow_stall_position(session.kept_target_us());
    const TrackMenu& menu = pipeline.tracks();
    if (!take_marks(playing_marks, {.audio = menu.audio_selected,
                                    .subtitle = menu.subtitle_selected,
                                    .dropped_subtitles = p.dropped_subtitles.size(),
                                    .subtitle_delay_ms = chain.running.subtitle_delay_ms,
                                    .muted = p.ui.controls().muted(),
                                    .paused = session.paused()}))
      return;
    p.audio_track = menu.audio_selected;
    p.subtitle_track = menu.subtitle_selected;
    p.subtitle_delay_ms = chain.running.subtitle_delay_ms;
    update_stall_relaunch(p.relaunch_tracks(), session.paused());
  }

  void apply_auto() { apply_auto_mode(p, c, chain, session, motion_guard, screen_state, source_fps); }

  void apply_floor() const {
    const int min_hz = p.display ? p.display->vrr_floor_hz() : 0;
    session.set_vrr_floor(screen_state.vrr_armed ? core::vrr_floor_us(min_hz) : 0);
  }

  bool handle_sleep_and_gap(std::optional<Refusal>& failure) {
    if (sleep_notice.take()) {
      // Pause before sleep: the sound stops, the GPU finishes what it has in flight, then the sleep follows.
      played_before_sleep = pause_for_sleep(session);
      p.screen.flush();
      sleep_notice.ready();
      sleep_announced = true;
    }
    if (AfterGap after = after_gap(session, c, p.ui, sleep_watch, window_events, sleep_announced);
        after.lost || after.reopen) {
      if (after.paused) p.woke_us = suspend_aware_now_us();
      if (after.lost) {
        failure = std::move(*after.lost);
        lost_paused = after.paused;
        lost_on_gap = true;
        return false;
      }
      chain.reopen = chain.running;
    }
    if (sleep_notice.take_resumed()) after_announced_sleep(session, sleep_announced, played_before_sleep);
    return true;
  }

  void poll_display_and_cadence(DisplayFollow& follow) {
    if (host_now_us() - display_polled_at < kDisplayPollUs && !p.screen.vrr_changed()) return;
    display_polled_at = host_now_us();
    // The screen changes (off, another output, new mode): its refresh rate, its VRR and its state are read
    // again, off the presenting thread (display_follow.h).
    follow.poll();
    // Lost frames: Fast mode's back-pressure, without the display's (cadence_watch.h).
    cadence.poll(chain.live, session.stats(), host_now_us());
    // RIFE that no longer holds one interpolated frame per pair: turned off, the card returned to SPAN
    // (motion_cut.h).
    const int cap = gmfss_auto_cap(c, chain.running.auto_cap, source_fps);
    if (motion_guard.watch(chain, room_for_motion(screen_state.known_hz, cap, source_fps), host_now_us()))
      apply_auto();
    while (const auto notice = session.take_notice()) {
      if (p.told.first(*notice))
        p.ui.controls().warn(
            i18n::ui_tr_format("Playback goes on after an error: {}", visible_error(*notice)), host_now_us());
    }
    if (p.update_news && take_ready_announce()) {
      p.update_news->ready_here.store(true);
      p.update_news->shown.store(true);
      p.ui.controls().warn(update_notice(load_update_state(p.update_news->file), true), host_now_us());
    }
    if (p.update_news && p.update_news->take_unseen())
      p.ui.controls().warn(
          update_notice(load_update_state(p.update_news->file), p.update_news->ready_here.load()),
          host_now_us());
    free_log.show(chain.live, session.stats().shown_fps);
  }

  void persist_periodic() {
    if (settings_save_due(writer, p.ui, chain.dirty, saved_at, host_now_us())) {
      writer.post("play.toml", save_job(p.settings_path, saved_settings()));
      chain.dirty = false;
      saved_at = host_now_us();
    }
    follow_opened_file();
    if (host_now_us() - remembered_at >= kResumeEveryUs) {
      remember();
      remembered_at = host_now_us();
    }
  }

  void finish_writes() {
    if (chain.dirty) writer.post("play.toml", save_job(p.settings_path, saved_settings()));
    follow_opened_file(true);
    remember(true);
    stats_sink.reset();
    finish_settings_writes(writer, p.settings_path, saved_settings());  // bounded wait
  }

  bool tick_once(DisplayFollow& follow, ModalRepaint& modal, std::optional<Refusal>& failure) {
    if (!handle_sleep_and_gap(failure)) return false;
    screen_saver.want(must_stay_awake(true, session.view().paused, session.finished()));
    run_scripted_keys(p, chain, actions);
    if (p.snapshot.pause_due(session.view())) session.command(cmd::Pause{});
    const bool snapshot_now = p.snapshot.maybe(p.screen, p.began_us);
    poll_chain_inputs(p, chain, wake, keys, actions, modal);
    poll_display_and_cadence(follow);
    follow.take();  // the screen reading finished on its thread, if there is one
    grade_tick(chain, host_now_us());
    yield_tick(interaction, chain, p.ui.settings_open(), session.stats().missing);
    cadence.follow_pause(session.view().paused, chain.live, host_now_us());  // the resume: not a loss
    pipeline.pump();
    while (auto message = try_take(pipeline.inbox())) session.handle(std::move(*message));
    if (chain.black_dirty && host_now_us() - chain.black_at_us >= kBlackRefreshUs) refresh_black(chain);
    UiFrame ui_frame = p.ui.frame(host_now_us(), session.view(), actions);
    ui_frame.changed |= snapshot_now;
    for (const Input& input : std::exchange(actions, {})) apply(input, chain, host_now_us());
    persist_periodic();
    auto record = session.tick(host_now_us(), ui_frame);
    if (!record) {
      failure = std::move(record.error());
      return false;
    }
    // The vsync phase is only fed by a seen vsync (an acquisition that waited for the screen), never by the
    // presentation time, which the loop chose itself.
    if (*record && (*record)->fresh) chain.live.vsync_note((*record)->vsync_us, p.screen.vblank_grid());
    if (*record && stats_sink) stats_sink->add(**record, host_now_us());
    // A new frame while the video plays: the trial of a new version counts these (update_trial.h).
    if (*record && (*record)->fresh && !session.view().paused && p.update_news != nullptr)
      p.update_news->frames_played.fetch_add(1, std::memory_order_relaxed);
    // Nothing presented (nothing changed, or window hidden): FIFO does not set the pace.
    if (!*record) {
      const std::int64_t wait_us = idle_wait(p.ui, session);
      modal.during([&] { wait_loop(wait_us); });  // to the µs
    }
    return true;
  }

  void run(std::optional<Refusal>& failure) {
    std::optional<CloseWatch> stuck;  // over the end of follow, whose thread a display call can hold
    apply_auto();
    apply_floor();
    DisplayFollow follow(p, chain, session, screen_state,
                         {.apply_auto = [this] { apply_auto(); }, .apply_floor = [this] { apply_floor(); }},
                         log_channel("app"), &LoopWake::push, &wake);
    if (p.display)
      log_channel("app")->info(
          "VRR: {} · {}", p.display->vrr.value_or(false) ? "capable" : "not capable",
          !p.display->vrr_armed   ? "armed: unknown, the system does not say (paced as not armed until timed "
                                    "presentation says it)"
          : *p.display->vrr_armed ? "armed"
                                  : "not armed");
    // Under Windows, the window dragged or resized: the video advances anyway (modal_repaint.h).
    ModalRepaint modal(ModalTurn{sleep_watch, pipeline, session, chain.live, p.screen, stats_sink});
    follow_tracks();
    while (!session.finished() && !chain.reopen) {
      if (!tick_once(follow, modal, failure)) break;
      follow_tracks();
    }
    follow_tracks();  // a round that failed too: its loss relaunches on the tracks it played
    screen_saver.want(false);
    guard_chain_end(stuck, p, !session.quit_asked() && !scripted_run(p.options),
                    relaunch_from_stuck(Reopen{.next_file = chain.next_file,
                                               .next_start_us = chain.next_start_us,
                                               .next_paused = chain.next_paused},
                                        p.relaunch_tracks()));
  }
};

// --- Setting up and ending the chain ---

PlaySettings prepare_settings(Player& p, const PlaySettings& settings, std::int64_t start_us,
                              bool start_paused) {
  // A GPU loss during the preparation relaunches at the requested start, not at 0:00.
  p.stop_at(start_us, start_paused);
  std::vector<std::string> unavailable;
  PlaySettings resolved = within_engines(settings, p.engines, unavailable);
  const auto log = log_channel("app");
  for (const std::string& line : unavailable) log->warn("{}", line);
  // Shot pre-analysis starts before the engines' preparation: it is ahead when the frame comes.
  if (p.shots != nullptr)
    open_shots_early(*p.shots, p.options.file, resolved, start_us, p.video,
                     content_peak_nits(p.screen.window()), p.options.sdr);
  return resolved;
}

Chain make_chain(Player& p, const ChainEngines& c, Session& session, Pipeline& pipeline,
                 const ChainColor& color, PlaySettings& settings) {
  p.ui.set_tracks(pipeline.tracks());
  SettingsChoices choices = chain_choices(p, c, color.auto_peak, color.source_hdr);
  fill_host_choices(choices, p.screen, p.display, p.paths, p.settings_path.parent_path());
  for (std::size_t i = 0; i < choices.export_left_out.size(); ++i)
    choices.export_left_out[i] =
        export_left_out(pipeline.file_tracks(), p.video.index, static_cast<exporter::Container>(i));
  p.ui.set_settings(settings, choices, true);
  return Chain{.session = session,
               .screen = p.screen,
               .ui = p.ui,
               .pipeline = pipeline,
               .live = *color.live,
               .running = settings,
               .opened = c.opened,
               .auto_peak = color.auto_peak,
               .dirty = settings_unwritten(p.settings_path),  // refused during the last video: tried again
               .kept = p.kept,
               .library = library_name(p),
               .motion = &p.motion,
               .retry_cuda = p.cuda_set_aside ? std::function<void()>([&p] { forget_kept_refusals(p); })
                                              : std::function<void()>(),
               .episodes = &p.episodes,
               .luts_dir = paths::luts(p.paths),
               .file = p.options.file,
               .video = p.video,
               .display = p.display,
               .header_text =
                   [&c](const PlaySettings& s) {
                     return std::format("{}{}{}", c.motion_label(s), s.hdr_native ? "HDR · " : "",
                                        c.span_label(s));
                   },
               .source_hdr = color.source_hdr,
               .kernels = c.backend->kernels(),
               .shots = p.shots,
               .shot_plan = p.options.shot_plan,
               .anime_shots = p.options.anime_shots};
}

// Shared with the writes StatsSink posts (present_stats.h); null without --stats or if it does not open.
std::shared_ptr<std::ofstream> open_stats_file(const std::optional<std::filesystem::path>& path) {
  if (!path) return nullptr;
  auto stats = std::make_shared<std::ofstream>(*path);
  if (!stats->is_open()) return nullptr;
  *stats << stats_header();
  return stats;
}

std::vector<Input> start_chain_session(Player& p, const ChainEngines& c, Session& session,
                                       const PlaySettings& settings, std::int64_t start_us) {
  if (p.began_us == 0) {
    p.began_us = host_now_us();
    p.ui.ignore_earlier_clicks(SDL_GetTicksNS());
  }
  std::vector<Input> actions;  // emptied at each round as it applies, otherwise replayed endlessly
  // The live settings changed during the preparation (loading_settings.h).
  if (auto later = p.loading.replay(settings)) actions.emplace_back(ApplySettings{.settings = *later});
  session.begin(host_now_us());
  p.start_byte.reset();  // reading has started there: another reopening is on an instant again
  announce_chain_notices(p, c, start_us, session.view().duration_us);
  // Sound: the bar's volume holds from the first frame, as the delay does (PipelineConfig::audio_delay_us).
  session.command(Command{p.ui.controls().volume_command()});
  p.ui.controls().show_deferred(host_now_us());
  return actions;
}

DisplayState make_display_state(const Player& p) {
  return DisplayState{.known_hz = display_refresh_hz(p.screen.window()),
                      .known_period_us = display_period_us(p.screen.window()),
                      .vrr_armed = !p.options.no_vrr && p.display && p.display->vrr.value_or(false) &&
                                   p.display->vrr_armed.value_or(false)};
}

// What the preparation kept of the chain asked for: TemporalFix refused plays without it, a missing model
// plays the default one. The calibration does not take such a run for the chain it asked for.
PlayedStages played_stages(const ChainEngines& c) {
  const bool interpolates = c.interpolates();
  return {.span = c.engine != nullptr || c.anime4k.has_value(),
          .rife = interpolates,
          .temporal_fix_refused = std::ranges::any_of(
              c.stage_notes, [](const StageNote& note) { return note.part == StagePart::TemporalFix; }),
          .span_model = c.model ? core::to_utf8(c.model->path.filename()) : std::string(),
          .rife_model =
              interpolates && c.rife_choice ? core::to_utf8(c.rife_choice->path.filename()) : std::string()};
}

void log_chain_end(const Player& p, const ChainEngines& c, const Chain& chain, const Session& session,
                   const LateTelemetry& telemetry, const CadenceWatch& cadence,
                   const std::string& span_variant, std::int64_t bench_period_us) {
  const auto log = log_channel("app");
  log_summary(session);
  log->info("{}", cadence.summary());
  if (GpuTelemetry* const nvml = telemetry.get()) {
    // Playback energy: the NVML counter read again at the start and the end, at that very instant.
    const std::uint64_t energy_start_mj = telemetry.energy_start_mj();
    const std::uint64_t energy_end_mj = nvml->energy_mj(host_now_us());
    if (const auto per_frame =
            millijoules_per_frame(energy_start_mj, energy_end_mj, session.stats().new_frames))
      log->info("energy: {:.1f} J, {:.1f} mJ per new frame",
                static_cast<double>(energy_end_mj - energy_start_mj) / 1000.0, *per_frame);
  }
  if (p.options.bench_out) {
    write_bench_reading(*p.options.bench_out, gpu_facts(p.screen), session.stats(),
                        BenchChain{.level = static_cast<Tier>(p.options.bench_level.value_or(0)),
                                   .period_us = bench_period_us,
                                   .work_height = chain.running.work_height,
                                   .rife_model = chain.running.rife_model,
                                   .span_variant = span_variant,
                                   .engine = c.backend_name,
                                   .played = played_stages(c)});
  }
}

// The file stopped well before its end: said on what follows. A video opened by double-click then goes back
// to the home screen, which says why, rather than closing the window in the middle of an episode.
void note_cut_short(Player& p, const Chain& chain, const Session& session,
                    const std::optional<Refusal>& failure) {
  const std::optional<std::int64_t> cut_us = session.cut_short_at();
  if (!cut_us || !session.finished() || session.quit_asked() || failure) return;
  if (chain.reopen && !chain.next_file) return;  // the file is still growing: read again
  const std::string name = core::to_utf8(p.options.file.filename());
  const std::int64_t whole_us = session.view().duration_us;
  log_channel("app")->warn("{} stops at {} of {}: an incomplete file", name, format_position(*cut_us),
                           format_position(whole_us));
  p.cut_short = i18n::ui_tr_format("\"{}\" stops at {} of {}: the file may be incomplete", name,
                                   format_clock(*cut_us, whole_us), format_clock(whole_us, whole_us));
  if (!scripted_run(p.options) && !p.options.data_dir) p.back_home = true;
}

std::optional<Reopen> resolve_chain_reopen(Player& p, const ChainEngines& c, Chain& chain,
                                           const Session& session, const Pipeline& pipeline,
                                           const GrowingFile& opened_file, std::optional<Refusal>& failure) {
  // A stage stopped on a fatal refusal: a failure, never the end of an episode (no next episode).
  if (!failure && session.failure()) failure = *session.failure();
  if (failure && p.options.bench_out)
    tell_bench_parent(
        {.event = "refusal", .code = std::string(name(failure->code)), .detail = failure->detail});
  plan_follow_up(p, chain, session, pipeline, opened_file, failure);
  note_cut_short(p, chain, session, failure);
  // A refusal from the GPU stage during playback (enqueue, memory) retires a stage; the chain reopens at the
  // same place without it, with the notice and "Retry". A lost device stays a loss.
  if (failure && retreats(*failure, c) && retreat(p, c, *failure)) {
    failure.reset();
    chain.reopen = chain.running;
    chain.next_file.reset();
  }
  if (!chain.reopen || failure) return std::nullopt;
  p.kept = chain.kept;  // the reopened chain keeps the session shortcuts
  if (!chain_reopens(chain.reopen.has_value(), session.quit_asked())) {
    log_channel("app")->info("closed while the chain was about to reopen");
    if (*chain.reopen != chain.running) {  // a setting: written as the player leaves
      p.unsaved = chain.reopen;
      p.unsaved->volume = p.ui.controls().volume();
    }
    return std::nullopt;
  }
  Reopen reopen{.settings = *chain.reopen,
                .position_us = reopen_start_us(session, chain.reopen_at_us),
                .paused = session.paused() && !chain.next_file,
                .engines = chain.engines,
                .export_job = chain.export_job,
                .calibrate = chain.calibrate,
                .restart = chain.restart,
                .next_file = chain.next_file,
                .next_start_us = chain.next_start_us,
                .next_paused = chain.next_paused,
                .rederive = chain.rederive};
  reopen.settings.volume = p.ui.controls().volume();
  p.keep_tracks(tracks_for_settings(p.relaunch_tracks(), chain.running, reopen.settings));
  return reopen;
}

// True if the failure became a GPU loss here: a fatal refusal first seen elsewhere (NVDEC on waking).
bool check_post_teardown_health(const Player& p, const ChainEngines& c, std::optional<Refusal>& failure) {
  if (!failure) return false;
  std::optional<Refusal> lost = loss_behind(p, c, *failure);
  if (!lost) return false;
  failure = std::move(lost);
  return true;
}

// A GPU loss with a CUDA chain (keep_cuda_loss): the key that makes the relaunch play it under Vulkan.
void classify_chain_loss(const Player& p, const ChainEngines& c, Refusal& failure, bool near_sleep) {
  if (failure.code == RefusalCode::DeviceLost && keep_cuda_loss(p, c, failure, near_sleep))
    failure.key = std::string(kCudaCrashKey);
}

// A refusal of the ring or of the stage's start: a loss there is classified like one in playback.
Refusal classified_at_opening(const Player& p, const ChainEngines& c, Refusal refusal) {
  classify_chain_loss(p, c, refusal, loss_near_sleep(p.woke_us, suspend_aware_now_us()));
  return refusal;
}

// The teardown that follows takes seconds (joining threads, waiting for the GPU, engines): window visible and
// frozen, Windows marks it "Not responding" after five seconds (chain_end.h: what replaces its last frame).
void mask_before_teardown(Player& p, AfterChain after) {
  if (after == AfterChain::Leaves) {
    SDL_HideWindow(p.screen.window());
    SDL_SyncWindow(p.screen.window());
  } else if (after != AfterChain::Fails) {
    show_loading(p.screen, p.ui, i18n::ui_tr("Loading"));
  }
}

// The teardown begins. A player leaving for good (closing, relaunch) stops taking the files of other
// launches: nobody would read them (single_instance.h).
void guard_teardown(std::optional<CloseWatch>& guard, const Player& p, AfterChain after,
                    const std::optional<Reopen>& reopen) {
  if (after == AfterChain::Leaves || (p.paths.relaunch != nullptr && *p.paths.relaunch))
    mark_instance_closing();
  const bool asked = after == AfterChain::Leaves && p.quit;
  guard_chain_end(guard, p, !asked && !scripted_run(p.options),
                  relaunch_from_stuck(reopen, p.relaunch_tracks()));
}

// The preset's chain was built for CUDA; Vulkan plays it one tier lower (auto_bench.h): reopened rebuilt for
// it rather than played too heavy. The benchmark measures the requested chain as is.
bool rebuilt_for_vulkan(const Player& p, const PlaySettings& settings, const ChainEngines& c) {
  return c.moved_to_vulkan && settings.preset != Preset::Custom && !p.options.bench_out;
}

// Nobody reads the next launch's files any more once the player leaves, and its last writes wait for the
// disk. A failure has something to say first.
void refuse_files_if_leaving(const Session& session, const std::optional<Refusal>& failure) {
  if (session.quit_asked() && !failure && !session.failure()) mark_instance_closing();
}

}  // namespace

// --- run_chain ---

std::expected<std::optional<Reopen>, Refusal> run_chain(Player& p, PlaySettings settings,
                                                        std::int64_t start_us, bool start_paused) {
  // --- Preparing the engines ---
  // The crash steps of this chain (crash_dump.h): what a crash 40 minutes into playback must not blame on
  // the engines' loading.
  const std::string file_name = core::to_utf8(p.options.file.filename());
  note_crash_stage(std::format("preparing the chain of {} (engines, kernel verdict)", file_name));
  follow_window_display(p);  // a reopening after a move to another screen opens with that screen's facts
  settings = prepare_settings(p, settings, start_us, start_paused);
  const PlayOptions options = options_for(p.options, settings);
  // Set at the teardown, destroyed last: it also guards the destructors (telemetry joins its NVML thread).
  std::optional<CloseWatch> teardown;
  // A refused or cancelled stage lets the video play without it; the benchmark measures the requested chain
  // or nothing.
  const ResourcesAfterTeardown ring_release(p.screen);  // after the backend, then the reading
  auto prepared = prepare_chain(p, settings, p.options.bench_out ? nullptr : p.stages);
  if (auto reopen = prepared ? std::nullopt
                             : stopped_preparation(p, prepared.error(), settings, start_us, start_paused))
    return reopen;
  if (!prepared) return std::unexpected(std::move(prepared.error()));
  if (!*prepared) {  // q or the window closed during the engines' preparation
    p.quit = true;
    mark_instance_closing();
    return std::nullopt;
  }
  ChainEngines& c = **prepared;
  if (rebuilt_for_vulkan(p, settings, c))
    return Reopen{.settings = settings, .position_us = start_us, .paused = start_paused, .rederive = true};
  const ChainColor color = configure_hdr_and_live(p, settings, c);

  // --- File and threads ---
  const PipelineConfig config = pipeline_config(p, settings, options.file, c, start_us);
  LoopWake wake{.event = loop_wake_event()};  // lives longer than the chain, which calls it
  std::optional<Reopen> early_reopen;
  auto pipeline =
      open_chain_pipeline(p, settings, c, color.live, config, start_us, start_paused, early_reopen);
  if (!pipeline) return std::unexpected(classified_at_opening(p, c, std::move(pipeline.error())));
  if (!*pipeline) return early_reopen;
  (*pipeline)->inbox().set_waker(&LoopWake::push, &wake);
  const WriteWatch watching(p.screen, &LoopWake::push, &wake);  // 6.5

  // --- Session and chain ---
  const LateTelemetry telemetry(p.screen.device());  // opened on its thread
  ChainStats chain_stats(*color.live, *c.backend->kernels(), c.interpolates(), std::string(c.motion_name()),
                         fps_of(p.video.frame_rate), &telemetry);
  SessionConfig session_config =
      make_session_config(p, settings, options, **pipeline, color, chain_stats, start_us);
  const std::int64_t bench_period_us = session_config.display_period_us;
  Session session(std::move(session_config), (*pipeline)->stages(), p.screen, (*pipeline)->clock());
  if (start_paused) session.command(cmd::Pause{});
  Chain chain = make_chain(p, c, session, **pipeline, color, settings);
  carry_session(chain, p.stages, p.dropped_subtitles, p.subtitle_track, p.manual_tracks);
  const auto flash_dims = link_flash_dims(p.screen, chain);
  apply_oled_care(chain, settings);

  // --- Writes, main loop and end ---
  std::shared_ptr<std::ofstream> stats = open_stats_file(options.stats);
  std::vector<Input> actions = start_chain_session(p, c, session, settings, start_us);
  for (const Dropped& drop : std::exchange(p.waiting_drops, {})) take_drop(chain, drop, host_now_us());
  // play.toml, the position and Auto's memory are written on their thread, without waiting for the disk.
  LatestWriter writer;
  if (p.shots != nullptr) p.shots->writer = &writer;  // the shot cache too
  std::optional<StatsSink> stats_sink;                // --stats is written on this same thread
  if (stats) stats_sink.emplace(stats, writer);
  const std::unique_ptr<ShotWork, void (*)(ShotWork*)> shots_writer(
      p.shots, [](ShotWork* shot_work) { shot_work->writer = nullptr; });
  DisplayState screen_state = make_display_state(p);
  clear_episodes(p);
  std::optional<Refusal> failure;
  LoopRunner loop{.p = p,
                  .c = c,
                  .chain = chain,
                  .session = session,
                  .pipeline = **pipeline,
                  .writer = writer,
                  .stats_sink = stats_sink,
                  .wake = wake,
                  .screen_state = screen_state,
                  .keys = configured_keys(),
                  .actions = actions,
                  .source_fps = fps_of(p.video.frame_rate)};
  note_crash_stage(std::format("playing {}", file_name));
  loop.run(failure);
  note_crash_stage(std::format("closing the chain of {}", file_name));
  refuse_files_if_leaving(session, failure);
  loop.finish_writes();
  p.quit = session.quit_asked();
  log_chain_end(p, c, chain, session, telemetry, loop.cadence, color.span_variant, bench_period_us);
  std::optional<Reopen> reopen =
      resolve_chain_reopen(p, c, chain, session, **pipeline, loop.opened_file.growing, failure);
  if (!reopen) p.discord.show(std::nullopt);  // the home screen or the exit: no more episode to show

  // --- Teardown ---
  // Shutdown order: slots, threads, engine, backend (ring imports), then the ring (ring_release).
  p.stop_at(session.kept_target_us(), session.paused() || loop.lost_paused);  // relaunch paused
  // A GPU loss with a CUDA chain: our kernels' crash, a second loss with the same chain (a TDR) or a first
  // one (keep_cuda_loss). Kept, the relaunched chain moves to Vulkan instead of losing the device again; a
  // loss around a sleep is not held against CUDA.
  const bool near_sleep = loop.lost_on_gap || loss_near_sleep(p.woke_us, suspend_aware_now_us());
  if (failure && failure->code == RefusalCode::DeviceLost) p.screen.flush();  // a lost device shows there
  if (failure) classify_chain_loss(p, c, *failure, near_sleep);
  if (failure && failure->code == RefusalCode::DeviceLost &&
      p.loss_right.allows(loss_reason(*failure), core::unix_now_s()))
    (void)ask_relaunch(p.paths, p.options.file, p.stopped_at_us, p.stopped_paused, loss_reason(*failure),
                       p.relaunch_tracks());
  const AfterChain after = after_chain(reopen.has_value(), p.quit, failure.has_value(), p.back_home);
  guard_teardown(teardown, p, after, reopen);
  session.end();
  p.screen.flush();
  mask_before_teardown(p, after);
  chain_stats.stop();  // its reading reads the backend's kernels, destroyed by prepared->reset()
  pipeline->reset();
  // Lost only now: classified here, the relaunch follows in play() (LossRelaunch reads the key).
  if (check_post_teardown_health(p, c, failure) && failure) classify_chain_loss(p, c, *failure, near_sleep);
  keep_gpu_profile(c.backend->kernels()->gpu_profile(), options.stats, p.options.bench_out);  // 0.2
  prepared->reset();
  if (failure) return std::unexpected(std::move(*failure));
  return reopen;
}

}  // namespace kirari::app::play
