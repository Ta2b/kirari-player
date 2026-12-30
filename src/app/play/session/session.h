// Playback session of the main thread: epochs, startup, pause, seek, choice of the frame at each vsync,
// subtitles, slot returns, end of playback.
//
// Clock: the master (audio, or the host clock without an audio track) gives the media time; the session shows
// the frame whose pts has been reached and returns the slots of the overtaken frames.
//
// Startup: at opening and after each seek, the clock is paused. The epoch's first frame is shown as soon as
// it arrives, then the clock starts from its pts (unless a pause was requested), so that the sound never gets
// ahead of the picture after a seek.
//
// Seek: Pause, Flush{e + 1} to all threads then Seek to the source thread; frames and subtitles of epoch < e
// + 1 are thrown away when they arrive.
#pragma once

#include <cstdint>
#include <expected>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "app/play/player/links.h"
#include "app/play/session/cadence_watch.h"
#include "app/play/session/chapters.h"
#include "app/play/session/edition_plan.h"
#include "app/play/session/frame_queue.h"
#include "app/play/session/frame_stats.h"
#include "app/play/session/overlay_hold.h"
#include "app/play/session/pixel_shape.h"
#include "app/play/session/subtitle_queue.h"
#include "app/play/settings/settings.h"
#include "app/play/ui/controls.h"
#include "chain/run/frame_latency.h"
#include "chain/run/pair_marks.h"
#include "core/clock.h"
#include "core/error_folder.h"
#include "core/messages.h"
#include "core/phase_trim.h"
#include "core/ring.h"
#include "core/shown_area.h"
#include "core/vsync_index.h"
#include "subs/subtitle_frame.h"
#include "subs/subtitle_renderer.h"

namespace kirari::app::play {

// --- Constants and chain measurements ---

// Fixed cadence: margin under the screen's period, to present before the targeted vsync.
inline constexpr std::int64_t kCadenceSlackUs = 500;
// Subtitle requests in flight at most, and kept answers: together, render never holds more than
// kMaxAtlasesInFlight − 1 atlases (contract of subs/subtitle_frame.h). A moving sign or a karaoke changes at
// every frame: the kept answers cover the deepest ring, each frame shows its own subtitles.
inline constexpr std::size_t kMaxSubtitleRequests = 3;
// Subtitles follow the clock, not the frame: a change in the track is requested at its exact instant, early
// enough for libass to have rendered it (a new line in 4K, with its glyphs to draw).
inline constexpr std::int64_t kSubtitleChangeLeadUs = 250'000;
inline constexpr std::size_t kMaxSubtitleChanges = 8;
// How long a jump to the next line waits for the track to be read up to it (Stages::find_next_line): a later
// one would surprise.
inline constexpr std::int64_t kNextLineWaitUs = 5'000'000;
inline constexpr std::size_t kMaxKeptSubtitles = subs::kMaxAtlasesInFlight - kMaxSubtitleRequests - 1;
static_assert(kMaxKeptSubtitles >= kMaxRingSlots);

// Measurements the session does not hold itself (RIFE counters, video memory), read at each OSD refresh;
// nothing when the measurement does not exist.
class StatsSource {
 public:
  virtual ~StatsSource() = default;
  // The interpolation counters, details of the "Interpolation" section; empty: no interpolation.
  virtual std::vector<OsdLine> rife() const = 0;
  // Not const: the first read can start the thread that takes the measurement.
  virtual std::optional<std::string> memory() = 0;
  // Load, clocks, power and temperature of the card: a section and its details; empty without telemetry.
  virtual std::vector<OsdLine> gpu() { return {}; }
  // Nominal period of the output frames (the source's, divided by RIFE's factor); 0: unknown. Without it, the
  // session does not count missed frames.
  virtual std::int64_t output_period_us() const { return 0; }
  // The same cadence, exact (frames per second): display sync locks onto it; 0: unknown.
  virtual double output_fps() const { return 0.0; }
  // Fast mode: no targeted cadence, the output follows what the card produces. The OSD then only shows the
  // measured cadence, without a target (which would only be the service step rounded to the vsync).
  virtual bool uncapped() const { return false; }
  // Period of a source frame (the frame stepping step); 0: unknown.
  virtual std::int64_t source_period_us() const { return 0; }
  // Source frames gpu skipped before computing them, already past: the chain is not keeping up.
  virtual std::uint64_t skipped() const { return 0; }
  // Pair debugging: the verdict of the pair the shown frame comes from (pair_marks.h); nothing outside a
  // noted pair.
  virtual std::optional<PairVerdict> pair_verdict(const RingFrame& /*frame*/) const { return std::nullopt; }
};

// --- Configuration ---

// The viewer's subtitles, as subs::RenderTarget takes them.
struct ViewerSubtitles {
  float scale = 1.0F;     // font_scale
  float position = 0.0F;  // line_position
  subs::SubtitleStyle style;
  friend bool operator==(const ViewerSubtitles&, const ViewerSubtitles&) = default;
};
ViewerSubtitles viewer_subtitles(const PlaySettings& settings);

struct SessionConfig {
  // An output frame seen written by the GPU (host_now): auto mode derives the pair's cost from it.
  std::function<void(const RingFrame&, std::int64_t)> on_written;
  std::int64_t start_us = 0;     // > 0: exact seek at opening
  std::int64_t duration_us = 0;  // 0: unknown; bounds relative seeks
  // Of the picture and the sound alone (media::Demuxer::played_duration_us); 0: unknown.
  std::int64_t played_duration_us = 0;
  std::vector<ChapterMark> chapters;  // of the file, in order
  std::vector<PlayPart> parts;        // ordered edition played in its order; empty: the file
  std::int64_t stop_after_us = 0;     // quits after this playback time; 0 never
  // The statistics start again this long after the first presentation; 0 never. A benchmark run: its
  // child's cold start (engines loaded, first inferences, kernel verdict) is not the chain's steady state.
  std::int64_t measure_after_us = 0;
  std::int64_t fullscreen_after_us = 0;  // switches to full screen after this time; 0 never
  bool subtitles = false;                // a track is chosen: request their images
  int video_width = 0;                   // storage size of the video, for libass
  int video_height = 0;
  double video_sar = 0.0;   // pixel aspect of the track (width / height); 0: unknown, the frames say it
  double stream_sar = 0.0;  // the one its stream says, without the container (PixelShape); 0: unknown
  std::optional<subs::VideoMatrix> video_matrix;  // VSFilter colors
  ViewerSubtitles viewer_subtitles;               // the size, place and style of the subtitles
  std::int64_t subtitle_delay_us = 0;             // > 0: subtitles later
  std::string file;                               // the file's name
  ChainLines chain;                               // models, sizes, engine
  std::vector<OsdLine> tracks;                    // video, audio and subtitle tracks
  std::string output;                             // screen output (HDR10 or SDR)
  std::int64_t display_period_us = 0;             // screen refresh period; 0: measured
  double display_hz = 0.0;                        // the same refresh, exact; 0: unknown
  // Display sync: on a fixed-rate screen, playback speeds up or slows down by at most 0.125 % so that each
  // frame holds a whole number of vsyncs (no frame doubled or skipped by drift); the audio follows by
  // resampling. Without a possible lock, the audio stays master.
  bool display_sync = false;
  int swapchain_depth = 2;  // frames the screen's queue keeps at most
  // Delay between choosing a frame and its appearance on screen; 0: estimated (render, vsync wait, screen
  // queue). The session chooses the frame whose pts falls at its appearance.
  std::int64_t video_latency_us = 0;
  // Fixed cadence: the image is presented again at each screen period even without a change, so that VRR
  // stays at a constant frequency (a varying frequency makes dark scenes flicker on an OLED). No effect if
  // the period is unknown.
  bool steady_cadence = false;
  // The choice by vblank, which the player always turns on: with the measured vblank grid
  // (Screen::vblank_grid), the frame is chosen by the number of its vblank, with hysteresis near the middle
  // (core::VsyncPicker); and, in VRR at the TimingAbsolute level, the frame goes out with its pts's date
  // (ShowRequest::target_us). False: the choice by pts alone, which the tests without a grid keep.
  bool vsync_index = false;
  std::int64_t vrr_floor_us = 0;  // VRR armed: screen floor (core/vrr_floor.h); 0: no re-presentation
  StatsSettings stats;            // displayed measurements (Tab toggles them all)
  StatsSource* extra = nullptr;   // lives longer than the session
  // The frames' lag, from their submission by gpu to their writing as seen by main: the session measures it,
  // gpu reads it. Lives longer than the session; nothing: no measurement.
  FrameLatency* latency = nullptr;
};

// --- Record of a presentation ---

// One line per presentation, for --stats.
struct PresentRecord {
  std::int64_t seq = 0;  // rank of the successful presentation, from 1
  std::int64_t host_us = 0;
  std::int64_t pts_us = 0;
  bool fresh = false;
  std::int64_t acquire_us = 0;     // wait for a swapchain image
  std::int64_t render_us = 0;      // composition submitted, acquisition excluded
  std::int64_t queue_wait_us = 0;  // time spent in swap_buffers (ScreenTiming::queue_wait_us)
  std::int64_t vsync_us = 0;       // a vsync seen by the acquisition (ScreenTiming::vsync_us); 0: none
  std::int64_t interval_us = 0;    // since the previous new frame; 0 for a redraw
  std::int64_t dropped = 0;        // total of skipped frames
  // What requested the presentation: "i" new frame, "s" subtitles, "o" OSD, "u" interface, "t" output size;
  // several letters if several changed.
  std::string why;
  std::int64_t missing = 0;         // total of missed frames (FrameStats::missing)
  std::int64_t lag_us = 0;          // lag of the new frame behind the clock; 0 for a redraw
  std::int64_t uninterpolated = 0;  // total of instants without a frame on purpose (FrameStats)
  std::int64_t display_gpu_us = 0;  // GPU time of the display (ScreenTiming); 0: not recorded
  // Presentation feedback (ScreenTiming): the identifier of this one, then the last feedback read back.
  std::uint64_t present_id = 0;
  std::uint64_t feedback_id = 0;
  std::int64_t target_us = 0;
  std::int64_t visible_us = 0;
  std::int64_t vsync_k = -1;
  std::string level = "open";
  // From the oldest user input (mouse, keyboard) to this presentation that shows it; 0: no input waiting
  // (responsiveness during playback).
  std::int64_t input_us = 0;
};

// --- Session ---

class Session {
 public:
  Session(SessionConfig config, Stages& stages, Screen& screen, const MasterClock& clock);

  // At opening: seek to start_us if needed.
  void begin(std::int64_t host_now);
  void handle(MainInbox::Message&& message);
  // User command (keys, interface): pause, seek, volume, statistics, quit.
  void command(const Command& command);
  void toggle_fullscreen();
  // Subtitles shown or not (track chosen or none): requests and answers stop.
  void set_subtitles(bool on);
  // Subtitle size, position and style: the next requests carry it, and the frame on screen is requested
  // again.
  void set_viewer_subtitles(const ViewerSubtitles& wanted);
  void set_subtitle_delay(std::int64_t delay_us);
  // The part of the picture on screen (bar_trim.h): the frame and its subtitles are placed again.
  void set_shown_area(const ShownArea& area);
  // Displayed measurements, read again at the next round.
  void set_stats(const StatsSettings& stats);
  void set_steady_cadence(bool on) { config_.steady_cadence = on; }
  void set_vrr_floor(std::int64_t floor_us) { config_.vrr_floor_us = floor_us; }
  void set_display_sync(bool on) { config_.display_sync = on; }  // at the next round
  // A render setting (grade, finish, HDR) has changed: the held image is recomposed at the next round, even
  // if nothing else moved (presentation is on demand).
  void request_present() { present_requested_ = true; }
  // A setting the chain applies before the ring (reduction, grade or debanding done on the source, look):
  // while paused, the held frame is already computed and a recomposition would show it again as it was. It is
  // recomputed by an exact seek on its source, kHeldRefreshUs after the last change (a dragged slider does
  // not start a seek per interface frame). chain: the setting acts in the chain whatever happens (reduction);
  // otherwise only if the held frame was graded or debanded before the ring.
  void refresh_held(std::int64_t host_now, bool chain);
  void set_video_latency(std::int64_t latency_us) { config_.video_latency_us = latency_us; }
  // The opening and the ending found without chapters (theme_finder.h), put onto the file's chapters: a new
  // search replaces the previous one.
  void set_themes(const EpisodeThemes& themes) {
    if (!themes_) file_chapters_ = config_.chapters;
    config_.chapters = with_themes(file_chapters_, themes);
    themes_ = themes;
  }
  const std::optional<EpisodeThemes>& themes() const { return themes_; }
  const std::vector<ChapterMark>& file_chapters() const {
    return themes_ ? file_chapters_ : config_.chapters;
  }
  double speed() const { return speed_; }  // playback speed applied (1: no lock)
  const StatsSettings& stats_settings() const { return show_stats_; }
  // The tracks and the output have changed (track chosen, HDR): read again at the next round.
  void set_tracks(std::vector<OsdLine> tracks);
  void set_output(std::string output);
  void set_chain(ChainLines chain);
  // One round: chooses the frame, then composes and presents only if something changed (new frame, subtitles,
  // OSD, interface, output size); nothing otherwise. Returns the slots. A refusal from the screen is returned
  // as is: the loop stops.
  std::expected<std::optional<PresentRecord>, Refusal> tick(std::int64_t host_now, const UiFrame& ui = {});
  // Returns all the held slots and stops the threads.
  void end();

  bool finished() const { return finished_; }
  // Playback went by itself to the end of what the file holds: not q, a failure, nor a change of size.
  bool played_out() const { return finished_ && !quit_ && !failure_ && !resized_; }
  // The fatal refusal of a stage that ended playback (the first one): an error, not an end of file.
  // std::nullopt after a normal end, a requested stop or a size change.
  const std::optional<Refusal>& failure() const { return failure_; }
  // Where the file stops, when it ends well before the duration it announces: an unfinished download, or a
  // damaged end. Nothing for a file the source gave up (failure).
  std::optional<std::int64_t> cut_short_at() const;
  // The oldest refusal to say on screen by a short message, what playback goes on without (a refused seek,
  // no sound, no subtitles); returned once. Internal refusals stay in the log and the OSD.
  std::optional<Refusal> take_notice() {
    if (notices_.empty()) return std::nullopt;
    Refusal oldest = std::move(notices_.front());
    notices_.erase(notices_.begin());
    return oldest;
  }
  // The delay between presenting a frame and its display, as chosen for frame selection.
  std::int64_t visible_delay_us() const { return display_delay_us(display_period()); }
  // After a round without presentation, how long the loop can sleep: until the next frame's deadline if it is
  // written (half a millisecond before), 1 ms if its GPU writing is finishing, 4 ms without a frame (its
  // arrival wakes the loop).
  std::int64_t idle_wait_us(std::int64_t host_now);
  // The window changed screen: new period and new frequency, display sync follows them.
  void set_display(std::int64_t period_us, double hz);
  // The adopted frequency and period: those of the presentation feedback when the vblank grid is measured
  // (164.78 Hz and not the announced 165), otherwise those given to set_display; 0: unknown.
  double display_hz() const { return config_.display_hz; }
  std::int64_t display_period_us() const { return config_.display_period_us; }
  bool resize_asked() const { return resized_; }                 // the source changed size: reopen the chain
  bool seeking() const { return pending_seek_us_.has_value(); }  // until the first frame of the last seek
  bool quit_asked() const { return quit_; }  // q or window closed, not the end of the file
  bool paused() const { return paused_; }
  // Windowed, the image goes through the compositor, one more frame before the screen.
  void set_composited(bool composited) { composited_ = composited; }
  std::uint32_t epoch() const { return epoch_; }
  // The last frame received from the GPU for the current epoch (the most advanced in the queue); nullptr:
  // none.
  const RingFrame* newest_frame() const { return newest_ && newest_->epoch == epoch_ ? &*newest_ : nullptr; }
  const FrameStats& stats() const { return stats_; }
  const std::vector<std::string>& refusals() const { return refusals_; }
  // The target of an exact seek that shows the frame on screen again (that of the seek in progress, if any).
  std::int64_t shown_target_us() const;
  // That target for what comes back to it later, a resync or a relaunch; kNoPts before any frame.
  std::int64_t kept_target_us() const;
  std::vector<OsdLine> osd_lines() const;
  // The OSD lines recomposed at most every kOsdPeriodUs: true if they changed.
  bool refresh_osd(std::int64_t host_now);
  // What the playback bar shows: the position (the target of a seek in progress, otherwise the frame on
  // screen), the duration, the pause, full screen, the statistics.
  ControlsView view() const;
  // The start of the previous line (direction −1) or the next one (+1), according to the last subtitle image
  // received; nothing without subtitles, or without a line on that side (cmd::SubtitleSeek).
  std::optional<std::int64_t> subtitle_line(int direction) const {
    return direction < 0 ? previous_line_us_ : next_line_us_;
  }

 private:
  void seek_to(std::int64_t target_us, bool exact);
  void on_frame(const RingFrame& frame);
  void on_subtitles(subs::SubtitleFrame&& frame);
  void on_refusal(const StageRefusal& refusal);
  void on_subtitle_refusal(const Refusal& refusal);  // a non-fatal refusal of the subs thread
  void tell(Refusal refusal);                        // to notices_
  // The source abandoned playback (drive unplugged, share lost): its end of stream is not the end of the
  // video. A failure, which says so and does not move on to the next episode.
  void on_stream_ended(const StreamEnded& end) {
    if (end.epoch != epoch_) return;
    stream_ended_ = true;
    read_ = end.read;
    if (read_lost_ && !failure_) {
      failure_ = std::move(read_lost_);
      failure_from_read_ = true;
    }
  }
  // between: where the picture of that instant stands, for the signs that follow it.
  void request_subtitles(std::int64_t pts_us, std::uint32_t epoch, const std::optional<Between>& between);
  // The same for an instant without a frame, at the pace of the last interpolated pair.
  std::optional<Between> between_at(std::int64_t pts_us) const;
  void retire(const RingFrame& frame);
  void retire_written();                        // the frames returned before being written, which are now
  void measure_latency(std::int64_t host_now);  // the frames written since the previous round
  void take(const RingFrame& frame);            // it becomes the frame on screen
  void choose(std::int64_t host_now);
  bool step_from_queue();  // next frame of the queue, while paused, without a seek
  void check_end(std::int64_t host_now);
  void follow_plan(const EditionPlan::Step& step);  // jumps to the next part, or ends playback
  ShowRequest show_request(const UiFrame& ui, const subs::SubtitleFrame* subtitles) const;
  bool repeats_expected(bool overlay) const;
  std::optional<PairTint> pair_tint_now() const;
  // A presentation has just been rendered. If it is the first frame of an epoch, the clock starts from its
  // pts now, and --seconds counts from here: started at the frame choice, it would run during this first
  // render (shader compilation, more than a second under lavapipe without a cache) and playback would skip as
  // many frames.
  void shown_at(std::int64_t at_us) {
    shown_once_ = true;
    shown_at_us_ = at_us;
    if (!fresh_) last_repeat_host_us_ = at_us;  // a frame presented again (repeats_expected)
    if (!start_pts_) return;
    if (!paused_) send_play(epoch_, *start_pts_);
    if (!playing_since_us_) playing_since_us_ = at_us;
    start_pts_.reset();
  }
  void watch_clock(const ClockSnapshot& now, std::int64_t host_now);
  bool follow_jump();
  // The file was read to its end, in its own order: read_ then says how far it goes.
  bool read_whole() const;
  // Play and Pause to the clock; refused (audio box full), repeated by retry_clock at each round.
  void send_play(std::uint32_t epoch, std::int64_t media_us);
  void send_pause();
  void retry_clock();
  void retry_pending(std::int64_t host_now);  // refused seeks and clock commands, at the round that is theirs
  std::optional<cmd::SetVolume> pending_volume_;  // refused by the audio box, sent again by retry_pending
  std::optional<cmd::SetAudioDelay> pending_audio_delay_;
  void resume();                         // cmd::Play
  void step_frame(int direction);        // cmd::StepFrame
  std::int64_t shown_source_us() const;  // where the source on screen starts
  // The sections of the statistics (session_osd.cpp).
  void file_lines(const StatsSettings& show, std::vector<OsdLine>& lines) const;
  void chain_lines(const StatsSettings& show, std::vector<OsdLine>& lines) const;
  void display_lines(const StatsSettings& show, std::vector<OsdLine>& lines) const;
  void frame_lines(std::vector<OsdLine>& lines) const;
  void card_lines(std::vector<OsdLine>& lines) const;
  struct ClockRetry {
    bool play = false;
    std::uint32_t epoch = 0;
    std::int64_t media_us = 0;
  };
  std::optional<ClockRetry> clock_retry_;
  // The last step forward: the frame it started from and its target.
  struct StepMark {
    std::int64_t from_pts_us = 0;
    std::int64_t target_us = 0;
  };
  std::optional<StepMark> last_step_;
  bool stepped_in_queue_ = false;  // a step taken from the queue, the audio left paused
  // Seek refused by the source without a position found again: the instant it is replayed, and the next
  // delay.
  std::optional<std::int64_t> seek_lost_at_us_;
  std::int64_t seek_lost_wait_us_ = 2'000'000;

  SessionConfig config_;
  std::optional<EpisodeThemes> themes_;     // set_themes already passed
  std::vector<ChapterMark> file_chapters_;  // the chapters from before set_themes
  Stages& stages_;
  Screen& screen_;
  const MasterClock& clock_;

  std::uint32_t epoch_ = 0;
  bool prerolling_ = true;                        // the epoch has no shown frame yet
  std::optional<std::int64_t> preroll_since_us_;  // the epoch's first frame is waiting for its subtitles
  bool composited_ = false;                       // windowed, one compositor frame before the screen
  bool stepped_ = false;  // a frame stepped forward while paused, to show at the next round
  bool paused_ = false;   // pause requested by the user
  bool stream_ended_ = false;
  media::ReadExtent read_;  // what the source read up to that end
  bool finished_ = false;
  std::optional<Refusal> failure_;
  std::optional<Refusal> read_lost_;  // playback abandoned by the source in the current epoch
  bool failure_from_read_ = false;    // failure_ is read_lost_'s: a seek reads the file again
  bool resized_ = false;
  bool quit_ = false;
  EditionPlan plan_;                             // the parts of an ordered edition
  bool plan_jump_ = false;                       // the seek in progress comes from the plan: it does not
                                                 // recompute it
  std::optional<std::int64_t> pending_seek_us_;  // target of the last seek, until its first frame
  std::int64_t sought_us_ = kNoPts;              // the same if the seek was exact, kept after that frame
  // The last relative seek (a held arrow): its target and when. The next one of a burst starts from it, not
  // from the keyframe it landed on, which can be behind it (a GOP longer than the step).
  struct RelativeBurst {
    std::int64_t target_us = 0;
    std::int64_t at_us = 0;
    bool forward = true;
  };
  std::optional<RelativeBurst> burst_;
  // Seek for which a box refused the Flush or the Seek: replayed by tick, until everything goes through.
  struct SeekRetry {
    std::int64_t target_us = 0;
    bool exact = false;
    std::int64_t at_us = 0;
  };
  std::optional<SeekRetry> retry_seek_;
  std::int64_t last_tick_us_ = 0;  // host instant of the last tick
  std::int64_t input_at_us_ = 0;   // the oldest input not yet presented (UiFrame::input_at_us)
  std::optional<std::int64_t> clock_stalled_since_us_;  // frames are waiting for a stopped clock
  std::int64_t audio_stall_grace_us_ = 1'500'000;
  std::optional<std::int64_t> resumed_at_us_;  // the last resume, whose clock may still be stopped

  FrameQueue queue_;
  std::optional<RingFrame> newest_;   // newest_frame
  std::optional<RingFrame> current_;  // shown, slot held by main
  std::vector<RingFrame> late_;       // reserved once, reused at each round
  core::VsyncPicker vsync_picker_;    // SessionConfig::vsync_index
  std::int64_t target_host_us_ = 0;   // the host instant where the chosen frame's pts falls (0: none)
  std::optional<RingFrame> pick(const ClockSnapshot& now, std::int64_t host_now, std::int64_t lead_us);
  std::vector<RingFrame> unwritten_;   // returned by main before being written: sent once written
  std::vector<RingFrame> unmeasured_;  // received, not yet seen written: their lag remains to be measured
  SubtitleQueue subtitles_{kMaxKeptSubtitles};
  std::optional<std::int64_t> previous_line_us_;  // subtitle_line
  std::optional<std::int64_t> next_line_us_;
  std::size_t subtitle_requests_ = 0;  // requests of the epoch without an answer
  // Answers still owed for requests made before the delay, the size or the switch changed: subs answers in
  // order, so the next ones are thrown away instead of being shown for a frame.
  std::size_t stale_subtitle_answers_ = 0;
  // The subtitles change look (delay, size, turned on): the answers ahead of the screen and those still owed
  // are out of date, the frame on screen requests its own again (while paused too).
  void redo_subtitles();
  // The most recent instant whose request had to wait for an answer: the only one that counts, the previous
  // ones would have given subtitles already out of date.
  struct WaitingRequest {
    std::int64_t pts_us = 0;
    std::optional<Between> between;
  };
  std::optional<WaitingRequest> subtitle_waiting_;
  std::optional<Between> last_between_;  // of the newest frames; nothing: the picture is not interpolated
  // Subtitles of a held frame: without a new frame, a still shot would freeze them. The pts of the last
  // request moves forward on the source grid as long as the clock is ahead of the shown frame by more than
  // one period.
  std::optional<std::int64_t> subtitle_pts_;
  std::optional<std::int64_t> held_subtitle_pts_;  // the pts to read during a hold; empty: the frame's
  // The track changes announced by the answers (SubtitleFrame::next_change_us), not yet requested: each one
  // is requested at its exact instant, kSubtitleChangeLeadUs before the clock reaches it.
  std::vector<std::int64_t> subtitle_changes_;
  // The last one requested: every frame before it still announces it.
  std::int64_t change_asked_us_ = kNoPts;
  void note_subtitle_change(std::optional<std::int64_t> change_us);
  void request_changes(const ClockSnapshot& now, std::int64_t host_now);
  // The subtitle instant of this round's presentation: the clock's when it appears, never before the shown
  // frame; while paused or without a clock, the frame's.
  std::int64_t subtitle_time(std::int64_t host_now) const;
  void follow_subtitles(std::int64_t host_now, const UiFrame& ui);
  // The placement of the subtitles (session_subtitles.cpp): the target of a request, and the frame on screen
  // that requests its own again when the output size changes (while paused too) or when the player's bar
  // appears or disappears (libass lifts the dialogue, not the signs).
  subs::RenderTarget subtitle_target(OutputSize size);
  void place_subtitles(const UiFrame& ui);
  // SubtitlesOutdated received: the frame held by a pause requests its own again, once, which nothing else
  // would do. Up to outdated_until_us_, the frames were requested before the line was read.
  void note_outdated_subtitles();
  void renew_outdated_subtitles();
  std::optional<std::int64_t> outdated_until_us_;
  std::int64_t renewed_us_ = kNoPts;  // the last frame renewed since
  void seek_line(int direction);      // cmd::SubtitleSeek
  // The next line was not known when asked for: the jump goes out as soon as it is, before this time.
  std::optional<std::int64_t> line_wanted_until_us_;
  OutputSize placed_size_;                                   // size of the last request
  double placed_aspect_ = 0.0;                               // its pixel shape
  ShownArea placed_area_;                                    // and the part of the picture shown
  ShownArea area_;                                           // now (set_shown_area)
  PixelShape shape_{config_.video_sar, config_.stream_sar};  // of the frame on screen
  float line_lift_ = 0.0F;  // lift requested from libass (controls.h, line_lift)
  // The held image is presented again at equal intervals under the VRR floor: the wanted interval, 0 if
  // inactive.
  std::int64_t floor_step_us_now(std::int64_t host_now) const;
  void begin_tick(std::int64_t host_now, std::int64_t input_at_us);  // UiFrame::input_at_us kept
  std::int64_t input_shown(std::int64_t present_us);                 // PresentRecord::input_us, then
                                                                     // forgotten

  bool fresh_ = false;                 // this round shows a new frame
  std::int64_t first_present_us_ = 0;  // the first presentation, for measure_after_us
  bool measure_restarted_ = false;
  bool shown_once_ = false;  // a presentation has taken place: the next one only if something changes
  // What the subtitles of the last presentation showed: a more recent answer with the same content (same
  // atlas, same rectangles) does not recompose the screen.
  struct SubtitleLook {
    std::uint64_t generation = 0;  // 0: no subtitle
    std::vector<subs::SubtitleRect> rects;
    friend bool operator==(const SubtitleLook&, const SubtitleLook&) = default;
  };
  static SubtitleLook look_of(const subs::SubtitleFrame* frame);
  static bool same_look(const SubtitleLook& shown, const subs::SubtitleFrame* frame);
  // The subtitles of the frame shown at this round: the flicker defect (a frame without an answer while
  // others are waiting, counted at presentation) and the change of appearance, compared in place.
  struct SubtitleTick {
    const subs::SubtitleFrame* frame = nullptr;
    bool gap = false;
    bool changed = false;
  };
  SubtitleTick subtitles_now(std::int64_t host_now);
  SubtitleLook shown_subtitles_;
  OutputSize shown_size_;         // output size of the last presentation
  std::int64_t shown_at_us_ = 0;  // host instant of the last presentation
  bool present_requested_ = false;
  std::optional<std::int64_t> refresh_at_us_;  // refresh_held: the seek of the held frame, at this time
  void refresh_due(std::int64_t host_now);
  // The interface and the OSD wait for the new frame when it is close (overlay_hold.h).
  OverlayHold overlay_;
  bool overlay_due(std::int64_t host_now, const UiFrame& ui, bool& osd_changed) {
    const bool hold =
        overlay_holds(paused_, stats_.last_new_present_us, host_now, pacing_period_us(), display_period());
    const bool ui_new = ui.changed || (ui.draw != nullptr) != shown_ui_;
    if (ui_new && ui_since_us_ == 0) ui_since_us_ = host_now;
    const OverlayHold::Due due = overlay_.note(osd_changed, ui_new, hold, fresh_);
    osd_changed = due.osd;
    if (due.ui) stats_.ui_wait.add(host_now - std::exchange(ui_since_us_, 0));
    return due.ui;
  }
  std::int64_t ui_since_us_ = 0;                  // the first interface change not yet presented
  bool shown_ui_ = false;                         // the last presentation had an interface
  StatsSettings show_stats_;                      // displayed measurements
  std::vector<OsdLine> osd_;                      // read again every kOsdPeriodUs
  std::optional<std::int64_t> osd_at_us_;         // nothing: to read again at the next round
  std::optional<std::int64_t> playing_since_us_;  // host instant of the first frame
  std::optional<std::int64_t> start_pts_;         // first frame chosen, clock not started yet
  std::int64_t last_fresh_host_us_ = 0;
  std::int64_t last_repeat_host_us_ = 0;  // host instant of the last presentation without a new frame
  bool fullscreen_done_ = false;
  FrameStats stats_;
  ReadySeen ready_seen_;               // the time each frame was seen written (cadence_watch.h)
  std::vector<std::string> refusals_;  // last refusals, for the OSD
  ErrorFolder refusal_lines_;          // all of them, for the log
  std::vector<Refusal> notices_;       // see take_notice()

  // The expected period between two new frames, 0 if unknown; and the measurement of a new frame, at the
  // instant it appears.
  std::int64_t pacing_period_us() const;
  void pace(const RingFrame& frame, std::int64_t visible_us);
  // A presentation counted in the statistics, which start again once after the warm-up
  // (SessionConfig::measure_after_us).
  void count_presented(std::int64_t render_us, std::int64_t present_us, bool fresh, std::int64_t period);
  // Display sync: the speed that locks the output, requested when it changes.
  void follow_display();
  // The filling of the screen's queue, smoothed: an acquisition that waited for a free image (more than a
  // quarter of a period, and at least kAcquireBlockedUs) found the FIFO queue full (it is the acquisition
  // that waits for the screen, not swap_buffers).
  void note_queue_wait(std::int64_t acquire_us, std::int64_t period);
  std::int64_t display_period() const;  // the screen's period, known, measured or assumed
  std::int64_t display_delay_us(std::int64_t period) const;
  // The lead of the frame choice by pts threshold: the display delay and half a period of rounding.
  std::int64_t pick_lead_us(std::int64_t period) const { return display_delay_us(period) + period / 2; }
  // The host instant where pts falls on the clock.
  static std::int64_t host_of(const ClockSnapshot& now, std::int64_t host_now, std::int64_t pts_us);
  // From choice to appearance, without the average vsync wait: the vblank where a frame presented now appears
  // is the first after this delay.
  std::int64_t appear_delay_us(std::int64_t period) const;
  std::int64_t source_period() const;            // the source's period, or 24 fps for want of better
  bool media_over(std::int64_t host_now) const;  // the clock has passed the end of the media

  double speed_ = 1.0;
  // Phase alignment of the locked speed: fed by the position of the new frames on the measured vblank grid,
  // only when the speed is locked onto the screen (speed_locked_).
  core::PhaseTrim phase_trim_;
  bool speed_locked_ = false;
  double queue_fill_ = 0.0;  // recent share of presentations that waited for a place in the queue
  // The queue taken as full, with hysteresis (entering above 0.6, leaving under 0.4): without it, a filling
  // around 0.5 would change the visible delay by a period at each presentation.
  bool queue_full_ = false;
  std::int64_t presented_seq_ = 0;  // successful presentations (PresentRecord::seq)
};

}  // namespace kirari::app::play
