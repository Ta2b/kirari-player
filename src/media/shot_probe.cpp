// The shot pre-analysis (shot_probe.h): a background thread decodes the video alone, measures each image and
// writes shots and flashes into the timeline; it follows playback's jumps, and stops without holding up the
// window.
#include "media/shot_probe.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stop_token>
#include <utility>
#include <vector>

extern "C" {
#include <libavutil/mathematics.h>
}

#include "core/clock.h"
#include "core/thread.h"
#include "core/thread_role.h"
#include "kernels/spec/frame_stats.h"
#include "media/demuxer.h"
#include "media/flash_dimmer.h"
#include "media/flash_guard.h"
#include "media/log.h"
#include "media/selection.h"
#include "media/shot_probe_steps.h"
#include "media/shot_rhythm.h"
#include "media/telecine.h"
#include "media/video_decoder.h"

namespace kirari::media {

namespace {

// --- Cutting and flashes of an analysis ---

// The cutting and the flash limiter of an analysis, which write into the timeline. Dangerous flashes seen
// ahead: the dimming takes them from their first transition, and even a little before, instead of waiting for
// playback to have shown a second one.
class Analysis {
 public:
  // cut_slack_us: how far playback can show an image from the instant it has here.
  Analysis(ShotTimeline& timeline, bool starts_at_cut, std::int64_t cut_slack_us)
      : timeline_(timeline),
        cutter_(starts_at_cut),
        dimmer_(kDimDelayUs, cut_slack_us),
        cut_slack_us_(cut_slack_us) {}
  // A stopped analysis returns the gains it holds back, as at a jump: otherwise its last seconds would stay
  // marked as waiting.
  ~Analysis() {
    dimmer_.finish();
    deliver();
  }
  Analysis(const Analysis&) = delete;
  Analysis& operator=(const Analysis&) = delete;
  // The grid luma of the decoded image is kept for its rhythm (push, media/shot_rhythm.h).
  std::expected<ShotFrame, Refusal> measure(const DecodedFrame& frame) {
    return measure_frame(frame, &luma_);
  }
  void push(ShotFrame frame) {
    frame.rhythm = rhythm_.push(std::move(luma_), kernels::frame_stats::kGridW, kernels::frame_stats::kGridH);
    // Without the cells of the analysis grid, the zones (media/shot_cutter.h): coarser, but dimmed too.
    const FlashCells cells = frame.flash.empty() ? zone_cells_of(frame) : frame.flash;
    const bool flashing = flashes_.push(frame.pts_us, cells);
    const std::optional<std::int64_t> from = flashing ? flashes_.danger_from() : std::nullopt;
    if (from) timeline_.add_flash({.from_us = *from, .until_us = flashes_.limited_until()});
    dimmer_.push(frame.pts_us, cells, from, flashes_.limited_until(), flashes_.danger_red());
    deliver();
    if (!first_us_) first_us_ = frame.pts_us;
    if (auto shot = cutter_.push(frame)) {
      add(*shot, true);
      dimmer_.cut(shot->end_us);
    }
  }
  // The end of the video: the current shot is closed at end_us.
  void finish(std::int64_t end_us) {
    for (const Shot& shot : cutter_.finish(end_us)) add(shot, shot.end_us < end_us);
    dimmer_.finish();
    deliver();
  }
  // The analysis goes elsewhere: the current shot is closed at end_us, or at the cut seen just before, which
  // the shot already known after it then opens on.
  void stop(std::int64_t end_us) {
    const ShotCutter::Stopped stopped = cutter_.stop(end_us);
    for (const Shot& shot : stopped.shots) add(shot, stopped.cut_us || shot.end_us < end_us);
    if (stopped.cut_us) timeline_.open_on_cut(*stopped.cut_us - cut_slack_us_, end_us);
    dimmer_.finish();
    deliver();
  }
  // A new cutting: its first shot only has a real cut before it at the start of the video.
  void restart(bool starts_at_cut) {
    cutter_ = ShotCutter(starts_at_cut);
    first_us_.reset();
    flashes_.reset();
    dimmer_.finish();
    deliver();
    dimmer_.reset();
    rhythm_.reset();
  }

 private:
  // A cut goes between its two images, the first of the next shot shown up to cut_slack_us early.
  void add(Shot shot, bool cut_after) {
    if (shot.start_us != first_us_) shot.start_us -= cut_slack_us_;
    if (cut_after) shot.end_us -= cut_slack_us_;
    timeline_.add(shot);
  }
  // The gains returned go to the timeline, with the instant from which the dimmer still holds images back.
  void deliver() {
    timeline_.add_dims(dimmer_.take());
    timeline_.set_dims_pending(dimmer_.pending_from());
  }

  ShotTimeline& timeline_;
  ShotCutter cutter_;
  FlashGuard flashes_;
  FlashDimmer dimmer_;
  RhythmProbe rhythm_;
  std::vector<float> luma_;  // the grid of the last measured image
  std::int64_t cut_slack_us_ = 0;
  std::optional<std::int64_t> first_us_;  // the first image since the start or the last jump
};

}  // namespace

// --- Opening the file ---

namespace {

// The file opened for the analysis: its video track alone, and its software decoder.
struct Opened {
  Demuxer demuxer;
  int track = 0;
  VideoDecoder decoder;
  std::int64_t cut_slack_us = 0;  // see cut_slack_of
};

// The film taken out of a telecine, hard or soft, is spaced evenly from the first image read
// (Deinterlacer::place): playback, which starts at each seek, gives the same image another instant than the
// analysis. Half an image, the most a cut can leave on each side.
std::int64_t cut_slack_of(const TrackInfo& track) {
  if (!track.telecined() || track.frame_rate.num <= 0) return 0;
  return av_rescale(500'000, track.frame_rate.den, track.frame_rate.num);
}

std::expected<Opened, Refusal> open_video(const std::filesystem::path& file, const std::stop_token& stop,
                                          const ShotProbeOptions& options) {
  // The stop also reaches the opening of the file, on a slow share.
  auto demuxer = Demuxer::open(file, {.attachments = false}, stop);
  if (!demuxer) return std::unexpected(std::move(demuxer.error()));
  const std::optional<int> played = played_video(demuxer->tracks());
  if (!played) return std::unexpected(Refusal{RefusalCode::TrackUnavailable, "no video track"});
  const int track = *played;
  settle_fields(*demuxer, track);  // as playback: the same images come out of the fields
  const TrackInfo* video = demuxer->track(track);
  const std::array<int, 1> keep{track};
  if (auto ok = demuxer->keep_only(keep); !ok) return std::unexpected(std::move(ok.error()));
  const int threads = options.threads > 0 ? options.threads : background_decoder_threads();
  auto decoder = VideoDecoder::open(*video, DecoderOptions{.attempts = {HwApi::Software},
                                                           .threads = threads,
                                                           .cuvid_resize = options.cuvid_resize,
                                                           .centred_telecine = true});
  if (!decoder) return std::unexpected(std::move(decoder.error()));
  const std::int64_t slack = cut_slack_of(*video);
  return Opened{
      .demuxer = std::move(*demuxer), .track = track, .decoder = std::move(*decoder), .cut_slack_us = slack};
}

}  // namespace

// --- State shared with the thread ---

// The state the analysis shares with its thread: it outlives the ShotProbe when the thread is abandoned.
struct ShotProbe::State {
  State(std::filesystem::path f, std::shared_ptr<ShotTimeline> t, ShotProbeOptions o)
      : file(std::move(f)), timeline(std::move(t)), options(std::move(o)) {}

  std::filesystem::path file;
  std::shared_ptr<ShotTimeline> timeline;
  ShotProbeOptions options;
  std::atomic<std::int64_t> playhead{0};
  std::atomic<std::int64_t> seek_to{-1};
  std::atomic<bool> hurried{false};
  std::atomic<std::int64_t> frontier{0};
  // The end of the file: the container's duration, then the end reached; 0 until it is open.
  std::atomic<std::int64_t> file_end{0};
  std::atomic<bool> finished{false};
  // The pre-analysis's wait (end reached, enough lead) wakes up on a jump or when playback advances, instead
  // of sleeping in fixed rounds.
  std::mutex wake_mutex;
  std::condition_variable_any wake;
  mutable std::mutex failure_mutex;
  std::optional<Refusal> failure;
  // Under stop_mutex: the analysis is finished (on_stop can still write the cache), then the thread has
  // handed back control. Destruction waits for the first one at most stop_limit.
  std::mutex stop_mutex;
  std::condition_variable stop_cv;
  bool analysis_done = false;
  bool stopped = false;

  std::int64_t frontier_us() const { return frontier.load(std::memory_order_relaxed); }
  bool failure_any() const {
    const std::scoped_lock lock(failure_mutex);
    return failure.has_value();
  }
  void fail(Refusal refusal);
  bool preloaded();
  void run(const std::stop_token& stop, std::int64_t start_us);
  bool wait_turn(const std::stop_token& stop, bool ended, ProbePace& pace);
  void mark_analysis_done();
  void mark_stopped();
  bool wait_analysis_done(std::chrono::milliseconds limit);
  bool is_stopped();
};

void ShotProbe::State::fail(Refusal refusal) {
  make_logger()->warn("shot pre-analysis stopped: {}", refusal.detail);
  {
    const std::scoped_lock lock(failure_mutex);
    failure = std::move(refusal);
  }
  finished.store(true, std::memory_order_release);
}

// The part of the video already known (the cache), read here rather than on the window thread. True: known
// whole, nothing to analyze.
bool ShotProbe::State::preloaded() {
  if (!options.preload || !options.preload(*timeline)) return false;
  finished.store(true, std::memory_order_release);
  return true;
}

void ShotProbe::State::mark_analysis_done() {
  {
    const std::scoped_lock lock(stop_mutex);
    analysis_done = true;
  }
  stop_cv.notify_all();
}

void ShotProbe::State::mark_stopped() {
  {
    const std::scoped_lock lock(stop_mutex);
    analysis_done = true;
    stopped = true;
  }
  stop_cv.notify_all();
}

bool ShotProbe::State::wait_analysis_done(std::chrono::milliseconds limit) {
  std::unique_lock lock(stop_mutex);
  return stop_cv.wait_for(lock, limit, [this] { return analysis_done; });
}

bool ShotProbe::State::is_stopped() {
  const std::scoped_lock lock(stop_mutex);
  return stopped;
}

// --- Start, stop and commands ---

ShotProbe::ShotProbe(std::shared_ptr<State> state) : state_(std::move(state)) {}

std::unique_ptr<ShotProbe> ShotProbe::start(std::filesystem::path file,
                                            std::shared_ptr<ShotTimeline> timeline, std::int64_t start_us,
                                            ShotProbeOptions options) {
  auto state = std::make_shared<State>(std::move(file), std::move(timeline), std::move(options));
  state->playhead = start_us;
  state->frontier = start_us;
  std::unique_ptr<ShotProbe> probe(new ShotProbe(state));
  // A refusal (an exception from the body included) stops the analysis, never the player: playback then keeps
  // the live measurement. The thread only holds the shared state: abandoned, it no longer touches the
  // ShotProbe.
  auto thread = start_thread("shots", ThreadReport([state](const Refusal& refusal) { state->fail(refusal); }),
                             [state, start_us](const std::stop_token& stop, const ThreadReport& /*report*/) {
                               // Control handed back, even on an exception: destruction no longer waits for
                               // it.
                               struct Stopped {
                                 explicit Stopped(State& s) : state(s) {}
                                 State& state;
                                 Stopped(const Stopped&) = delete;
                                 Stopped& operator=(const Stopped&) = delete;
                                 Stopped(Stopped&&) = delete;
                                 Stopped& operator=(Stopped&&) = delete;
                                 ~Stopped() { state.mark_stopped(); }
                               } const stopped(*state);
                               // Background work: it must never delay rendering, compute or audio. Under
                               // Linux, FFmpeg's threads created afterwards inherit this priority.
                               set_thread_role(ThreadRole::Background);
                               if (state->preloaded()) return;
                               state->run(stop, start_us);
                               // The part done, to the cache: here rather than on the window thread, which
                               // only waits for the end of the analysis.
                               state->mark_analysis_done();
                               if (state->options.on_stop) {
                                 const ShotTimeline& done = *state->timeline;
                                 const bool whole = state->finished.load(std::memory_order_acquire) &&
                                                    !state->failure_any() && done.size() > 0 &&
                                                    done.first_gap_us() >= done.end_us();
                                 state->options.on_stop(done, whole);
                               }
                             });
  if (thread) {
    probe->thread_ = std::move(*thread);
  } else {
    state->fail(std::move(thread.error()));
    state->mark_stopped();
  }
  return probe;
}

ShotProbe::~ShotProbe() {
  if (!thread_.joinable()) return;
  thread_.request_stop();
  state_->wake.notify_all();
  // A read stuck in the kernel (silent network share) does not hand control back to the interrupt flag; past
  // stop_limit, the thread is handed to abandon instead of freezing the window.
  if (!state_->options.abandon) return;  // join
  const bool done = state_->wait_analysis_done(state_->options.stop_limit);
  if (state_->is_stopped()) return;  // join: finished
  // The analysis is finished, its thread writes the cache (on_stop); the window does not wait for it.
  if (!done)
    make_logger()->warn("shot pre-analysis: no stop within {} ms, left to itself",
                        state_->options.stop_limit.count());
  state_->options.abandon(std::move(thread_), [state = state_] { return state->is_stopped(); });
}

void ShotProbe::set_playhead(std::int64_t us) {
  state_->playhead.store(us, std::memory_order_relaxed);
  state_->wake.notify_one();  // without a lock: a missed wakeup waits at most the wait's delay
}

void ShotProbe::hurry(bool on) {
  {
    const std::scoped_lock lock(state_->wake_mutex);
    state_->hurried.store(on, std::memory_order_relaxed);
  }
  state_->wake.notify_one();
}

void ShotProbe::seek(std::int64_t at_us) {
  {
    const std::scoped_lock lock(state_->wake_mutex);
    state_->playhead.store(at_us, std::memory_order_relaxed);
    state_->seek_to.store(at_us, std::memory_order_relaxed);
  }
  state_->wake.notify_one();
}

bool ShotProbe::finished() const {
  return state_->finished.load(std::memory_order_acquire);
}

std::optional<Refusal> ShotProbe::failure() const {
  const std::scoped_lock lock(state_->failure_mutex);
  return state_->failure;
}

std::int64_t ShotProbe::frontier_us() const {
  return state_->frontier_us();
}

std::int64_t ShotProbe::duration_us() const {
  return state_->file_end.load(std::memory_order_relaxed);
}

// --- Analysis loop ---

namespace {

// The file opened for the analysis, and the interruption of its reads at stop (a blocked demuxer read, on a
// slow share). Destroyed before it, the interruption never targets a closed demuxer.
struct OpenedFile {
  explicit OpenedFile(Opened o) : opened(std::move(o)) {}
  Opened opened;
  std::optional<std::stop_callback<std::function<void()>>> interrupt;
};

std::expected<std::unique_ptr<OpenedFile>, Refusal> open_file(const std::filesystem::path& file,
                                                              const std::stop_token& stop,
                                                              const ShotProbeOptions& options) {
  auto opened = open_video(file, stop, options);
  if (!opened) return std::unexpected(std::move(opened.error()));
  auto out = std::make_unique<OpenedFile>(std::move(*opened));
  Demuxer* demuxer = &out->opened.demuxer;
  out->interrupt.emplace(stop, std::function<void()>([demuxer] { demuxer->interrupt(); }));
  return out;
}

}  // namespace

// One round's wait. True: the round waited, the loop starts over (a jump may have arrived).
bool ShotProbe::State::wait_turn(const std::stop_token& stop, bool ended, ProbePace& pace) {
  const auto seek_asked = [this] { return seek_to.load(std::memory_order_relaxed) >= 0; };
  // Hurried, the analysis is never ahead: neither the lead nor the pace holds it back.
  const auto hurry = [this] { return hurried.load(std::memory_order_relaxed); };
  const auto lead = [this, hurry] {
    return hurry() ? 0 : frontier_us() - playhead.load(std::memory_order_relaxed);
  };
  // End reached: wait for a jump, without a guard round (seek sets seek_to under wake_mutex).
  if (ended) {
    std::unique_lock lock(wake_mutex);
    wake.wait(lock, stop, seek_asked);
    return true;
  }
  // Enough lead: wait for a jump, or for playback to get closer.
  if (lead() > options.lead_us) {
    std::unique_lock lock(wake_mutex);
    wake.wait_for(lock, stop, std::chrono::milliseconds(500),
                  [&] { return seek_asked() || lead() <= options.lead_us; });
    return true;
  }
  // The lead taken: at the pace of options.pace.
  const std::int64_t delay = pace.delay_us(frontier_us(), lead(), host_now_us());
  if (delay <= 0) return false;
  std::unique_lock lock(wake_mutex);
  wake.wait_for(lock, stop, std::chrono::microseconds(std::min<std::int64_t>(delay, 500'000)),
                [&] { return seek_asked() || hurry(); });
  return true;
}

// The log gives the threads of the opened decoder, not those requested: only one under reduced NVDEC.
// NOLINTNEXTLINE(readability-function-cognitive-complexity,readability-function-size)
void ShotProbe::State::run(const std::stop_token& stop, std::int64_t start_us) {
  auto log = make_logger();
  auto first = open_file(file, stop, options);
  if (!first) return fail(std::move(first.error()));
  // Closed at the end of the analysis, reopened at the next jump that asks for one.
  std::unique_ptr<OpenedFile> open = std::move(*first);
  const int track = open->opened.track;

  // Starts again from at_us: the current shot is closed there, a new cutting starts (its first shot has no
  // real cut before it).
  Analysis analysis(*timeline, start_us <= 0, open->opened.cut_slack_us);
  std::int64_t last_pts = start_us;
  std::int64_t last_duration = 0;
  // The instant of the first image of a cutting started from the beginning goes to the timeline.
  bool from_origin = start_us <= 0;
  file_end = open->opened.demuxer.duration_us();
  // The end of a skipped known zone (the jump falls back on the previous keyframe: this guard keeps it from
  // repeating); reset to zero at any other start, otherwise a second pass would decode it whole.
  std::int64_t skipped_to = -1;
  std::int64_t pass_start = start_us;  // where the running pass started: measured from there to the frontier
  const auto restart = [&](std::int64_t at_us) -> bool {
    analysis.stop(last_pts + last_duration);
    Demuxer& demuxer = open->opened.demuxer;
    // The end of a shot can exceed the container's duration by one image, which the demuxer refuses.
    const std::int64_t duration = demuxer.duration_us();
    const std::int64_t target = duration > 0 ? std::min(at_us, duration) : at_us;
    if (!demuxer.seek(std::max<std::int64_t>(target, 0), track, SeekTarget::PreviousKeyframe)) return false;
    open->opened.decoder.flush();
    analysis.restart(at_us <= 0);
    from_origin = at_us <= 0;
    skipped_to = -1;
    finished.store(false, std::memory_order_release);
    frontier.store(at_us, std::memory_order_relaxed);
    pass_start = at_us;
    last_pts = at_us;
    return true;
  };
  if (start_us > 0 && !restart(start_us)) return fail(Refusal{RefusalCode::SeekFailed, "pre-analysis skip"});
  log->info("shot pre-analysis: {} decoding thread(s), since {:.1f} s", open->opened.decoder.threads(),
            static_cast<double>(start_us) / 1e6);

  const auto started = std::chrono::steady_clock::now();
  std::int64_t frames = 0;
  ProbePace pace(options.pace, options.pace_after_us);
  std::int64_t filled_from = -1;
  bool ended = false;
  while (!stop.stop_requested()) {
    if (const std::int64_t to = seek_to.exchange(-1, std::memory_order_relaxed); to >= 0) {
      if (const auto from =
              restart_for_seek(*timeline, to, pass_start, frontier_us(), file_end, options.skip_known_us)) {
        if (!open) {
          auto reopened = open_file(file, stop, options);
          if (!reopened) return fail(std::move(reopened.error()));
          open = std::move(*reopened);
        }
        if (!restart(*from)) return fail(Refusal{RefusalCode::SeekFailed, "pre-analysis skip"});
        ended = false;
      }
    }
    if (wait_turn(stop, ended, pace)) continue;
    // A zone already analyzed ahead (after going back): skipped.
    if (const std::int64_t known = timeline->analyzed_until(last_pts + 1);
        frames > 0 && known - last_pts > options.skip_known_us && known > skipped_to) {
      if (!restart(known)) return fail(Refusal{RefusalCode::SeekFailed, "pre-analysis skip"});
      skipped_to = known;
      continue;
    }
    Demuxer& demuxer = open->opened.demuxer;
    VideoDecoder& decoder = open->opened.decoder;
    auto received = decoder.receive();
    if (!received) return fail(std::move(received.error()));
    if (*received) {
      const DecodedFrame& frame = **received;
      if (frame.pts_us == kNoPts) continue;
      auto measured = analysis.measure(frame);
      if (!measured) return fail(std::move(measured.error()));
      if (from_origin) {
        timeline->set_origin_us(frame.pts_us);
        from_origin = false;
      }
      last_pts = frame.pts_us;
      last_duration = frame.duration_us;
      frontier.store(frame.pts_us, std::memory_order_relaxed);
      ++frames;
      analysis.push(std::move(*measured));
      continue;
    }
    if (decoder.drained()) {
      analysis.finish(last_pts + last_duration);
      file_end = std::max(file_end.load(), last_pts + last_duration);
      // A start mid-video (a resume, a jump): the beginning remains to be analyzed, so that the video is
      // known whole (the cache, media/shot_cache.h). Each gap is only taken up once.
      if (const std::int64_t gap = timeline->first_gap_us(); gap < timeline->end_us() && gap > filled_from) {
        filled_from = gap;
        if (!restart(gap)) return fail(Refusal{RefusalCode::SeekFailed, "pre-analysis skip"});
        continue;
      }
      const double seconds =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
      log->info("shot pre-analysis done: {} frames in {:.1f} s, {} shots", frames, seconds, timeline->size());
      finished.store(true, std::memory_order_release);
      ended = true;
      open.reset();
      continue;
    }
    auto packet = demuxer.read();
    if (!packet) return fail(std::move(packet.error()));
    if (!*packet) {
      if (auto ok = decoder.send_end(); !ok) return fail(std::move(ok.error()));
    } else if ((*packet)->track == track) {
      if (auto ok = decoder.send(**packet); !ok) return fail(std::move(ok.error()));
    }
  }
}

}  // namespace kirari::media
