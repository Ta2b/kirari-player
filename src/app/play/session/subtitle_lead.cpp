// Reading the subtitle track ahead; the contract is in subtitle_lead.h.
#include "app/play/session/subtitle_lead.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <limits>
#include <mutex>
#include <stop_token>
#include <utility>

#include "app/play/player/bridges.h"
#include "app/play/player/pumped_task.h"
#include "app/play/session/audio_read.h"
#include "core/log.h"
#include "core/thread.h"
#include "core/utf8_path.h"
#include "media/demuxer.h"

namespace kirari::app::play {

namespace {

// subs's box full: retry after this time, as long as no seek makes the packet useless.
constexpr auto kRetry = std::chrono::milliseconds(5);
// A container's lines follow their cluster by a few seconds at most: reading in the video only stops at this
// margin beyond what is wanted.
constexpr std::int64_t kGuardSlackUs = 2'000'000;
// The older range goes at the restrained pace of the other background reads (audio_read.h): its 110 s are
// about 110 MB of an 8 Mb/s episode and 480 MB of a Blu-ray remux, read while playback has just restarted.
constexpr std::int64_t kBackfillBytesPerSecond = kReadBytesPerSecond;

}  // namespace

// --- State shared with the thread ---

struct SubtitleLead::Core {
  static constexpr std::int64_t kNothingRead = std::numeric_limits<std::int64_t>::min();
  struct Job {
    int track = 0;
    std::optional<std::int64_t> place;  // where to place the file before reading
    std::uint64_t generation = 0;
    bool paced = false;  // the older range: read at kBackfillBytesPerSecond
  };

  struct Range {
    std::int64_t from = 0;
    std::int64_t to = 0;
  };

  explicit Core(SubtitleLeadConfig c) : config(std::move(c)) {}

  void run(const std::stop_token& stop);
  bool wanted() const;                                        // under mutex
  bool is_covered(std::int64_t from, std::int64_t to) const;  // under mutex
  void note_covered(std::int64_t to);                         // under mutex
  void place_at(std::int64_t at);                             // under mutex
  void read_on(std::int64_t from, std::int64_t want);         // under mutex
  bool prepare(const Job& job, const std::stop_token& stop);
  void read_one(const Job& job, const std::stop_token& stop);
  void note_video(std::int64_t pts_us, std::uint64_t at_generation);
  bool push(subs::TrackPacket packet, std::uint64_t generation, const std::stop_token& stop);
  void mark_stopped();

  SubtitleLeadConfig config;
  std::unique_ptr<media::Demuxer> demuxer;  // written by the thread under the mutex, interrupted by the
                                            // destructor
  std::optional<int> kept;                  // thread: the track the demuxer keeps
  bool unusable = false;                    // thread: the file did not open a second time
  std::optional<ReadPace> pace;             // thread: the older range's, for pace_generation
  std::uint64_t pace_generation = 0;

  mutable std::mutex mutex;
  std::condition_variable_any wake;
  std::optional<int> track;
  std::optional<std::int64_t> place;  // seek received, not done yet
  std::int64_t want_us = kNothingRead;
  std::optional<std::int64_t> line_after_us;  // find_next_line: reading stops at the first line after it
  std::int64_t read_us = kNothingRead;        // pts of the last packet read since the last placement
  std::int64_t at_us = kNothingRead;  // where reading is in the file: the placement, then any packet read
  bool backfilling = false;           // the range being read is the older one
  std::int64_t forward_us = kNothingRead;  // how far the forward range was wanted when the older one started
  std::int64_t delay_us = 0;
  std::optional<Range> backfill;  // the older range, read when the first one is done
  std::optional<Range> covered;   // the range already read for the chosen track
  std::int64_t segment_from = 0;  // where the current range was placed from
  std::uint64_t generation = 0;   // changes at each seek or track: a packet from before is thrown away
  std::uint64_t sent = 0;
  bool ended = false;  // end of the file or read refused: nothing until the next seek
  bool busy = false;
  bool stopped = false;  // the thread has handed back control (under the mutex)
  std::condition_variable stopped_cv;
};

// --- Start and stop ---

SubtitleLead::SubtitleLead(SubtitleLeadConfig config) : core_(std::make_shared<Core>(std::move(config))) {
  // A thread refused by the system, or an exception from the body (memory exhausted), must neither stop the
  // player nor make the opening fail: playback continues without reading ahead (the source still delivers the
  // subtitles, from the keyframe of a seek).
  auto started =
      start_thread("subtitles ahead", ThreadReport([](const Refusal& refusal) {
                     log_channel("app")->warn("subtitles ahead: {} ({})", name(refusal.code), refusal.detail);
                   }),
                   [core = core_](const std::stop_token& stop, const ThreadReport&) {
                     // Hands back control to the destructor even if the body throws.
                     struct Stopped {
                       Core& core;
                       ~Stopped() { core.mark_stopped(); }
                     } stopped{*core};
                     core->run(stop);
                   });
  if (started) {
    thread_ = std::move(*started);
  } else {
    log_channel("app")->warn("subtitles ahead: no thread, playing without ({})", started.error().detail);
    core_->mark_stopped();
  }
}

SubtitleLead::~SubtitleLead() {
  thread_.request_stop();
  {
    const std::scoped_lock lock(core_->mutex);
    if (core_->demuxer) core_->demuxer->interrupt();  // a read stuck on a network share hands back control
  }
  core_->wake.notify_all();
  // A read() blocked in the kernel (silent network share) does not see the interrupt flag. Past
  // kSubtitleStopLimit, the thread is left to its fate instead of freezing the window.
  {
    std::unique_lock lock(core_->mutex);
    if (core_->stopped_cv.wait_for(lock, kSubtitleStopLimit, [this] { return core_->stopped; })) return;
  }
  const auto log = log_channel("app");
  log->warn("subtitles ahead: no stop within {} ms, left to themselves", kSubtitleStopLimit.count());
  abandon_thread(std::move(thread_), [core = core_] {
    const std::scoped_lock lock(core->mutex);
    return core->stopped;
  });
}

void SubtitleLead::Core::mark_stopped() {
  {
    const std::scoped_lock lock(mutex);
    stopped = true;
  }
  stopped_cv.notify_all();
}

// --- Requests from main ---

void SubtitleLead::select(std::optional<int> track) {
  Core& c = *core_;
  {
    const std::scoped_lock lock(c.mutex);
    if (c.track == track) return;
    c.track = track;
    ++c.generation;
    c.line_after_us.reset();
    // The new track is read at the seek that follows the choice (Pipeline::select_subtitles).
    c.place.reset();
    c.backfill.reset();
    c.covered.reset();  // another track: nothing has been read from it
    c.ended = true;
    c.backfilling = false;
  }
  c.wake.notify_all();
}

void SubtitleLead::seek(std::int64_t target_us) {
  Core& c = *core_;
  {
    const std::scoped_lock lock(c.mutex);
    ++c.generation;
    // A positive delay shows lines read that much earlier in the file.
    const std::int64_t later = std::max<std::int64_t>(c.delay_us, 0);
    c.place = std::max<std::int64_t>(target_us - later - kSubtitlePrerollUs, 0);
    c.want_us = target_us + std::max<std::int64_t>(-c.delay_us, 0) + kSubtitleLeadUs;
    c.line_after_us.reset();
    c.read_us = Core::kNothingRead;
    c.at_us = *c.place;
    c.backfilling = false;
    c.forward_us = Core::kNothingRead;
    c.ended = false;
    c.backfill.reset();
    const std::int64_t from = std::max<std::int64_t>(target_us - later - kSubtitleBackfillUs, 0);
    if (*c.place > from && !c.is_covered(from, *c.place))
      c.backfill = Core::Range{.from = from, .to = *c.place};
  }
  c.wake.notify_all();
}

void SubtitleLead::follow(std::int64_t pts_us, std::int64_t delay_us) {
  Core& c = *core_;
  {
    const std::scoped_lock lock(c.mutex);
    c.delay_us = delay_us;
    if (delay_us >= 0) return;  // the source delivers in time: nothing to read ahead
    std::int64_t want = pts_us - delay_us + kSubtitleLeadUs;
    if (c.backfilling) {
      // The older range gives way once the instant shown goes past the forward one; not before, or the file
      // would be placed back and forth at each frame.
      if (c.forward_us != Core::kNothingRead && pts_us - delay_us <= c.forward_us) return;
      want += kSubtitlePrerollUs;  // a margin, so that the older range resumes for a while
    }
    c.read_on(pts_us, want);
  }
  c.wake.notify_all();
}

void SubtitleLead::find_next_line(std::int64_t pts_us, std::int64_t delay_us) {
  Core& c = *core_;
  {
    const std::scoped_lock lock(c.mutex);
    if (!c.track) return;  // an external file, read whole
    const std::int64_t shown = pts_us - delay_us;
    c.line_after_us = shown;
    c.read_on(shown, shown + kNextLineSearchUs);
  }
  c.wake.notify_all();
}

void SubtitleLead::Core::place_at(std::int64_t at) {
  ++generation;
  place = at;
  at_us = at;
  read_us = kNothingRead;
  ended = false;
}

// Reads forward up to want, from where reading is or from `from` if it is far from there. An older range
// being read gives way; what remains of it is read afterwards.
void SubtitleLead::Core::read_on(std::int64_t from, std::int64_t want) {
  if (backfilling) {
    if (at_us < want_us) backfill = Range{.from = at_us, .to = want_us};
    backfilling = false;
    place_at(forward_us >= from - kSubtitlePrerollUs ? forward_us : from);
    want_us = want;
    return;
  }
  if (want <= want_us) return;
  want_us = want;
  // Reading resumes at the requested instant only far behind it (a delay that became negative in the middle
  // of playback, or nothing read yet), not where it stopped: the whole file in between. Never during a seek's
  // preroll, which would lose the lines started before the keyframe and place the file again at each frame on
  // a slow source.
  if (!place && at_us < from - kSubtitlePrerollUs - kSubtitleLeadUs) place_at(from);
}

std::uint64_t SubtitleLead::sent() const {
  const std::scoped_lock lock(core_->mutex);
  return core_->sent;
}

bool SubtitleLead::idle() const {
  const std::scoped_lock lock(core_->mutex);
  return !core_->busy && !core_->wanted();
}

// --- Reading thread ---

bool SubtitleLead::Core::wanted() const {
  return track.has_value() && (place.has_value() || (!ended && read_us < want_us) || backfill.has_value());
}

bool SubtitleLead::Core::is_covered(std::int64_t from, std::int64_t to) const {
  return covered && covered->from <= from && covered->to >= to;
}

// The range read from segment_from up to `to` is added to the one already read if they touch, replaces it
// otherwise (only one range is kept: two distant ranges are read again).
void SubtitleLead::Core::note_covered(std::int64_t to) {
  if (to < segment_from) return;
  if (covered && segment_from <= covered->to && to >= covered->from) {
    covered = Range{.from = std::min(covered->from, segment_from), .to = std::max(covered->to, to)};
  } else {
    covered = Range{.from = segment_from, .to = to};
  }
}

void SubtitleLead::Core::run(const std::stop_token& stop) {
  while (!stop.stop_requested()) {
    Job job;
    {
      std::unique_lock lock(mutex);
      busy = false;
      if (!wake.wait(lock, stop, [this] { return wanted(); }) || !track) return;
      busy = true;
      // The first range read, the older one comes next (seek), without a new seek from the session.
      if (!place && (ended || read_us >= want_us) && backfill) {
        forward_us = std::max(forward_us, want_us);
        backfilling = true;
        at_us = backfill->from;
        place = backfill->from;
        want_us = backfill->to;
        read_us = kNothingRead;
        ended = false;
        backfill.reset();
      }
      if (place) segment_from = *place;
      job = Job{.track = *track,
                .place = std::exchange(place, std::nullopt),
                .generation = generation,
                .paced = backfilling};
    }
    if (!prepare(job, stop)) continue;
    read_one(job, stop);
  }
}

// Opens the file at the first need, keeps the chosen track and places the file. false: nothing to read until
// the next seek.
bool SubtitleLead::Core::prepare(const Job& job, const std::stop_token& stop) {
  const auto log = log_channel("app");
  const auto stop_reading = [this, &job] {
    const std::scoped_lock lock(mutex);
    if (generation == job.generation) ended = true;
    return false;
  };
  if (unusable) return stop_reading();
  if (!demuxer) {
    // The stop also reaches the opening, which happens before the destructor can interrupt the demuxer.
    auto opened = media::Demuxer::open(config.file, {.attachments = false}, stop);
    if (!opened) {
      if (stop.stop_requested()) return false;
      log->warn("subtitles ahead: {} does not open a second time ({})", core::to_utf8(config.file.filename()),
                opened.error().detail);
      unusable = true;
      return stop_reading();
    }
    const std::scoped_lock lock(mutex);
    demuxer = std::make_unique<media::Demuxer>(std::move(*opened));
    if (stop.stop_requested()) demuxer->interrupt();  // stopped between the opening and this lock
  }
  if (kept != job.track) {
    // The reference video track stays read (its packets are thrown away here): its timestamps tell where the
    // file is, and reading stops as soon as it has gone past what is wanted, instead of silently crossing a
    // whole range without a line until the next subtitle packet.
    const std::array<int, 2> keep{job.track, config.reference};
    if (auto done = demuxer->keep_only(keep); !done) {
      log->debug("subtitles ahead: track {}: {}", job.track, done.error().detail);
      kept.reset();
      return stop_reading();
    }
    kept = job.track;
  }
  if (job.place) {
    if (auto placed = demuxer->seek_file(*job.place, config.reference); !placed) {
      log->debug("subtitles ahead: {}", placed.error().detail);
      return stop_reading();
    }
  }
  return true;
}

void SubtitleLead::Core::read_one(const Job& job, const std::stop_token& stop) {
  if (job.paced) {
    if (!pace || pace_generation != job.generation) {
      pace.emplace(*demuxer, nullptr, kBackfillBytesPerSecond);
      pace_generation = job.generation;
    }
    if (!pace->wait(stop)) return;
  }
  auto packet = demuxer->read();
  if (!packet || !*packet) {
    if (!packet) log_channel("app")->debug("subtitles ahead: {}", packet.error().detail);
    const std::scoped_lock lock(mutex);
    if (generation == job.generation) {
      ended = true;
      // Up to the end of the file only at its real end: after a read error (a share cut for a moment), the
      // rest is not read, and a later jump must still read back what it needs.
      if (packet) note_covered(std::numeric_limits<std::int64_t>::max() / 2);
    }
    return;
  }
  const media::Packet& read = **packet;
  if (read.track == config.reference && read.track != job.track) {
    note_video(read.pts_us, job.generation);
    return;
  }
  if (read.track != job.track || read.pts_us == kNoPts) return;
  {
    const std::scoped_lock lock(mutex);
    if (generation == job.generation) at_us = std::max(at_us, read.pts_us);
  }
  const bool pushed =
      push(subs_packet(read, std::ranges::contains(config.mov_text, read.track)), job.generation, stop);
  const std::scoped_lock lock(mutex);
  if (generation != job.generation) return;
  read_us = std::max(read_us, read.pts_us);
  if (line_after_us && read.pts_us > *line_after_us) {  // the next line is found
    line_after_us.reset();
    want_us = std::min(want_us, read.pts_us);
  }
  if (read_us >= want_us) note_covered(read_us);  // the range is only kept once read in full
  if (pushed) ++sent;
}

// A video packet beyond what is wanted (margin kGuardSlackUs): no earlier line remains to be read. A negative
// delay that gets worse will resume from there (follow).
void SubtitleLead::Core::note_video(std::int64_t pts_us, std::uint64_t at_generation) {
  const std::scoped_lock lock(mutex);
  if (generation != at_generation || pts_us == kNoPts) return;
  at_us = std::max(at_us, pts_us);
  if (pts_us < want_us + kGuardSlackUs) return;
  line_after_us.reset();
  read_us = std::max(read_us, want_us);
  note_covered(read_us);
}

// Retries as long as subs's box is full; false if a seek, a track change or the stop makes the packet
// useless.
bool SubtitleLead::Core::push(subs::TrackPacket packet, std::uint64_t at_generation,
                              const std::stop_token& stop) {
  while (!config.inbox->try_push(std::move(packet))) {  // NOLINT(bugprone-use-after-move) : given back intact
    std::unique_lock lock(mutex);
    wake.wait_for(lock, stop, kRetry, [this, at_generation] { return generation != at_generation; });
    if (stop.stop_requested() || generation != at_generation) return false;
  }
  return true;
}

}  // namespace kirari::app::play
