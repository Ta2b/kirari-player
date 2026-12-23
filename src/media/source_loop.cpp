// Source thread loop (source_loop.h): the mail (Flush, Seek, Credit), decoding up to an exact seek's target,
// delivery of images and side packets.
#include "media/source_loop.h"

#include <algorithm>
#include <format>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "core/overloaded.h"
#include "media/av_util.h"
#include "media/log.h"
#include "media/pulldown.h"

namespace kirari::media {
namespace {

using core::Overloaded;

// The image visible at the target is the last one with pts ≤ target: those that end before are dropped.
// Without a known duration, those that start before are dropped. An image without a timestamp cannot be
// visible at the target: dropped too. If the end of stream arrives before the target, the last dropped image
// is delivered. At most this many untimed images dropped in a row (about 5 s at 24 fps).
constexpr int kMaxUntimedDrops = 120;
// Keyframes waiting for their image at most: those of the frame threads, even when every frame is one.
constexpr std::size_t kMaxKeysHeld = 64;
// What a source stopped on an image reads ahead at most to find the sound: a few seconds, the interleaving of
// a broadcast or a Blu-ray and the usual holes. Beyond, the picture goes on without it.
constexpr std::size_t kMaxAheadPackets = 128;
constexpr std::size_t kMaxAheadBytes = std::size_t{64} << 20U;
// What it reads at most to know whether the file starts over: SpliceFinder asks for two seconds, which a
// TrueHD track fills with 2,400 packets.
constexpr std::size_t kMaxSeenPackets = 8192;
constexpr std::size_t kMaxSeenBytes = std::size_t{64} << 20U;

bool ends_before(const DecodedFrame& frame, std::int64_t target_us) {
  if (frame.pts_us == kNoPts) return true;
  const auto duration = static_cast<std::uint64_t>(std::max<std::int64_t>(frame.duration_us, 1));
  return frame.pts_us < target_us && duration <= time_distance(frame.pts_us, target_us);
}

std::vector<PacketSink*> sinks_of(const SourceLinks& links) {
  std::vector<PacketSink*> sinks;
  sinks.reserve(links.packets.size());
  for (const PacketRoute& route : links.packets) sinks.push_back(route.sink);
  return sinks;
}

}  // namespace

// --- Loop and mail ---

SourceLoop::SourceLoop(SourceMedia media, SourceLinks links, SourceInbox& inbox)
    : media_(std::move(media)),
      links_(std::move(links)),
      inbox_(inbox),
      reserve_(sinks_of(links_), links_.reserve_bytes),
      awaiting_seek_(links_.from_seek) {
  if (!awaiting_seek_ && !links_.mid_file) trim_before_ = 0;
  keys_.reserve(kMaxKeysHeld);
}

void SourceLoop::run(const std::stop_token& stop) {
  // Stopping the thread also cuts a read waiting on the file between two attempts (silent network share); a
  // read() blocked in the kernel only returns when the system gives up, the closing guard bounds that wait.
  const std::stop_callback interrupt(stop, [this] { media_.demuxer.interrupt(); });
  while (!stop.stop_requested() && !quit_) {
    // Mail first, without blocking: this thread is the only one that empties the mailbox. One lock per
    // message (try_pop), and not three per packet to count.
    while (!quit_) {
      auto message = inbox_.try_pop();
      if (!message) break;
      handle(*message);
    }
    if (quit_ || advance() == Progress::Moved) continue;
    auto message = inbox_.wait(stop);  // blocked or idle: the only waiting point
    if (!message) return;
    handle(*message);
  }
}

void SourceLoop::handle(SourceInbox::Message message) {
  std::visit(Overloaded{
                 [](const Credit&) {},  // wakeup: advance() retries the delivery
                 [this](const Flush& flush) { on_flush(flush); },
                 [this](const Command& command) {
                   std::visit(Overloaded{
                                  [this](const cmd::Seek& seek) { on_seek(seek); },
                                  [this](const cmd::Quit&) { quit_ = true; },
                                  [](const auto&) {},  // not the source's business
                              },
                              command);
                 },
                 [this](const ReadOn&) { on_read_on(); },
             },
             message);
}

// --- Flush and Seek ---

void SourceLoop::on_flush(const Flush& flush) {
  if (flush.epoch <= epoch_) {  // refused and ignored: playback continues
    links_.listener->failed(
        Refusal{.code = RefusalCode::FieldOutOfRange,
                .detail = std::format("Flush: epoch {} after {}, it must increase", flush.epoch, epoch_),
                .recoverable = true});
    return;
  }
  // What is held belongs to the past epoch: nothing old leaves afterwards.
  epoch_ = flush.epoch;
  forget_position();
  trim_before_.reset();
  awaiting_seek_ = true;
}

void SourceLoop::on_seek(const cmd::Seek& seek) {
  const bool flushed = std::exchange(awaiting_seek_, false);  // the Flush dropped the held image and packets
  const SeekTarget where = seek.exact ? SeekTarget::PreviousKeyframe : SeekTarget::NearestKeyframe;
  const std::uint32_t file_seeks = media_.demuxer.file_seeks();
  if (auto moved = media_.demuxer.seek(seek.target_us, media_.video_track, where); !moved) {
    Refusal refused = moved.error();
    refused.recoverable = true;  // playback resumes where it was
    // A read error while seeking (IoFailed, DecodeFailed from the keyframe search) is still a refused seek:
    // the session warns and replays it, instead of taking it for the source giving up. The text keeps the
    // cause.
    refused.code = RefusalCode::SeekFailed;
    links_.listener->failed(refused);
    // The file moved (a read failed after repositioning): the decoder no longer holds its position, so we go
    // back to the last held image rather than deliver corrupted images. Refused without touching the file
    // (target out of bounds): the Flush has already dropped the held image and the reserve, so playback also
    // resumes at the last held image, without a gap. Without a Flush, or without a held image yet, the
    // decoder starts again where it was. The Flush emptied the reserve and the held image; without a held
    // image yet, playback resumes at the start rather than leave the decoder unaligned (audio packets from
    // the start would be lost).
    if (flushed && !last_pts_us_) last_pts_us_ = 0;
    if (media_.demuxer.file_seeks() != file_seeks || (flushed && last_pts_us_)) recover_position();
    return;
  }
  // The safe position is from now on the reached target, not the image before: a second seek refused before
  // the first held image goes back there, and not to the old position.
  last_pts_us_ = seek.target_us;
  media_.decoder.flush();
  forget_position();
  beyond_.clear();
  drop_before_ = seek.exact ? std::optional(seek.target_us) : std::nullopt;
  trim_before_ = drop_before_;
  media_.decoder.skip_before(drop_before_);
  idle_ = false;
}

// The decoder starts again as on another file, with the packets read past the end of the stretch. An exact
// seek whose target was never reached stops looking for it.
void SourceLoop::on_read_on() {
  awaiting_seek_ = false;
  idle_ = false;
  drop_before_.reset();
  media_.decoder.skip_before(std::nullopt);
  media_.decoder.flush();
  settled_ = std::exchange(beyond_, {});
  for (const Reading& packet : settled_) note_read(packet);
}

void SourceLoop::recover_position() {
  media_.decoder.flush();
  forget_position();
  beyond_.clear();
  idle_ = true;  // without a safe position, nothing leaves before the next successful seek
  trim_before_.reset();
  if (!last_pts_us_) return;
  const std::int64_t back_to = *last_pts_us_;
  if (auto back = media_.demuxer.seek(back_to, media_.video_track, SeekTarget::PreviousKeyframe); !back) {
    // No safe position anymore: nothing leaves before another seek, which the session replays.
    Refusal lost = back.error();
    lost.code = RefusalCode::SeekFailed;
    lost.detail = std::format("position lost: {}", lost.detail);
    lost.recoverable = true;
    links_.listener->failed(lost);
    return;
  }
  media_.decoder.flush();
  forget_position();
  drop_before_ = back_to;
  trim_before_ = back_to;
  media_.decoder.skip_before(drop_before_);
  idle_ = false;
}

// The held image and packets come from the old position or the old epoch: the reserve empties with them, and
// priming starts over.
void SourceLoop::forget_position() {
  held_frame_.reset();
  tell_held_back(false);
  ahead_.clear();
  ahead_bytes_ = 0;
  seen_.clear();
  seen_bytes_ = 0;
  settled_.clear();
  splice_.reset();
  last_dropped_.reset();
  reserve_.clear();
  keys_.clear();
  primed_ = false;
  input_ended_ = false;
  read_ = {};
  untimed_drops_ = 0;  // a seek counts its own untimed images, not those of the one it interrupted
}

// --- Delivery and decoding ---

SourceLoop::Progress SourceLoop::advance() {
  if (awaiting_seek_) return Progress::Idle;
  // The held packets leave first, without ever waiting here.
  const bool side_clear = reserve_.offer(epoch_);
  if (held_frame_) {
    DecodedFrame copy = *held_frame_;  // a copy: a refusal consumes nothing
    copy.epoch = epoch_;
    if (!links_.frames->try_push(std::move(copy))) {
      if (side_clear && read_ahead()) return Progress::Moved;
      tell_held_back(side_clear);
      return Progress::Blocked;
    }
    held_frame_.reset();
    tell_held_back(false);
    primed_ = true;
    return Progress::Moved;
  }
  // Once primed, the epoch takes back the back-pressure of the side queues, but not right away: a full side
  // queue lets the video advance until gpu refuses an image (held_frame_ above) or the reserve reaches half
  // its cap. A badly interleaved file (audio seconds ahead) does not starve the video of packets.
  if (!side_clear && primed_ && reserve_.bytes() >= links_.reserve_bytes / 2) return Progress::Blocked;
  if (idle_) return Progress::Idle;
  return decode();
}

void SourceLoop::tell_held_back(bool on) {
  if (std::exchange(held_back_, on) != on) links_.listener->held_back(on);
}

SourceLoop::Progress SourceLoop::decode() {
  auto frame = media_.decoder.receive();
  if (!frame) {
    fail(frame.error());
    return Progress::Idle;
  }
  if (*frame) {
    // An image without a timestamp cannot be judged; past kMaxUntimedDrops in a row, the target would never
    // be reached (the rest of the file dropped): playback resumes on it.
    const bool untimed = (*frame)->pts_us == kNoPts;
    untimed_drops_ = untimed ? untimed_drops_ + 1 : 0;
    if (drop_before_ && ends_before(**frame, *drop_before_) && untimed_drops_ <= kMaxUntimedDrops) {
      last_dropped_ = std::move(**frame);
      return Progress::Moved;
    }
    if (drop_before_ && untimed_drops_ > kMaxUntimedDrops)
      make_logger()->warn(
          "exact seek: {} frames in a row without a timestamp, playback resumes before the target",
          untimed_drops_);
    keep(std::move(**frame));
    return Progress::Moved;
  }
  if (media_.decoder.drained()) {
    if (drop_before_ && last_dropped_) {  // target in the last image: that is the one displayed
      keep(std::move(*last_dropped_));
      return Progress::Moved;
    }
    // The end of stream is only reported once all packets are delivered.
    if (!reserve_.empty()) return Progress::Blocked;
    idle_ = true;
    links_.listener->end_of_stream(epoch_, read_);
    return Progress::Idle;
  }
  if (!input_ended_) {
    std::optional<Reading> read = next_packet();
    if (!read) return Progress::Moved;
    Reading packet = std::move(*read);
    if (!packet && !packet.error().recoverable) {
      fail(packet.error());
      return Progress::Idle;
    }
    if (packet && *packet) return route(std::move(**packet));
    // End of the file or of a stretch, or unreadable remainder: the decoder returns its last images, then end
    // of stream.
    if (!packet) links_.listener->failed(packet.error());
    input_ended_ = true;
    if (auto ended = media_.decoder.send_end(); !ended) fail(ended.error());
    return idle_ ? Progress::Idle : Progress::Moved;
  }
  // Already reported to the decoder: it finishes returning its images (receive() leads to drained()).
  return Progress::Moved;
}

std::optional<SourceLoop::Reading> SourceLoop::read_file() {
  if (settled_.empty()) {
    Reading packet = media_.demuxer.read();
    note_read(packet);
    if (!links_.restarts) return packet;
    const bool more = packet && *packet;
    const TrackInfo* track = more ? media_.demuxer.track((*packet)->track) : nullptr;
    SpliceFinder::State state = seen_.empty() ? SpliceFinder::State::None : SpliceFinder::State::Open;
    if (!more)
      state = splice_.end();
    else if (track != nullptr)
      state = splice_.note(**packet, track->kind);
    if (seen_.empty() && state == SpliceFinder::State::None) return packet;
    set_aside(std::move(packet));
    if (state == SpliceFinder::State::Open &&
        (seen_.size() >= kMaxSeenPackets || seen_bytes_ >= kMaxSeenBytes))
      state = splice_.end();
    if (state == SpliceFinder::State::Open) return std::nullopt;
    settle(state);
  }
  Reading next = std::move(settled_.front());
  settled_.pop_front();
  return next;
}

void SourceLoop::note_read(const Reading& packet) {
  if (!packet || !*packet) return;
  if (const TrackInfo* track = media_.demuxer.track((*packet)->track))
    read_.add(track->kind, (*packet)->pts_us, (*packet)->duration_us);
}

void SourceLoop::set_aside(Reading packet) {
  const bool more = packet && *packet;
  if (more) seen_bytes_ += (*packet)->footprint();
  // What ends the file comes after all of it.
  seen_.push_back({.packet = std::move(packet), .beyond = !more || splice_.beyond()});
}

// The other tracks have said: either the packets set aside go on in their order, or the stream ends after
// those of the first recording, and the others wait for the ReadOn.
void SourceLoop::settle(SpliceFinder::State state) {
  const bool found = state == SpliceFinder::State::Found;
  for (Seen& seen : std::exchange(seen_, {}))
    (found && seen.beyond ? beyond_ : settled_).push_back(std::move(seen.packet));
  seen_bytes_ = 0;
  if (!found) return;
  settled_.emplace_back(std::nullopt);
  read_ = {
      .played_us = splice_.stops_us(), .all_us = splice_.stops_us(), .restarts_us = splice_.restarts_us()};
  make_logger()->info("the timestamps go back from {} to {} ms: the file starts over there",
                      splice_.stops_us() / 1000, splice_.restarts_us() / 1000);
}

std::optional<SourceLoop::Reading> SourceLoop::next_packet() {
  if (ahead_.empty()) return read_file();
  Reading first = std::move(ahead_.front());
  ahead_.pop_front();
  if (first && *first) ahead_bytes_ -= (*first)->footprint();
  return first;
}

// The image held back waits for the audio clock, and the clock for a sound further in the file (a hole, a
// late start, a file that puts the picture well before its sound): one more packet read to find it, the video
// ones kept as they are. false: the sound is there, or too far.
bool SourceLoop::read_ahead() {
  if (!held_frame_) return false;
  const std::int64_t pts_us = held_frame_->pts_us;
  if (idle_ || input_ended_ || pts_us == kNoPts) return false;
  if (ahead_.size() >= kMaxAheadPackets || ahead_bytes_ >= kMaxAheadBytes) return false;
  if (!ahead_.empty() && (!ahead_.back() || !*ahead_.back())) return false;  // end of the file, or a refusal
  const auto lacks = [&](const PacketRoute& route) { return route.sink->lacks(epoch_, pts_us); };
  if (std::ranges::none_of(links_.packets, lacks)) return false;
  std::optional<Reading> read = read_file();
  if (!read) return true;
  Reading packet = std::move(*read);
  if (packet && *packet) {
    if ((*packet)->track != media_.video_track) {
      std::ignore = route(std::move(**packet));
      return true;
    }
    ahead_bytes_ += (*packet)->footprint();
  }
  ahead_.push_back(std::move(packet));
  return true;
}

SourceLoop::Progress SourceLoop::route(Packet packet) {
  if (packet.track == media_.video_track) {
    note_key(packet);
    if (auto sent = media_.decoder.send(packet); !sent) {
      fail(sent.error());
      return Progress::Idle;
    }
    return Progress::Moved;
  }
  const auto it = std::ranges::find(links_.packets, packet.track, &PacketRoute::track);
  if (it == links_.packets.end()) return Progress::Moved;  // only read for the extent (measure_all)
  const auto index = static_cast<std::size_t>(it - links_.packets.begin());
  // Audio that ends well before an exact seek's target is useless; subtitles are still delivered, rendering
  // needs the events still running.
  const TrackInfo* info = media_.demuxer.track(packet.track);
  if (info != nullptr && info->kind == TrackKind::Audio && audio_before_preroll(packet, trim_before_))
    return Progress::Moved;
  packet.discard_before_us = trim_before_;
  if (auto kept = reserve_.route(index, std::move(packet), epoch_); !kept) {
    fail(kept.error());
    return Progress::Idle;
  }
  return Progress::Moved;
}

void SourceLoop::note_key(const Packet& packet) {
  if (!packet.keyframe || packet.pts_us == kNoPts || !packet.av || packet.av->pos < 0) return;
  if (keys_.size() == kMaxKeysHeld) keys_.erase(keys_.begin());
  keys_.push_back({.pts_us = packet.pts_us, .file_pos = packet.av->pos});
}

void SourceLoop::keep(DecodedFrame frame) {
  // The latest first: timestamps that start over give the same pts twice. An image that repeats a field is
  // shown later than its packet says (PulldownClock).
  const auto key = std::ranges::find_if(keys_.rbegin(), keys_.rend(), [&](const KeyPacket& packet) {
    return packet.pts_us == frame.pts_us || add_saturated(packet.pts_us, kPulldownShiftUs) == frame.pts_us;
  });
  if (key != keys_.rend()) {
    frame.file_pos = key->file_pos;
    keys_.erase(keys_.begin(), key.base());
  }
  drop_before_.reset();
  media_.decoder.skip_before(std::nullopt);
  untimed_drops_ = 0;
  last_dropped_.reset();
  held_frame_ = std::move(frame);
  if (held_frame_->pts_us != kNoPts) last_pts_us_ = held_frame_->pts_us;
  held_frame_->id = SourceId{next_id_++};
}

void SourceLoop::fail(const Refusal& refusal) {
  idle_ = true;
  links_.listener->failed(refusal);
}

}  // namespace kirari::media
