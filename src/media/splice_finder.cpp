#include "media/splice_finder.h"

#include <algorithm>
#include <limits>

#include "core/saturated.h"
#include "core/timestamp_jump.h"

namespace kirari::media {

SpliceFinder::Track& SpliceFinder::track(int index, bool picture) {
  const auto known = std::ranges::find(tracks_, index, &Track::index);
  if (known != tracks_.end()) return *known;
  return tracks_.emplace_back(Track{.index = index, .picture = picture});
}

SpliceFinder::State SpliceFinder::note(const Packet& packet, TrackKind kind) {
  const State unchanged = open_ ? State::Open : State::None;
  if (kind != TrackKind::Video && kind != TrackKind::Audio) {
    beyond_ = open_ && packet.pts_us != kNoPts &&
              time_distance(packet.pts_us, to_us_) < time_distance(packet.pts_us, from_us_);
    return unchanged;
  }
  const bool picture = kind == TrackKind::Video;
  Track& t = track(packet.track, picture);
  beyond_ = t.back;
  // In file order, only the decoding date of the images increases.
  const std::int64_t at_us = picture && packet.dts_us != kNoPts ? packet.dts_us : packet.pts_us;
  if (at_us == kNoPts) return unchanged;
  const std::int64_t end_us = add_saturated(at_us, std::max<std::int64_t>(packet.duration_us, 0));
  if (t.back) {
    const bool returned = time_distance(at_us, t.end_us) < time_distance(at_us, t.last_us);
    t.last_us = end_us;
    if (returned) return settle(State::Refused);
  } else if (t.end_us != kNoPts && at_us < t.end_us &&
             time_distance(at_us, t.end_us) > static_cast<std::uint64_t>(kBackUs)) {
    if (!open_) {
      // Not this track's end: a still image under music may have stopped long before the sound.
      from_us_ = std::ranges::max(tracks_, {}, &Track::end_us).end_us;
      to_us_ = at_us;
    }
    open_ = beyond_ = t.back = true;
    t.to_us = at_us;
    t.last_us = end_us;
  } else {
    t.end_us = end_us;
  }
  return open_ ? settle(judge()) : State::None;
}

SpliceFinder::State SpliceFinder::judge() const {
  const std::int64_t together_us = core::kJumpTogetherUs;
  bool picture = false;
  bool settled = false;  // the picture has gone far enough beyond for a sound still to come to be over
  bool sound = false;
  bool awaited = false;
  for (const Track& t : tracks_) {
    if (t.back) {
      picture = picture || t.picture;
      sound = sound || !t.picture;
      settled = settled || (t.picture && t.last_us > add_saturated(t.to_us, together_us));
    } else if (t.end_us > add_saturated(from_us_, kBackUs)) {
      return State::Refused;  // before the picture has gone far enough, both at the same pace
    } else {
      awaited = awaited || t.end_us >= add_saturated(from_us_, -together_us);
    }
  }
  return picture && (settled || (sound && !awaited)) ? State::Found : State::Open;
}

SpliceFinder::State SpliceFinder::end() {
  if (!open_) return State::None;
  const bool picture = std::ranges::any_of(tracks_, [](const Track& t) { return t.picture && t.back; });
  return settle(picture ? State::Found : State::Refused);
}

SpliceFinder::State SpliceFinder::settle(State state) {
  if (state == State::Open) return state;
  if (state == State::Found) {
    stops_us_ = std::numeric_limits<std::int64_t>::min();
    restarts_us_ = std::numeric_limits<std::int64_t>::max();
    // A track that stopped before the others would seem to go back when it comes again.
    std::erase_if(tracks_, [](const Track& t) { return !t.back; });
    for (const Track& t : tracks_) {
      stops_us_ = std::max(stops_us_, t.end_us);
      restarts_us_ = std::min(restarts_us_, t.to_us);
    }
  }
  for (Track& t : tracks_) {
    if (t.back) t.end_us = t.last_us;
    t.back = false;
  }
  open_ = false;
  return state;
}

}  // namespace kirari::media
