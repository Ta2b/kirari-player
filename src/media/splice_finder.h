// Where the timestamps of a file start over: two recordings put end to end, whose second one is dated before
// the end of the first. The picture and the sound then stop together and start again together, earlier. One
// of the two alone is a wrong date, or a disorder of the container, and is played as it is. The opposite
// jump, forward, is the clock's business (core/timestamp_jump.h).
//
// Pure: fed with the packets in file order. The first track that goes back leaves the question open until the
// others have gone back too, or gone on.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/types.h"
#include "media/packet.h"
#include "media/track.h"

namespace kirari::media {

class SpliceFinder {
 public:
  // Less than this is the disorder of an ordinary file: B-frames without a decoding date, a bad multiplexer.
  static constexpr std::int64_t kBackUs = 1'000'000;

  enum class State : std::uint8_t {
    None,     // the timestamps go on
    Open,     // a track went back, the others have not said yet
    Found,    // the file starts over
    Refused,  // the others go on: one more date to play as it is
  };
  // The next packet of the file. After Found or Refused, the search starts again from there.
  State note(const Packet& packet, TrackKind kind);
  // The end of the file, or of what may be read ahead: the question is settled with what was seen.
  State end();
  // The file moved (a seek): nothing is known of its timestamps.
  void reset() { *this = SpliceFinder(); }

  // Of the packet just noted: it comes after the place where the file starts over, if there is one.
  bool beyond() const { return beyond_; }
  // Once Found: where what comes before stops, and where the first picture or sound beyond starts.
  std::int64_t stops_us() const { return stops_us_; }
  std::int64_t restarts_us() const { return restarts_us_; }

 private:
  struct Track {
    int index = -1;
    bool picture = false;
    std::int64_t end_us = kNoPts;  // before it went back
    bool back = false;
    std::int64_t to_us = kNoPts;    // its first packet beyond
    std::int64_t last_us = kNoPts;  // the end of the latest one
  };
  Track& track(int index, bool picture);
  State judge() const;
  State settle(State state);

  std::vector<Track> tracks_;
  bool open_ = false;
  bool beyond_ = false;
  std::int64_t from_us_ = kNoPts;  // how far the tracks had got when the first one went back
  std::int64_t to_us_ = kNoPts;    // where it went
  std::int64_t stops_us_ = kNoPts;
  std::int64_t restarts_us_ = kNoPts;
};

}  // namespace kirari::media
