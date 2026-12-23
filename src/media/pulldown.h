// Soft telecine: a film at 23.976 fps coded whole on an NTSC disc, one image in two asking the player to show
// its first field again (repeat_first_field in MPEG-2, pic_struct in H.264; AVFrame::repeat_pict). The images
// then last three and two fields in turn: 50 and 33 ms instead of 41.7. Hard telecine, whose repeated fields
// are coded, goes through Deinterlacer alone.
#pragma once

#include <cstdint>

#include "media/av_util.h"
#include "media/track.h"

namespace kirari::media {

// How long after `start_us` the field `fields` later starts, at 59.94 fields per second.
constexpr std::int64_t ntsc_fields_us(std::int64_t fields) {
  return fields * 1'001'000 / 60;
}
// Half a field: how early a three-field image starts, on the even grid of the film.
inline constexpr std::int64_t kPulldownShiftUs = 8'342;

// A whole image whose first field is shown again.
bool repeats_field(const AVFrame& frame);

// Brings the images of a soft telecine back to the even pace of the film. In fields, they start at 0, 3, 5,
// 8, 10… or 0, 2, 5, 7, 10…: those that last three fields start half a field before the grid 0.5, 3, 5.5, 8…,
// the others are on it. The shift only depends on the image itself, so that playback, the shot pre-analysis
// and a seek give it the same instant.
class PulldownClock {
 public:
  PulldownClock() = default;
  // `track` as opened. At 29.97 fps the instants are taken as those of the fields, at 23.976 fps as already
  // even, until two images tell; any other rate is left alone.
  explicit PulldownClock(const TrackInfo& track);

  // A decoded image, in decoding order: pts keeps the container's instant, which counts fields, and
  // best_effort_timestamp becomes the instant to show it at.
  void time(AVFrame& frame);
  void jump();  // the next image does not follow the last one

 private:
  bool ntsc_ = false;
  bool in_fields_ = false;         // the container's instants follow the fields
  std::int64_t last_us_ = kNoPts;  // the last image's instant
  std::int64_t last_fields_ = 0;   // and its length
};

}  // namespace kirari::media
