// The interlaced passages of a soft telecine (pulldown.h). An encoder leaves interlaced what it could not
// flag: film whose cadence was cut by an edit, or true video at 29.97 fps (credits, CGI). The first loses one
// image in five to inverse telecine, the second must keep them all, and nothing in the file says which it is.
// Each image therefore waits for those that follow, and their fields tell (TelecineMeter).
#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>

#include "media/av_util.h"
#include "media/telecine.h"

namespace kirari::media {

class FilmPassages {
 public:
  struct Judged {
    FramePtr frame;
    bool film = true;  // telecine, soft or hard; false: video at 29.97 fps
  };

  void push(FramePtr frame);
  void end();  // nothing follows: the images held are judged on what is there
  // The oldest image, once enough follow it.
  std::optional<Judged> pull();
  void reset();

 private:
  struct Ahead {
    FramePtr frame;
    bool soft = false;
    TelecineMeter::Change change = TelecineMeter::Change::Unknown;
  };

  std::deque<Ahead> ahead_;
  TelecineMeter meter_;
  bool film_ = true;  // without a conclusion, the last one stays; first the assumption that suits anime
  bool ended_ = false;
};

}  // namespace kirari::media
