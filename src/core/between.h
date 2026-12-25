// Where an interpolated picture stands between the two sources it was made from: what goes with the picture
// without being in it (a sign of the subtitle track) follows the same motion.
#pragma once

#include <cstdint>

namespace kirari {

struct Between {
  std::int64_t from_us = 0;  // the source it leaves
  std::int64_t to_us = 0;    // the one it goes toward
  double at = 0.0;           // the way done, 0 at from_us, 1 at to_us: not always the time elapsed
  friend bool operator==(const Between&, const Between&) = default;
};

}  // namespace kirari
