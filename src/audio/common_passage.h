// The longest passage common to two audio fingerprints (fingerprint.h): the opening or ending of two episodes
// of the same season, at different instants in each. All shifts of one against the other are tried; at each,
// the average difference over a sliding second tells whether the sound is the same (a few bits out of 32) or
// not (16 on average for two unrelated sounds).
#pragma once

#include <optional>
#include <stop_token>

#include "audio/fingerprint.h"

namespace kirari::audio {

struct PassageSpec {
  double min_s = 20.0;   // shorter: a shared line or sound effect, not an opening
  double max_s = 150.0;  // longer: something other than an opening (a replayed recap)
  // Average difference allowed over one second, in bits out of 32: two unrelated sounds are at 16 ± 0.5, the
  // same opening under a sound effect or another mix at 5 or 6, with peaks at 9.
  double max_bits = 12.0;
};

// A passage, in seconds from the start of each fingerprint.
struct Passage {
  double a_start = 0.0;
  double a_end = 0.0;
  double b_start = 0.0;
  double b_end = 0.0;
};

// The longest common passage, its edges aligned on the nearest silence (within 1 s) when there is one;
// nothing if none is as long as spec.min_s, if it exceeds spec.max_s, or if stop is requested. A silent frame
// resembles no other: two silences do not make a common passage.
std::optional<Passage> longest_common_passage(const Fingerprint& a, const Fingerprint& b,
                                              const PassageSpec& spec = {}, const std::stop_token& stop = {});

}  // namespace kirari::audio
