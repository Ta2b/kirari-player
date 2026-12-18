// Audio fingerprint of a passage, to find the opening and ending common to two episodes (the method of
// Jellyfin's Intro Skipper plugin, with a Haitsma and Kalker style fingerprint, "A Highly Robust Audio
// Fingerprinting System", ISMIR 2002): 32 bits per 32 ms frame, the sign of the energy differences between 33
// bands from 300 to 2000 Hz from one frame to the next. Robust to gain, codec and mix; two frames of the same
// sound differ by a few bits, two different sounds by about half.
#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace kirari::audio {

inline constexpr int kFingerprintRate = 8'000;  // Hz: the mono fingerprint() expects
inline constexpr int kFingerprintHop = 256;     // samples between two frames: 32 ms
inline constexpr double kFingerprintFrameS = static_cast<double>(kFingerprintHop) / kFingerprintRate;

struct Fingerprint {
  std::vector<std::uint32_t> bits;  // one value per frame
  std::vector<float> loudness;      // frame level, in dBFS (-120: digital silence)
};

// The fingerprint of a mono signal at kFingerprintRate. Less than a window of signal: empty.
Fingerprint fingerprint(std::span<const float> mono);

}  // namespace kirari::audio
