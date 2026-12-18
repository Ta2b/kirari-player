// A track tagged interlaced whose fields within an image are from the same instant (an anime PAL DVD in 2:2,
// a progressive H.264 MBAFF marked interlaced) has nothing to deinterlace: bwdif would still interpolate one
// field and halve the vertical resolution before SPAN. fieldmatch stitches same-instant fields back together,
// and bwdif then only processes what remains combed.
//
// But on real interlaced content (fields from two instants), fieldmatch before bwdif loses quality (measured:
// 31.8 dB against 34.8 dB for bwdif alone on a test pattern), hence a measurement before choosing.
//
// A comb shows as the difference between neighboring lines (different fields) relative to the difference
// between lines of the same parity: about 0.5 to 0.9 when both fields are from the same instant, 1.1 and more
// when an object moved between them.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace kirari::media {

class FieldAlignmentMeter {
 public:
  enum class Verdict : std::uint8_t {
    Unknown,  // too few images, too little motion, or a ratio in between
    Aligned,  // the fields are from the same instant: fieldmatch stitches them back without loss
    Combed,   // combs: real interlaced content, bwdif alone
  };

  // The luma plane of an image: `sample_bytes` bytes (1 or 2, little-endian) per sample, `bits` useful bits
  // (8, 10, 12, 16).
  void push(const std::uint8_t* luma, std::ptrdiff_t stride, int width, int height, int sample_bytes,
            int bits);
  Verdict verdict() const;
  int compared() const { return compared_; }
  int moving() const { return moving_; }
  int combed() const { return combed_; }

 private:
  std::vector<std::uint16_t> previous_;  // sampled same-parity lines of the previous image
  int compared_ = 0;                     // images compared with their previous one
  int moving_ = 0;                       // whose scene moved and whose ratio is measurable
  int aligned_ = 0;                      // whose neighboring lines do not contradict each other
  int combed_ = 0;                       // whose neighboring lines contradict each other
};

}  // namespace kirari::media
