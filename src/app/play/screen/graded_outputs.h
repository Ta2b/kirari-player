// The outputs the grade before the warp graded for (chain/run/source_grade.h). Each change of the output's
// color space gets a serial, carried by the frames graded for it (RingFrame::graded): after an HDR/SDR
// switch, the frames already in the ring, and the sources the interpolation keeps as a pair, are tagged with
// the space they are in, which libplacebo converts to the new output, and not with the new output's (SDR
// codes read as PQ flashed the whole screen at its peak).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include <libplacebo/colorspace.h>

namespace kirari::app::play {

class GradedOutputs {
 public:
  // The serial of this output: the last one's if it is the same space, otherwise a new one. Never 0.
  std::uint32_t publish(const pl_color_space& output);
  // The output a frame was graded for; `current` if the serial is no longer kept (only the last few are).
  pl_color_space color_of(std::uint32_t serial, const pl_color_space& current) const;

 private:
  struct Kept {
    std::uint32_t serial = 0;
    pl_color_space color{};
  };
  // A ring of 8 slots and an interpolation pair hold far fewer switches than that.
  static constexpr std::size_t kKept = 8;
  std::array<Kept, kKept> kept_{};
  std::uint32_t last_ = 0;
};

}  // namespace kirari::app::play
