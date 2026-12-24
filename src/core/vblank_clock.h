// The display's vblank clock, learned from the dates when frames became visible (Vulkan presentation
// feedback, or wp_presentation). Pure: no I/O, no clock of its own.
//
// Each observation gives the display date of a frame; it is assigned an integer vblank number relative to the
// first one, and a linear regression over the last 256 gives the phase and the period of the grid. From that:
// the real frequency (164.78 Hz and not 165), and the output latency, that is the median gap between the
// target instant and the displayed instant.
//
// The step that numbers vblanks is the display's announced period (set_nominal_period: the refresh duration
// of the swapchain or of the compositor), never the smallest gap seen: a player that only presents on a new
// frame (23.976 fps on 144 Hz, every 6 or 7 vblanks) has no single-vblank gap, and the grid would then learn
// the content rate. A date that does not fall near a whole multiple of the period is dropped. Without an
// announced period (VRR, unknown frequency), no grid: nothing would say whether a seen gap counts one vblank
// or several.
#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>

namespace kirari::core {

struct VblankGrid {
  double phase_us = 0.0;   // date of a grid vblank
  double period_us = 0.0;  // duration of a vblank
  // The date of the k-th vblank after the phase.
  double at(std::int64_t k) const { return phase_us + period_us * static_cast<double>(k); }
  // The (fractional) number of the vblank at date t_us.
  double index_of(double t_us) const { return (t_us - phase_us) / period_us; }
};

class VblankClock {
 public:
  static constexpr std::size_t kWindow = 256;
  static constexpr std::size_t kMinSamples = 8;

  // A date further than this from a whole multiple of the period (in periods) is not a vblank.
  static constexpr double kOffGrid = 0.3;
  // The regression only replaces the announced period for numbering if it stays within 2 % of it.
  static constexpr double kNominalTolerance = 0.02;
  // That many dates dropped in a row: the last kept one was wrong, the grid starts over.
  static constexpr int kMaxRejects = 8;
  // A longer gap: the vblank number can no longer be counted, the grid starts over. Below, a pause or a
  // hidden window does not change the display: its grid still counts, and kMaxRejects drops it if it was
  // wrong.
  static constexpr std::int64_t kMaxGapUs = 1'800'000'000;

  // The display's announced period, in µs (0: unknown). Changed by more than 0.5 % (another mode, another
  // display): the grid starts over.
  void set_nominal_period(double period_us);
  double nominal_period_us() const { return nominal_us_; }

  // visible_us: date when the frame appeared; target_us: target date (0: unknown).
  void observe(std::int64_t visible_us, std::uint64_t id, std::int64_t target_us);

  // The fitted grid; nothing until kMinSamples dates have been seen, or without an announced period.
  std::optional<VblankGrid> grid() const { return fit_; }
  // The measured frequency, in Hz; 0 without a grid.
  double hz() const;
  // Median of (displayed − target) over the frames that had a target date; 0 without a measurement.
  std::int64_t output_latency_us() const;
  std::size_t samples() const { return times_.size(); }
  void reset();

 private:
  struct Sample {
    std::int64_t visible_us;
    std::int64_t k;  // vblank number since the first observation
  };
  void restart(std::int64_t visible_us);  // the grid starts over from this date
  void push(std::int64_t visible_us, std::int64_t steps);
  void refit();  // the regression of the kept dates, in fit_
  std::deque<Sample> times_;
  std::deque<std::int64_t> latencies_;
  std::optional<VblankGrid> fit_;
  double nominal_us_ = 0.0;
  std::int64_t last_k_ = 0;
  std::int64_t last_us_ = 0;
  int rejects_ = 0;
  bool have_last_ = false;
};

}  // namespace kirari::core
