// Percentage displayed during the preparation of an engine.
//
// The Vulkan builder's steps (kernel measurement, quality gate) tell the real progress: the bar follows them.
// Without them, the bar moves with the elapsed time relative to the expected duration (that of past
// preparations, build_history.h, or a default duration scaled by pixels), slows down beyond it, never goes
// back and only reaches 100 % at the end; the start and end markers serve as a floor.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace kirari::app::play {

// The step reported by the backend in the interface's language; an unknown step stays as it is.
std::string build_stage_text(std::string_view stage);

// Expected duration, in seconds, without a previous build of the model. Inherited from the retired TensorRT
// builder (SPAN at 720p on the 4070 Ti); the first Vulkan and CUDA preparations are not measured yet: the
// Vulkan steps correct the countdown once they come.
inline constexpr double kDefaultBuildSeconds = 60.0;

class BuildProgress {
 public:
  BuildProgress(double expected_seconds, std::int64_t started_us);

  // Build marker (fraction 0 to 1, backend step): the bar's floor. A Vulkan builder step beyond its start
  // makes the bar follow the steps, and no longer the expected time.
  void marker(float fraction, std::string_view stage = {});
  void finish() { finished_ = true; }
  // The fraction to display at this instant, 0 to 1; 1 only once finished. Never less than the last one: the
  // first builder step may be behind the elapsed time.
  float fraction(std::int64_t now_us);
  double elapsed_seconds(std::int64_t now_us) const;
  // The estimated remaining time, like Windows's file copy or 7-Zip: at first the expected duration (past
  // preparations), then, as soon as the builder's steps tell the progress, the part not done of a whole
  // duration that moves from the expected one to the observed pace (elapsed ÷ fraction), weighted by the
  // fraction done. The estimate therefore goes up when a step stalls; 0 once finished, or without steps once
  // the expected duration is exceeded.
  double remaining_seconds(std::int64_t now_us) const;
  bool stepped() const { return stepped_; }
  // More than one and a half times the expected duration: the bar at 99 % would no longer say anything, the
  // screen switches to the bar without a percentage, with the elapsed time in the detail.
  bool overdue(std::int64_t now_us) const {
    return !finished_ && !stepped_ && elapsed_seconds(now_us) > 1.5 * expected_s_;
  }
  double expected_seconds() const { return expected_s_; }

 private:
  float time_fraction(std::int64_t now_us) const;  // the elapsed time against the expected duration

  double expected_s_;
  std::int64_t started_us_;
  float marker_ = 0.0F;
  float shown_ = 0.0F;    // the last fraction displayed
  bool stepped_ = false;  // builder steps have come
  bool finished_ = false;
};

// Expected duration to prepare a model at pixels (height × width of the input), without a measured past
// preparation (build_history.h): first_s at kReferencePixels, lengthened as pixels^0.8 for a larger input,
// never shortened.
double expected_build_seconds(std::int64_t pixels, double first_s = kDefaultBuildSeconds);

}  // namespace kirari::app::play
