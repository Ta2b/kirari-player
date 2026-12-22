// "kirari bench" (docs/ARCHITECTURE.md): what the user sees. Three readable steps, a global progress bar and
// run failures always explained in one sentence. Nothing here plays or touches the interface: these are pure
// functions and two small objects, which the evaluation (auto_bench_run.h) and its display share.
#pragma once

#include <chrono>
#include <cstdint>
#include <deque>
#include <expected>
#include <filesystem>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>

#include "app/play/bench/auto_bench.h"
#include "app/play/settings/settings.h"
#include "core/process.h"
#include "core/types.h"

namespace kirari::app::play {

// The steps, in order. The user reads "Step 2 of 3: …", never "level" or "tier".
enum class BenchStep : int {
  Prepare = 1,  // the first run: loads (and if needed builds) the engines, estimates the machine
  Levels,       // the recommended settings, from the lightest to the heaviest that holds
  Explore,      // the resolution and the interpolation model above, if the machine has headroom
};
inline constexpr int kBenchSteps = 3;

// "Step 2 of 3: testing the "Fast" settings".
std::string step_line(BenchStep step, std::string_view what);
// The global bar: the weight of each step, then the done share of the current step (0 to 1).
float overall_fraction(BenchStep step, float within);

// The progress, written by the evaluation's thread and read by the interface at each frame.
class BenchProgress {
 public:
  struct View {
    BenchStep step = BenchStep::Prepare;
    std::string what;       // "testing the "Fast" settings"
    float fraction = 0.0F;  // global, 0 to 1
    std::string note;       // one more word ("first time: building can take several minutes")
  };
  void set(BenchStep step, std::string what, float within = 0.0F, std::string note = {});
  void set_note(std::string note);
  View get() const;

 private:
  mutable std::mutex mutex_;
  BenchStep step_ = BenchStep::Prepare;
  std::string what_;
  float within_ = 0.0F;
  std::string note_;
};

// The last lines a child wrote, to say why its run returned nothing and for the log.
class ChildTail {
 public:
  explicit ChildTail(std::size_t keep = 12) : keep_(keep) {}
  void add(std::string_view line);
  // The last line that looks like an error (erreur, refus, échec, failed, error), otherwise the last line;
  // without the log's timestamp or channel, cut at 200 characters. Empty without a line.
  std::string problem() const;
  std::string text() const;  // the kept lines, one per line (the log)

 private:
  std::size_t keep_;
  std::deque<std::string> lines_;
};

// "[2026-10-29 12:53:57.048] [app] [error] refus : x" becomes "refus : x".
std::string strip_log_prefix(std::string_view line);

// Why a run returned nothing, in one sentence: "The run of the "Fast" settings returned nothing: …". what:
// "of the "Fast" settings"; problem: the child's last error line (may be empty); limit: the delay it was
// given. Cancelled and a normal end have no sentence (empty).
std::string explain_trial(std::string_view what, const core::ProcessExit& exit, std::string_view problem,
                          std::chrono::seconds limit);
// Normal end without a readable measurement file.
std::string explain_no_reading(std::string_view what, std::string_view detail);

}  // namespace kirari::app::play
