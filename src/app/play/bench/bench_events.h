// What a bench child tells its parent: one JSON line per event on its standard output,
//   kirari-bench {"event":"build"}
//   kirari-bench {"event":"refusal","code":"DeviceLost","detail":"…"}
// which the parent reads field by field, instead of looking for words in the child's log.
#pragma once

#include <optional>
#include <string>
#include <string_view>

namespace kirari::app::play {

struct ChildBenchEvent {
  std::string event;  // "build": an engine is being built; "refusal": playback stopped on a refusal
  std::string code;   // name(RefusalCode) of a refusal
  std::string detail;
  friend bool operator==(const ChildBenchEvent&, const ChildBenchEvent&) = default;
};

inline constexpr std::string_view kBenchEventTag = "kirari-bench ";

std::string bench_event_line(const ChildBenchEvent& event);  // without a line ending
// The event of a child's line; absent for any other line, or malformed JSON.
std::optional<ChildBenchEvent> parse_bench_event(std::string_view line);

// In the child (--bench-out): writes the event to standard output, flushed at once. No effect as long as
// set_bench_child has not been called. Safe from any thread.
void set_bench_child(bool child);
void tell_bench_parent(const ChildBenchEvent& event);

}  // namespace kirari::app::play
