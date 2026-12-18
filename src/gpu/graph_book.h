// The registry of an engine's CUDA graphs: per address set, a warm launch, a capture, then replays. Pure
// (without CUDA) so it can be tested; the engine keeps the graphs themselves, stored by the index next()
// returns. Overflow (no room left for a new address set) and failures are counted and reported, instead of a
// silent direct launch.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <format>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kirari::gpu {

enum class GraphStep : std::uint8_t {
  Direct,    // graphs off: direct launch
  Warm,      // first launch of the address set (allocations outside the capture)
  Capture,   // second: capture during the launch
  Replay,    // the graph exists: replay it
  Overflow,  // no room left: direct launch, counted
};

struct GraphCounters {
  std::uint64_t warm = 0;
  std::uint64_t captures = 0;
  std::uint64_t capture_failures = 0;
  std::uint64_t replays = 0;
  std::uint64_t overflow = 0;
  std::uint64_t launch_failures = 0;
  friend bool operator==(const GraphCounters&, const GraphCounters&) = default;
};

template <class Key>
class GraphBook {
 public:
  struct Pick {
    GraphStep step = GraphStep::Direct;
    std::size_t index = 0;  // the graph's slot, for Warm, Capture and Replay
  };

  // At least one slot: an empty registry would have no entry to evict (next() dereferences it).
  GraphBook(std::size_t capacity, int capture_attempts)
      : capacity_(std::max<std::size_t>(capacity, 1)), attempts_(capture_attempts) {}

  // Graphs off for this launch: the caller launches directly without drawing next(). After kRetryAfterDirect
  // direct launches, the graphs are tried again: a passing cause (low memory at the start of playback) no
  // longer turns them off for the whole session.
  bool skip() { return still_off(); }

  Pick next(const Key& key) {
    if (still_off()) return {};
    ++tick_;
    auto found = std::ranges::find(entries_, key, &Entry::key);
    if (found == entries_.end()) {
      if (entries_.size() >= capacity_) {
        // Full: an entry that has not been used for kStaleAfter × capacity draws (addresses from a past ring
        // generation) gives up its place; a live address set is never evicted, otherwise a cycle wider than
        // the registry would stay in endless captures.
        const auto oldest = std::ranges::min_element(entries_, {}, &Entry::used);
        if (tick_ - oldest->used <= kStaleAfter * capacity_) {
          ++counters_.overflow;
          if (!overflow_said_) {
            overflow_said_ = true;
            notice_ = std::format(
                "graphes CUDA : plus de place pour un {}e jeu d'adresses, lancements directs", capacity_ + 1);
          }
          return {.step = GraphStep::Overflow};
        }
        // The caller destroys this slot's graph at the next capture (Capture on an index that already has
        // one).
        *oldest = Entry{.key = key};
        found = oldest;
      } else {
        entries_.push_back(Entry{.key = key});
        found = entries_.end() - 1;
      }
    }
    found->used = tick_;
    const std::size_t index = static_cast<std::size_t>(found - entries_.begin());
    if (found->ready) {
      ++counters_.replays;
      // Enough replays in a row without a refusal: past failures (a resume from sleep, hours earlier) no
      // longer count towards turning the graphs off.
      if (++healthy_ >= kHealAfterReplays) {
        capture_streak_ = 0;
        launch_streak_ = 0;
      }
      return {.step = GraphStep::Replay, .index = index};
    }
    last_ = index;
    if (!found->warmed) {
      found->warmed = true;
      ++counters_.warm;
      return {.step = GraphStep::Warm, .index = index};
    }
    return {.step = GraphStep::Capture, .index = index};
  }

  // The result of the capture next() just asked for. After `attempts` refusals in a row, the graphs are
  // turned off; a successful capture resets the series (isolated refusals, each followed by a success, turn
  // nothing off).
  void captured(bool ok, std::string_view reason = {}) {
    if (ok) {
      ++counters_.captures;
      capture_streak_ = 0;
      if (last_ < entries_.size()) entries_[last_].ready = true;
      return;
    }
    ++counters_.capture_failures;
    healthy_ = 0;
    if (++capture_streak_ >= attempts_) {
      off_ = true;
      notice_ = std::format("graphes CUDA coupés : capture refusée {} fois, dernière erreur : {}",
                            capture_streak_, reason);
    }
  }

  // A replay or a launch that fails without a sticky error: counted; this slot's graph is forgotten (the
  // caller destroys it and launches directly), it is captured again on the next pass. After
  // kMaxLaunchFailures failures without kHealAfterReplays successful replays between them, the graphs are
  // turned off with a notice.
  static constexpr int kMaxLaunchFailures = 3;
  static constexpr std::uint64_t kHealAfterReplays = 1000;  // about forty seconds at 24 fps
  static constexpr std::uint64_t kStaleAfter = 64;          // draws per registry slot
  static constexpr std::uint64_t kRetryAfterDirect = 2000;  // nearly a minute and a half at 24 fps
  void launch_failed(std::size_t index) {
    ++counters_.launch_failures;
    healthy_ = 0;
    if (index < entries_.size()) entries_[index].ready = false;
    if (++launch_streak_ >= kMaxLaunchFailures && !off_) {
      off_ = true;
      notice_ = std::format("graphes CUDA coupés : rejeu refusé {} fois, lancements directs", launch_streak_);
    }
  }

  bool off() const { return off_; }
  const GraphCounters& counters() const { return counters_; }
  std::size_t size() const { return entries_.size(); }
  // The word for the backend log, once; empty otherwise.
  std::string take_notice() { return std::exchange(notice_, std::string()); }
  // Forgets all graphs (the addresses changed); the counters stay, the failure series restart from zero and
  // turned-off graphs are tried again.
  void clear() {
    entries_.clear();
    overflow_said_ = false;
    capture_streak_ = 0;
    launch_streak_ = 0;
    healthy_ = 0;
    off_ = false;
    direct_ = 0;
  }

 private:
  bool still_off() {
    if (!off_) return false;
    if (++direct_ < kRetryAfterDirect) return true;
    off_ = false;
    direct_ = 0;
    capture_streak_ = 0;
    launch_streak_ = 0;
    healthy_ = 0;
    notice_ = std::format("graphes CUDA réessayés après {} lancements directs", kRetryAfterDirect);
    return false;
  }

  struct Entry {
    Key key;
    bool warmed = false;
    bool ready = false;
    std::uint64_t used = 0;  // tick_ of the last draw
  };
  std::size_t capacity_;
  int attempts_;
  std::vector<Entry> entries_;
  std::size_t last_ = 0;
  GraphCounters counters_;
  bool off_ = false;
  bool overflow_said_ = false;
  std::uint64_t tick_ = 0;
  std::uint64_t healthy_ = 0;  // replays in a row without a refusal
  int capture_streak_ = 0;     // capture refusals in a row
  int launch_streak_ = 0;      // replay refusals since the last reset
  std::uint64_t direct_ = 0;   // direct launches since the graphs were turned off
  std::string notice_;
};

}  // namespace kirari::gpu
