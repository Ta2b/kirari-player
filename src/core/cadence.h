// Cadence accumulator: for a rational factor num/den, the output instants of each source pair (k, k+1) and
// their timestamps.
//
// The output lives on a uniform grid at num/den times the source rate: frame j sits at position j·den/num of
// the original source. An integer position is the source itself; a fractional position is interpolated at t =
// its fractional part. Everything counts in integers, in 1/num of a pair: the grid does not drift, even over
// hours.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>

#include "core/frame.h"
#include "core/profile.h"
#include "core/types.h"

namespace kirari::core {

// The instants of a pair at most: a film (23.976 fps) followed all the way on a display of 1,150 Hz. What the
// card holds decides long before (core/free_rate.h).
inline constexpr std::size_t kMaxInstantsPerPair = 48;

// The fraction in lowest terms, positive denominator.
Ratio reduced(Ratio ratio);

// A source as the accumulator sees it.
struct SourceStamp {
  SourceId id;
  std::optional<std::int64_t> pts_us;  // absent: invalid timestamp
  std::uint32_t epoch = 0;
};

// The source of a decoded frame; kNoPts becomes a missing timestamp there (known_pts).
inline SourceStamp stamp_of(const DecodedFrame& frame) {
  return {.id = frame.id, .pts_us = known_pts(frame.pts_us), .epoch = frame.epoch};
}

// An output instant, at position t of the (left, right) pair.
struct OutputInstant {
  Ratio t;                             // (0, 1], in unreduced 1/num; 1: the right source itself
  std::optional<std::int64_t> pts_us;  // missing only for an origin without timestamp
  bool is_source() const { return t.num == t.den; }
};

// What the received source does to the grid.
enum class GridEvent : std::uint8_t {
  Pair,              // the grid continues: instants between left and right
  Start,             // first source: grid origin
  NewEpoch,          // first source after a Flush, or from a newer epoch
  InvalidPts,        // missing timestamp, here or on the left: origin
  PtsNotIncreasing,  // timestamp that does not increase: origin
  Stale,             // source from a past epoch: dropped, nothing to emit
};

// The instants a received source emits. An origin emits the source alone (t = 1).
class CadenceStep {
 public:
  CadenceStep(GridEvent kind, SourceId from, SourceId to) : event(kind), left(from), right(to) {}

  GridEvent event;
  SourceId left;   // Pair only
  SourceId right;  // the received source

  std::span<const OutputInstant> instants() const { return {slots_.data(), count_}; }

 private:
  friend class CadenceAccumulator;
  friend class FreeGrid;
  // num <= kMaxInstantsPerPair·den bounds the loop of push() to as many calls.
  void add(const OutputInstant& instant) { slots_[count_++] = instant; }

  std::array<OutputInstant, kMaxInstantsPerPair> slots_{};
  std::size_t count_ = 0;
};

// Taken from vf_animejanai.c (rife_acc, rife_num, rife_den): see cadence.cpp.
class CadenceAccumulator {
 public:
  // Refuses a factor outside 1 < num/den <= kMaxInstantsPerPair or outside the bounds of its terms.
  static std::expected<CadenceAccumulator, Refusal> create(Ratio factor);

  Ratio factor() const { return {num_, den_}; }

  // Changes the factor without breaking the grid: the last emitted point stays where it is and the next one
  // falls a step of the new factor further (same phase in the pair, no rhythm jump and no pair without an
  // intermediate frame). For Auto mode, whose factor moves in small steps. Refuses like create().
  std::expected<void, Refusal> retarget(Ratio factor);

  // The next source, in presentation order.
  CadenceStep push(const SourceStamp& source);

  // Interpolation of the last pair failed: gpu emits its right source alone, and the grid restarts from it.
  void resync();

  // Seek or Plan change: the next source of `epoch` becomes the origin again. Refuses an epoch older than the
  // current one.
  std::expected<void, Refusal> flush(std::uint32_t epoch);

 private:
  CadenceAccumulator(std::int64_t num, std::int64_t den) : num_(num), den_(den), acc_(den) {}
  CadenceStep origin(const SourceStamp& source, GridEvent event);

  std::int64_t num_;
  std::int64_t den_;
  std::int64_t acc_;  // next grid point in the current pair, in 1/num: (0, den]
  std::optional<SourceStamp> left_;
  std::uint32_t epoch_ = 0;
  bool started_ = false;
};

}  // namespace kirari::core
