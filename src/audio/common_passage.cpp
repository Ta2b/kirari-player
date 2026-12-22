// Longest passage common to two fingerprints (common_passage.h): O(na × nb) 32-bit comparisons, under half a
// second for two times six minutes.
#include "audio/common_passage.h"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <vector>

namespace kirari::audio {
namespace {

constexpr int kWindow = 31;  // frames: one second
constexpr float kSilenceDb = -45.0F;
constexpr int kSnapFrames = 31;  // silence looked for at most one second from the edge

struct Run {
  long start = 0;  // in frames of a
  long length = 0;
  long shift = 0;  // index in b = index in a - shift
};

// The bits that differ between frame ia of a and frame ib of b; all of them when one is silent: digital
// silence gives the same fingerprint everywhere.
int frame_error(const Fingerprint& a, long ia, const Fingerprint& b, long ib) {
  const auto i = static_cast<std::size_t>(ia);
  const auto j = static_cast<std::size_t>(ib);
  if (a.loudness[i] < kSilenceDb || b.loudness[j] < kSilenceDb) return 32;
  return std::popcount(a.bits[i] ^ b.bits[j]);
}

// The longest passage for one shift: the frames of a from from to to (excluded) facing b.
Run best_run_at(const Fingerprint& a, const Fingerprint& b, long shift, long from, long to, int budget) {
  Run best{.shift = shift};
  const long count = to - from;
  if (count < kWindow) return best;
  std::vector<int> errors(static_cast<std::size_t>(count));
  for (long i = 0; i < count; ++i)
    errors[static_cast<std::size_t>(i)] = frame_error(a, from + i, b, from + i - shift);
  int sum = 0;
  for (long i = 0; i < kWindow; ++i) sum += errors[static_cast<std::size_t>(i)];
  long run_start = -1;
  for (long w = 0; w + kWindow <= count; ++w) {
    if (w > 0)
      sum += errors[static_cast<std::size_t>(w + kWindow - 1)] - errors[static_cast<std::size_t>(w - 1)];
    const bool same = sum <= budget;
    if (same && run_start < 0) run_start = w;
    if ((!same || w + kWindow == count) && run_start >= 0) {
      const long end = same ? w + kWindow : w - 1 + kWindow;
      if (end - run_start > best.length)
        best = Run{.start = from + run_start, .length = end - run_start, .shift = shift};
      run_start = -1;
    }
  }
  return best;
}

// The sliding second overflows the passage by at most one window on each side: the edges move back to the
// first and last truly similar frames.
Run trim_edges(const Fingerprint& a, const Fingerprint& b, Run run, double max_bits) {
  const auto error = [&](long i) { return frame_error(a, i, b, i - run.shift); };
  long start = run.start;
  long end = run.start + run.length;
  const long first_limit = std::min(end, run.start + kWindow);
  while (start < first_limit && error(start) > max_bits) ++start;
  const long last_limit = std::max(start, end - kWindow);
  while (end > last_limit && error(end - 1) > max_bits) --end;
  return Run{.start = start, .length = end - start, .shift = run.shift};
}

// The edge in frames, moved to the quietest frame within kSnapFrames and [from, to] if it is under
// kSilenceDb.
long snap_to_silence(const Fingerprint& print, long edge, long from, long to) {
  const long lo = std::max(from, edge - kSnapFrames);
  const long hi = std::min({static_cast<long>(print.loudness.size()) - 1, to, edge + kSnapFrames});
  long quietest = edge;
  // The threshold to start with: a retained frame, even the edge itself, only yields to a quieter one.
  float level = kSilenceDb;
  for (long i = lo; i <= hi; ++i) {
    const float db = print.loudness[static_cast<std::size_t>(i)];
    if (db < level) {
      quietest = i;
      level = db;
    }
  }
  return quietest;
}

}  // namespace

std::optional<Passage> longest_common_passage(const Fingerprint& a, const Fingerprint& b,
                                              const PassageSpec& spec, const std::stop_token& stop) {
  const long na = static_cast<long>(a.bits.size());
  const long nb = static_cast<long>(b.bits.size());
  if (na < kWindow || nb < kWindow || a.loudness.size() != a.bits.size() ||
      b.loudness.size() != b.bits.size())
    return std::nullopt;
  const int budget = static_cast<int>(spec.max_bits * kWindow);
  Run best;
  for (long shift = -(nb - kWindow); shift <= na - kWindow; ++shift) {
    if (stop.stop_requested()) return std::nullopt;
    const long from = std::max(0L, shift);
    const long to = std::min(na, nb + shift);
    if (to - from <= best.length) continue;  // too short to beat the best
    const Run run = best_run_at(a, b, shift, from, to, budget);
    if (run.length > best.length) best = run;
  }
  if (best.length > 0) best = trim_edges(a, b, best, spec.max_bits);
  const double length_s = static_cast<double>(best.length) * kFingerprintFrameS;
  if (length_s < spec.min_s || length_s > spec.max_s) return std::nullopt;
  // The part of `a` that `b` has too: an edge outside it would fall before the start or after the end of `b`.
  const long from = std::max(0L, best.shift);
  const long to = std::min(na, nb + best.shift);
  const long a_start = snap_to_silence(a, best.start, from, to);
  const long a_end = snap_to_silence(a, best.start + best.length, from, to);
  const auto seconds = [](long frame) { return static_cast<double>(frame) * kFingerprintFrameS; };
  return Passage{.a_start = seconds(a_start),
                 .a_end = seconds(a_end),
                 .b_start = seconds(a_start - best.shift),
                 .b_end = seconds(a_end - best.shift)};
}

}  // namespace kirari::audio
