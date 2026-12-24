// The passes of a launch shared between the SMs, without CUDA, for the kernels of GMFlow's transformer that
// keep one block per SM (docs/cuda-kernels.md).
//
// A pass sums over its steps, then finishes. The SMs share the steps of all the passes evenly: a pass may be
// cut between several of them, each sums over its steps, and the last one adds up what the others leave. An
// SM begins with what it leaves and ends with what it finishes, so that it only waits for SMs before it,
// which have been done for long.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

namespace kirari::gpu::cuda::gmflow {

inline constexpr int kWarps = 8;  // of a block

// Read by the kernels, as Part.
struct Block {
  int first = 0, last = 0;  // its parts, or their steps
  int gives = 0;            // it leaves the sums of its first part
  int take = 0, takes = 0;  // the SMs whose sums it adds to those of its last part
  int unused[3] = {};
};
struct Part {
  int pass = 0;
  int from = 0, to = 0;  // steps
  int unused = 0;
};
struct Shares {
  std::vector<Block> blocks;
  std::vector<Part> parts;
};

// What a pass costs besides its steps, in steps.
struct Costs {
  double finish = 0.;  // its end, and the start of the next one
  double cut = 0.;     // for each side of a cut
  int least = 1;       // the steps of a part, at least
};

// Where an SM starts: a pass, and one of its steps.
struct Mark {
  int pass = 0, step = 0;
  bool operator==(const Mark&) const = default;
};

// The SMs filled one after the other up to `most` steps: where each starts, then the end. Nothing if there
// are not enough of them.
inline std::optional<std::vector<Mark>> fill(const std::vector<int>& steps, const Costs& c, double most,
                                             int sms) {
  const auto passes = static_cast<int>(steps.size());
  std::vector<Mark> marks{{0, 0}};
  for (Mark at{}; at.pass < passes; marks.push_back(at)) {
    if (static_cast<int>(marks.size()) > sms) return std::nullopt;
    double left = most - (at.step > 0 ? c.cut : 0.);
    while (at.pass < passes) {
      const int rest = steps[static_cast<std::size_t>(at.pass)] - at.step;
      if (rest + c.finish > left) {
        const int some = std::min(static_cast<int>(std::floor(left - c.cut)), rest - c.least);
        if (some >= c.least) at.step += some;
        break;
      }
      left -= rest + c.finish;
      at = {at.pass + 1, 0};
    }
    if (at == marks.back()) return std::nullopt;  // not even one part
  }
  return marks;
}

// The marks with which the longest SM is the shortest.
inline std::vector<Mark> marks(const std::vector<int>& steps, const Costs& c, int sms) {
  double all = 0., longest = 0.;
  for (const int n : steps) {
    all += n + c.finish;
    longest = std::max(longest, n + c.finish);
  }
  double low = all / sms, high = low + longest + 2. * c.cut + c.least;
  std::optional<std::vector<Mark>> best = fill(steps, c, high, sms);
  for (; !best; best = fill(steps, c, high, sms)) high *= 1.5;
  for (int i = 0; i < 12; ++i) {
    const double middle = (low + high) / 2.;
    if (std::optional<std::vector<Mark>> found = fill(steps, c, middle, sms)) {
      best = std::move(found);
      high = middle;
    } else {
      low = middle;
    }
  }
  return *best;
}

// The passes, of so many steps each, over sms SMs at most.
inline Shares share(const std::vector<int>& steps, const Costs& c, int sms) {
  const std::vector<Mark> at = marks(steps, c, sms);
  Shares out;
  for (std::size_t sm = 0; sm + 1 < at.size(); ++sm) {
    Block block{.first = static_cast<int>(out.parts.size())};
    const Mark from = at[sm], to = at[sm + 1];
    if (to.step > 0) {
      block.gives = 1;
      out.parts.push_back({to.pass, from.pass == to.pass ? from.step : 0, to.step});
    }
    for (int pass = from.pass + (from.step > 0 ? 1 : 0); pass < to.pass; ++pass)
      out.parts.push_back({pass, 0, steps[static_cast<std::size_t>(pass)]});
    if (from.step > 0 && from.pass < to.pass) {
      std::size_t first = sm - 1;  // the one that has the first steps of the pass
      while (at[first].pass == from.pass && at[first].step > 0) --first;
      block.take = static_cast<int>(first);
      block.takes = static_cast<int>(sm - first);
      out.parts.push_back({from.pass, from.step, steps[static_cast<std::size_t>(from.pass)]});
    }
    block.last = static_cast<int>(out.parts.size());
    out.blocks.push_back(block);
  }
  return out;
}

}  // namespace kirari::gpu::cuda::gmflow
