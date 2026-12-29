// Which rows of a tensor each SM of an RTX 20 computes (kernels/conv/across_layer.cuh, nets/span/turing.cu):
// one block of threads per SM, in strips of 32 pixels, from the top to the bottom. For the layers around
// SPAN's blocks, a row here is one of tiles.
//
// Two neighbouring strips read each other's border. When the SMs that compute them go down side by side, the
// L2 still holds these lines; otherwise the memory, which is what limits these cards, sends them twice. So
// the rows from 0 to `top` of every strip are cut in `parts`, an SM each, and the SMs that remain share the
// rows below: whole pieces of strips, side by side again, when their numbers allow it; otherwise one strip
// after the other. C++20: read by nvcc too.
#pragma once

#include <algorithm>

namespace kirari::gpu::cuda::strips {

struct Shares {
  int strips = 0, rows = 0, sms = 1;
  int parts = 0, top = 0;
  int step = 1;  // from a strip of a run to its next one
};
// The rows of an SM: `left` of them from the row `first` of a strip, then from the row `top` of its next one.
struct Run {
  int strip = 0, first = 0, left = 0;
};

constexpr Run run_of(const Shares& s, int sm) {
  const int alone = s.parts * s.strips;
  if (sm < alone) {
    const int part = sm / s.strips, first = part * s.top / s.parts;
    return {sm % s.strips, first, (part + 1) * s.top / s.parts - first};
  }
  const int rows = s.rows - s.top;
  if (rows == 0) return {};
  const int all = s.strips * rows, others = s.sms - alone;
  if (s.step > 1) return {sm - alone, s.top, all / others};
  const int from = (sm - alone) * all / others, end = (sm - alone + 1) * all / others;
  return {from / rows, s.top + from % rows, end - from};
}

// The row i of a run.
struct Place {
  int strip, row;
};
constexpr Place place_of(const Shares& s, const Run& run, int i) {
  const int below = i - std::min(s.rows - run.first, run.left);
  if (below < 0) return {run.strip, run.first + i};
  const int each = s.rows - s.top;
  return {run.strip + (1 + below / each) * s.step, s.top + below % each};
}

// The tiles of a run, `high` rows each: a piece of a strip takes `around` rows more, above it and below it.
constexpr int tiles_of(const Shares& s, const Run& run, int high, int around = 2) {
  const auto of = [=](int rows) { return rows == 0 ? 0 : (rows + around + high - 1) / high; };
  const int head = std::min(s.rows - run.first, run.left), rest = run.left - head;
  if (rest == 0) return of(head);
  const int each = s.rows - s.top;
  return of(head) + rest / each * of(each) + of(rest % each);
}
constexpr int longest(const Shares& s, int high, int around) {
  int most = 0;
  for (int sm = 0; sm < s.sms; ++sm) most = std::max(most, tiles_of(s, run_of(s, sm), high, around));
  return most;
}

// Side by side, unless one strip after the other takes 2 % fewer tiles.
constexpr Shares share_out(int strips, int rows, int sms, int high, int around = 2) {
  const Shares after{.strips = strips, .rows = rows, .sms = sms};
  Shares best = after;
  int least = longest(after, high, around) * 51 / 50 + 1;
  for (int parts = sms / strips; parts > 0 && parts >= sms / strips - 1; --parts) {
    Shares s = after;
    s.parts = parts;
    s.top = parts * strips == sms ? rows : parts * strips * rows / sms;
    if (const int others = sms - parts * strips; others > 0 && strips % others == 0) s.step = others;
    if (const int most = longest(s, high, around); most < least) {
      least = most;
      best = s;
    }
  }
  return best;
}

}  // namespace kirari::gpu::cuda::strips
