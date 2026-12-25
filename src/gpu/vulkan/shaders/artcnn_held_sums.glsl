// ArtCNN with its weights in the registers (artcnn_held.comp): the sums of the last layer
// (artcnn_held_last.glsl), put together.
//
// From its three points of a row, and those of another lane, a lane makes the even coefficients or the odd
// ones. They are for three pairs of columns that follow each other, the first one for the first of them.
#ifndef KIRARI_ARTCNN_HELD_SUMS_GLSL
#define KIRARI_ARTCNN_HELD_SUMS_GLSL

// What the points of the lane, and those of the other one, weigh in two of its coefficients.
f16vec2 own_u, own_v, got_v, end_u, end_v;
void set_coefficients(bool odd) {
  own_u = both(odd ? 0.5 : 1.0);
  own_v = both(odd ? -0.5 : -0.25);
  got_v = both(odd ? 0.25 : 1.0);
  end_u = both(odd ? -1.25 : 4.0);
  end_v = both(odd ? 0.25 : -5.0);
}
void coefficients(f16vec2 sum[3], bool odd, out uint first, out uint mid, out uint last) {
  const f16vec2 own = sum[2] + sum[1], across = halves(swapped(word(sum[2] - sum[1]), 4u));
  const uint u = word(fma(sum[0], end_u, fma(own, own_u, -across)));
  const uint v = word(fma(sum[0], end_v, fma(across, got_v, own * own_v))), end_ = word(sum[0]);
  first = pick(odd, v, end_);
  mid = pick(odd, u, v);
  last = pick(odd, end_, u);
}

#if KIRARI_ARTCNN_CHANNELS == 16

// With 16 channels this is for the two subgroups of the second wide layer: they have less to do than the one
// that multiplies. A lane has a row of a phase, and a pair of columns among four: the last two of the step
// before, then the first two. The rows that end leave (`inner`), the two others wait for the next stage.
struct Sums {
  // In points, but for the turn: the sums of the lane, of the other rows of taps, of the other row.
  uint own_at, got_at, row_at;
  uint before;                  // the lane of the pair before
  uint turn;                    // in the stage: two pairs
  uint skip_at, skip_end;       // the rows of the skip, one after the other
  uint done_at, slot;           // of those that leave
  uint mid, last;               // what waits for the pairs that follow
};
f16vec2 row_sign;
void set_sums(uint phase, out Sums g) {
  const uint kind = lane & 1u, row = lane >> 1u & 1u, side = lane >> 2u & 1u, pair = lane >> 3u;
  const bool inner = kind == 1u;
  row_sign = both(row == 0u ? -1.0 : 1.0);
  set_coefficients(side == 1u);
  g.own_at = (pair >> 1u) * kPointsTurn + (pair & 1u) * 16u + 8u * phase + (lane & 7u);
  g.got_at = 96u + (g.own_at ^ 1u);
  g.row_at = pick(inner, g.own_at ^ 2u, 96u + (g.own_at ^ 3u));
  g.before = lane + 24u & 31u;
  // The stage before the first one: its last steps, those that the loop of the task makes before it.
  g.turn = 2u * kPairs / 4u - 2u * (kSumsLag - kWideLag[1]) - uint(pair < 2u);
  g.skip_at = (pick(row == 0u, 2u, 0u) * 4u + 2u * side + phase) * kSkipRun;
  g.skip_end = pick(row == 0u, 5u, 2u) * 4u * kSkipRun;
  g.done_at = kDoneAt + 8u * row + 4u * side + 2u * phase + uint(pair < 2u);
  g.slot = pick(pair < 2u, 2u, 0u) * kDoneSlot;
  g.mid = g.last = 0u;
}
void sums_out(inout Sums g, uint phase, bool second_turns) {
  const uint kind = lane & 1u, side = lane >> 2u & 1u, pair = lane >> 3u;
  const bool odd = side == 1u, inner = kind == 1u;
  const uint turns = pick(second_turns, 2u * kPointsTurn, 0u);
  const uint wait_at = kWaitsAt + (lane >> 1u & 3u) + 4u * phase + 8u * g.turn;
  f16vec2 sum[3];
  EACH(k, 3u) {
    const f16vec2 own = halves(points[turns + g.own_at + 32u * k]);
    const f16vec2 got = halves(points[turns + g.got_at + 32u * k]);
    sum[k] = fma(halves(points[turns + g.row_at + 32u * k]), row_sign, own + got);
  }
  const f16vec2 more = halves(phases[pick(inner, wait_at, g.skip_at + g.turn)][pair & 1u]);
  uint first, mid, last;
  coefficients(sum, odd, first, mid, last);
  const uint of_before = subgroupShuffle(pick(pair == 3u, g.mid, mid), g.before);
  const uint of_two_before = swapped(pick(pair >= 2u, g.last, last), 16u);
  const f16vec2 made = halves(first) + halves(of_before) + halves(of_two_before) + more;
  phases[pick(inner, g.done_at + g.slot, wait_at)][pair & 1u] = word(made);
  g.mid = mid;
  g.last = last;
  g.slot = pick(g.slot == 2u * kDoneSlot, 0u, g.slot + kDoneSlot);
  g.turn += 2u;
  const bool ends = g.turn >= kPairs / 2u;
  const uint next_ = g.skip_at + 4u * kSkipRun, ring = pick((lane & 2u) == 0u, 3u, 2u) * 4u * kSkipRun;
  g.turn = pick(ends, g.turn - kPairs / 2u, g.turn);
  g.skip_at = pick(ends, pick(next_ >= g.skip_end, next_ - ring, next_), g.skip_at);
}

#endif

#endif  // KIRARI_ARTCNN_HELD_SUMS_GLSL
