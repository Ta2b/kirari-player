// ArtCNN with its weights in the registers (artcnn_held.comp): the last layer, by one subgroup.
//
// Two rows of the last activation, at the four points of the rows, and two of its columns, x0 then x1. The
// five rows of taps are three, for the two rows that these end, and two, for the two rows before them: the
// `kind` of a sum. In a row, x0 + x1 z times the taps is a polynomial of six coefficients, one for each
// column from two before the pair to two after it: it is taken at 0, 1 and −1 by a lane, at infinity, ½ and
// −½ by another one, which make the even coefficients and the odd ones.
#ifndef KIRARI_ARTCNN_HELD_LAST_GLSL
#define KIRARI_ARTCNN_HELD_LAST_GLSL

bool odd;  // the lane has the odd coefficients

// --- Borders of the frame ---

// Sixteen channels at a point, by the weights at `from`.
f16vec2 last_border(uvec4 v[2], uint from) {
  f16vec2 sum = both(0.0);
  EACH(n, 8u) {
    const f16vec2 a = halves(v[n >> 2u][n & 3u]);
    const uvec4 w = weights.v[from + (n >> 1u)];
    sum = fma(a.yy, halves(w[2u * (n & 1u) + 1u]), fma(a.xx, halves(w[2u * (n & 1u)]), sum));
  }
  return sum;
}

// What they change in the sums of a step (artcnn_border.glsl). A column of the frame weighs in the output of
// the same column; a row, in that of the same row, which is made of two points, a half of it each.
struct Borders {
  bool special;            // the step has one
  uint row_kind, row_set;  // of the stage: the first row or the last one, and in which sums
};
void last_borders(inout f16vec2 sum[2][3], uvec4 p[2], uvec4 q[2], int x0, Borders of) {
  const uint own = lane & C - 1u;
  const uint side = x0 == 0 ? 1u : x0 + 1 == frame.width - 1 ? 2u : 0u;
  const bool of_p = (side == 1u) != odd;
  const f16vec2 up = both(odd ? -1.0 : 1.0), down = both(side == 1u ? 1.0 : -1.0);
  uvec4 at_side[2];
  TWO(i) at_side[i] = of_p ? p[i] : q[i];
  [[branch]] if (side != 0u) TWO(k) {
    const f16vec2 more = last_border(at_side, kLastSides + ((side - 1u) * C + own) * 8u + 4u * k);
    sum[k][1] += up * more;
    sum[k][2] += down * more;
  }
  [[branch]] if (of.row_kind != 0u && (lane & 1u) == 1u) {
    f16vec2 more[3];
    EACH(k, 3u) more[k] = both(0.0);
    const uint from = kLastRows + ((of.row_kind - 1u) * C + own) * 12u;
    EACH(n, 8u) {
      const f16vec2 a = halves(p[n >> 2u][n & 3u]), b = halves(q[n >> 2u][n & 3u]);
      f16vec2 z[3];
      z[0] = a;
      z[1] = fma(b, s_point, a);
      z[2] = fma(b, -s_point, a);
      EACH(k, 3u) {
        const uvec4 w = weights.v[from + 4u * k + (n >> 1u)];
        more[k] = fma(z[k].xx, halves(w[2u * (n & 1u)]), more[k]);
        more[k] = fma(z[k].yy, halves(w[2u * (n & 1u) + 1u]), more[k]);
      }
    }
    [[branch]] if (side != 0u) {
      const uint corner = ((of.row_kind - 1u) * 2u + side - 1u) * C + own;
      const f16vec2 less = last_border(at_side, kLastCorners + corner * 4u);
      more[1] += up * less;
      more[2] += down * less;
    }
    EACH(k, 3u) {
      if (of.row_set == 0u) sum[0][k] += more[k];
      else sum[1][k] += more[k];
    }
  }
}

// --- Products ---

// A half of the sixteen channels of a lane, of a pair of columns, at its three points: what they add to its
// sums.
void add_last(uvec4 p, uvec4 q, const uint first, inout f16vec2 sum[2][3]) {
  EACH(c, 4u) {
    const f16vec2 u = halves(p[c]), v = halves(q[c]);
    f16vec2 z[3];
    z[0] = u;
    z[1] = fma(v, s_point, u);
    z[2] = fma(v, -s_point, u);
    TWO(k) EACH(j, 3u) sum[k][j] = fma(z[j].xx, taps[(k * 3u + j) * 16u + 2u * (first + c)], sum[k][j]);
    TWO(k) EACH(j, 3u) sum[k][j] = fma(z[j].yy, taps[(k * 3u + j) * 16u + 2u * (first + c) + 1u], sum[k][j]);
  }
}

// --- Task ---

// The stage of the task: where the sums wait, or the skip, and what the borders change. Those of the row 2 ·
// stage + 2, whose skip the task of the first layer made two stages before, and of the next one.
uint number = 0u;  // of the stages of the group
uint skip_slot(uint row) {
  return pick(row == 0u, 2u + (number + 1u) % 3u, (number + 1u) & 1u);
}
uint special_steps(Place p, inout Borders of) {
  const int next_ = 2 * p.stage + 2, last_row = frame.height - 1;
  of.row_kind = next_ == 0 ? 1u : next_ == last_row || next_ - 1 == last_row ? 2u : 0u;
  of.row_set = next_ - 1 == last_row ? 0u : 1u;
  return of.row_kind != 0u ? ~0u : steps_with(p.strip, 3);
}

#if KIRARI_ARTCNN_CHANNELS == 16

// A turn multiplies for two pairs of columns, one for each half of the subgroup; two turns make a step. The
// inputs come by halves, each while the other one multiplies: they stay in the same registers. The tasks of
// the second wide layer put the sums together: they have less to multiply.
void last_task(uint steps) {
  const uint kind = lane & 1u, row = lane >> 1u & 1u, side = lane >> 2u & 1u, half_ = lane >> 4u;
  const uint point = pick(row == 0u, kind, 3u - kind);
  load_taps(kLastAt + kLastQuads * (lane & 15u), kLastQuads);
  odd = side == 1u;
  s_point = both(odd ? 2.0 : 1.0);
  // From a pair to the other, and from a slot to the other, the places change by the same bits.
  const uint other_pair = act_at(3u, 0u, 0u, 0u, 0u) ^ act_at(3u, 2u, 0u, 0u, 0u);
  const uint other_slot = 9u * kSlot ^ 10u * kSlot;
  uint p_at = act_at(3u, half_, side, point, 0u) ^ other_slot;
  uint q_at = act_at(3u, half_, 1u - side, point, 0u) ^ other_slot;
  uint put = lane + 3u * kPointsTurn;
  uvec4 a[2], b[2];
  TWO(k) a[k] = b[k] = uvec4(0u);
  uint step_ = kSteps - 1u, hot = 0u;
  Place p = place_at(-1);
  int x0 = 0;
  Borders of = Borders(false, 0u, 0u);
  f16vec2 n[2][3];
  TWO(k) EACH(j, 3u) n[k][j] = both(0.0);
  idle(kLastLag);
  // The loop begins with the end of a turn, and ends with what is rare: the code of every turn is in one
  // piece, for the small instruction cache of the card. The first turn is the second one of the step before
  // the first.
  uint i = 0u;
  [[dont_unroll]] while (true) {
    const bool second = (i & 1u) == 0u;
    const uint other = pick(second, other_pair, other_pair ^ other_slot);
    p_at ^= other;
    q_at ^= other;
    a[0] = acts[p_at];
    b[0] = acts[q_at];
    add_last(a[1], b[1], 4u, n);
    TWO(k) EACH(j, 3u) points[put + (3u * k + j) * 32u] = word(n[k][j]);
    put = pick(put >= 3u * kPointsTurn, lane, put + kPointsTurn);

    TWO(k) EACH(j, 3u) n[k][j] = both(0.0);
    a[1] = acts[p_at + 1u];
    b[1] = acts[q_at + 1u];
    add_last(a[0], b[0], 0u, n);
    x0 += 4;
    if (!second) step_ = pick(step_ == kSteps - 1u, 0u, step_ + 1u);
    if (second) barrier();
    const bool ends = ++i > 2u * steps + 1u, begins = step_ == 0u && !second;
    [[branch]] if ((hot >> step_ & 1u) != 0u || begins || ends) {
      if (ends) break;
      if (begins) {
        advance(p);
        x0 = left_of(p.strip) + int(2u * half_) - 3;
        hot = special_steps(p, of);
      }
      if ((hot >> step_ & 1u) != 0u) last_borders(n, a, b, x0, of);
    }
  }
  idle(kOutLag - kLastLag);
}

#else

// A turn makes a pair of columns, a half of the channels for each half of the subgroup; two turns make a
// step. The inputs come by halves, each while the other one multiplies: they stay in the same registers. The
// sums of the turn before go out: a half of the subgroup puts together those of the three rows of taps, the
// other one those of the two rows; then a lane out of two has a row, one that ends, or one that waits.
void last_task(uint steps) {
  const uint kind = lane & 1u, row = lane >> 1u & 1u, side = lane >> 2u & 1u, phase = lane >> 3u & 1u;
  const uint half_ = lane >> 4u;
  const uint point = pick(row == 0u, kind, 3u - kind);
  const bool inner = half_ == 0u, gives = kind == 1u;
  load_taps(kLastAt + kLastQuads * lane, kLastQuads);
  odd = side == 1u;
  s_row = both(row == 0u ? -1.0 : 1.0);
  s_point = both(odd ? 2.0 : 1.0);
  set_coefficients(odd);
  // From a pair to the other, and from a slot to the other, the places change by the same bits.
  const uint other_pair = act_at(3u, 0u, 0u, 0u, 0u) ^ act_at(3u, 2u, 0u, 0u, 0u);
  const uint other_slot = 9u * kSlot ^ 10u * kSlot;
  uint p_at = act_at(3u, half_, side, point, 0u) ^ other_slot;
  uint q_at = act_at(3u, half_, 1u - side, point, 0u) ^ other_slot;
  const uint done = kDoneAt + 4u * row + 2u * side + phase, waits_at = kWaitsAt + (lane >> 1u & 7u);
  uvec4 a[2], b[2];
  TWO(k) a[k] = b[k] = uvec4(0u);
  uint mid = 0u, last = 0u, last_before = 0u;  // of the pairs before
  uint step_ = kSteps - 1u, hot = 0u;
  uint turn_ = kPairs - 3u, skip_row = 0u;  // of the pair that goes away
  Place p = place_at(-1);
  int x0 = 0;
  Borders of = Borders(false, 0u, 0u);
  f16vec2 n[2][3], sum[3];
  TWO(k) EACH(j, 3u) n[k][j] = both(0.0);
  uint q[3], w[3], more = 0u;
  EACH(k, 3u) {
    sum[k] = both(0.0);
    q[k] = w[k] = 0u;
  }
  idle(kLastLag);
  // The loop begins with the end of a turn, and ends with what is rare: the code of every turn is in one
  // piece, for the small instruction cache of the card. The first turn is the second one of the step before
  // the first.
  uint i = 0u;
  [[dont_unroll]] while (true) {
    const bool second = (i & 1u) == 0u;
    const uint other = pick(second, other_pair, other_pair ^ other_slot);
    p_at ^= other;
    q_at ^= other;
    a[0] = acts[p_at];
    b[0] = acts[q_at];
    EACH(k, 3u) sum[k] = fma(halves(w[k]), s_row, sum[k] + halves(q[k]));
    uint first, next_mid, next_last;
    coefficients(sum, odd, first, next_mid, next_last);
    const f16vec2 made = halves(first) + halves(last_before) + halves(mid) + halves(more);
    mid = next_mid;
    last_before = last;
    last = next_last;
    // The pairs of a step go away at the same one: the block of the one that is two turns behind.
    const uint done_at = done + (i + 1u >> 1u & 1u) * kDoneSlot;
    if (gives) phases[pick(inner, done_at, waits_at + 8u * (turn_ >> 1u))][turn_ & 1u] = word(made);
    turn_ = pick(turn_ == kPairs - 1u, 0u, turn_ + 1u);
    add_last(a[1], b[1], 4u, n);

    // The sums of the turn go to the lanes that put them together, while the next one begins.
    uint got[3], kept[3];
    EACH(k, 3u) {
      got[k] = swapped(pick(inner, word(n[1][k]), word(n[0][k])), 16u);
      kept[k] = pick(inner, word(n[0][k]), word(n[1][k]));
    }
    TWO(k) EACH(j, 3u) n[k][j] = both(0.0);
    a[1] = acts[p_at + 1u];
    b[1] = acts[q_at + 1u];
    add_last(a[0], b[0], 0u, n);
    more = phases[pick(inner, waits_at + 8u * (turn_ >> 1u), skip_row + (turn_ >> 1u))][turn_ & 1u];
    EACH(k, 3u) {
      sum[k] = halves(kept[k]) + halves(got[k]);
      q[k] = swapped(word(sum[k]), 17u);
      w[k] = swapped(word(sum[k]), 2u);
    }
    x0 += 2;
    if (!second) step_ = pick(step_ == kSteps - 1u, 0u, step_ + 1u);
    if (second) barrier();
    const bool ends = ++i > 2u * steps + 2u, begins = step_ == 0u && !second;
    [[branch]] if ((hot >> step_ & 1u) != 0u || begins || ends) {
      if (ends) break;
      if (begins) {
        skip_row = (skip_slot(row) * 4u + 2u * side + phase) * kSkipRun;
        ++number;
        advance(p);
        x0 = left_of(p.strip) - 3;
        hot = special_steps(p, of);
      }
      if ((hot >> step_ & 1u) != 0u) last_borders(n, a, b, x0, of);
    }
  }
  idle(kOutLag - 1u - kLastLag);
}

#endif

#endif  // KIRARI_ARTCNN_HELD_LAST_GLSL
