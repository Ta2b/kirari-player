// ArtCNN with its weights in the registers (artcnn_held.comp): a wide layer, by two subgroups.
//
// Two rows of two pairs of columns, by Winograd F(2,3) in both directions: sixteen points, one for each lane
// of a pair. A lane has the sums of sixteen channels at its point, in an order such that what it gives to
// another lane is what that one adds.
#ifndef KIRARI_ARTCNN_HELD_WIDE_GLSL
#define KIRARI_ARTCNN_HELD_WIDE_GLSL

// The point of a lane: the signs that its values take in the transforms of what comes in, of the columns that
// go out, of their rows, and of the points of the next layer; whether it is between the two outer ones.
f16vec2 s_input, s_first, s_second, s_row, s_point;
bool middle_column, middle_row;
uint is_lower;  // of the two rows that a layer gives

void set_point(uint of_columns, bool in_middle_row) {
  const uint h = of_columns;
  s_input = both(h == 1u ? 1.0 : -1.0);
  s_first = both(h < 2u ? -1.0 : 1.0);
  s_second = both(h < 2u ? 1.0 : -1.0);
  s_row = both(is_lower == 0u ? -1.0 : 1.0);
  s_point = both(is_lower == 0u ? 1.0 : -1.0);
  middle_column = h == 1u || h == 2u;
  middle_row = in_middle_row;
}

// Two of the sixteen channels that come in at the point of a lane: what they add to its sums.
void add_input(f16vec2 v, const uint i, inout f16vec2 s[8]) {
  EACH(k, 8u) s[k] = fma(v.xx, taps[16u * i + k], s[k]);
  EACH(k, 8u) s[k] = fma(v.yy, taps[16u * i + 8u + k], s[k]);
}
f16vec2 input_of(uint one, uint two) {
  return fma(halves(two), s_input, halves(one));
}

#if KIRARI_ARTCNN_CHANNELS == 16

void wide_task(uint layer, uint twin, uint steps) {
  const uint h = lane & 3u, order = lane & 7u, row = lane >> 3u & 1u, pair = 2u * twin + (lane >> 4u);
  const uint point = pick(row == 0u, order >> 2u, 3u - (order >> 2u)), column = h >> 1u;
  load_taps(kWideQuads * (kWideLanes * layer + (lane & 15u)), kWideQuads);
  is_lower = row;
  set_point(h, (order & 4u) != 0u);

  const uint one_at = act_at(layer, (pair + 3u) & 3u, pick(h == 0u, 0u, 1u), point, 0u);
  const uint two_at = act_at(layer, pair, pick(h == 3u, 1u, 0u), point, 0u);
  uint edge_at[2], middle_at[2];
  TWO(c) {
    edge_at[c] = act_at(layer + 1u, pair, column ^ c, 3u * row, order >> 2u);
    middle_at[c] = act_at(layer + 1u, pair, column ^ c, 1u + row, order >> 2u);
  }
  const uint lag = kWideLag[layer];
  // The slots of the block that is asked for, and of the two before.
  uint now = 0u, last = 2u * kSlot, before_slot = kSlot;
  // Two steps before the first one, whose sums are zero, and its stage.
  Place p = place_at(-1);
  uint step_ = kSteps - 2u;
  const uint before = (layer * kPairs + pair) * 16u + 8u * row + order;
  uint before_at = before + 64u * step_, limit = 0u;
  int x[2];
  TWO(c) x[c] = 0;
  // The inputs of a block, asked for at the step before the one that multiplies them; its sums go out at the
  // step after.
  uvec4 one0 = uvec4(0u), two0 = uvec4(0u), one1 = uvec4(0u), two1 = uvec4(0u);
  uvec2 was = uvec2(0u);
  f16vec2 s[8];
  EACH(k, 8u) s[k] = both(0.0);
  const bool sums = layer == 1u;
  Sums g;
  set_sums(twin, g);
  idle(lag + 1u);
  [[dont_unroll]] for (uint i = 0u; i < steps + kOutLag - lag; ++i) {
    [[branch]] if (sums) sums_out(g, twin, (i & 1u) == (kSumsLag - kWideLag[1] + 1u & 1u));
    // The sums of the block before go back to rows and columns, take the activation and go to the points of
    // the next layer, while the inputs of this block multiply.
    uint t[4], q[4], got[4];
    EACH(j, 4u) got[j] = swapped(word(s[2u * j + 1u]), 1u);
    f16vec2 n[8], v[8];
    EACH(j, 4u) {
      v[j] = input_of(one0[j], two0[j]);
      v[4u + j] = input_of(one1[j], two1[j]);
    }
    EACH(k, 8u) n[k] = taps[128u + k];
    add_input(v[0], 0u, n);
    EACH(j, 4u) {
      const uint own = word(s[2u * j]);
      t[j] = word(halves(own) + halves(got[j]));
      q[j] = pick(middle_column, own, got[j]);
    }
    uint gt[2], gq[2];
    TWO(j) {
      gt[j] = swapped(t[2u * j + 1u], 2u);
      gq[j] = swapped(q[2u * j + 1u], 2u);
    }
    const uint one = one_at + pick(pair == 0u, last, now), two = two_at + now;
    one0 = acts[one];
    two0 = acts[two];
    add_input(v[1], 1u, n);
    uint a[2], b[2];
    TWO(j) {
      a[j] = word(fma(halves(gq[j]), s_first, halves(t[2u * j])));
      b[j] = word(fma(halves(q[2u * j]), s_second, halves(gt[j])));
    }
    const uint ga = swapped(a[1], 4u), gb = swapped(b[1], 4u);
    one1 = acts[one + 1u];
    two1 = acts[two + 1u];
    add_input(v[2], 2u, n);
    uint total[2], inner[2], other[2], row_[2], sent[2];
    total[0] = word(halves(a[0]) + halves(ga));
    total[1] = word(halves(b[0]) + halves(gb));
    inner[0] = pick(middle_row, a[0], ga);
    inner[1] = pick(middle_row, b[0], gb);
    TWO(c) other[c] = swapped(inner[c], 8u);
    add_input(v[3], 3u, n);
    TWO(c) {
      const f16vec2 v = fma(halves(other[c]), s_row, halves(total[c]));
      row_[c] = pick(uint(x[c]) < limit, word(v + abs(v)), 0u);
      sent[c] = pick(is_lower != 0u, was[c], row_[c]);
      other[c] = swapped(sent[c], 8u);
    }
    add_input(v[4], 4u, n);
    wide_rows[before_at] = uvec2(row_[0], row_[1]);
    const uint put = pick(layer == 2u, (i & 1u) * kSlot, before_slot);  // the last layer has two slots
    TWO(c) {
      acts[edge_at[c] + put][lane & 3u] = word(halves(was[c]) - halves(row_[c]));
      acts[middle_at[c] + put][lane & 3u] = word(fma(halves(other[c]), s_point, halves(sent[c])));
    }
    before_at += 64u;
    TWO(c) x[c] += 8;
    // Here, and not at the end: the compiler of the card puts nothing beside the bookkeeping that follows a
    // branch but what the source has there.
    [[branch]] if (++step_ == kSteps) {
      step_ = 0u;
      before_at = before;
      advance(p);
      const int y = 2 * p.stage + 4 - int(layer) + int(row);
      limit = outside(y) ? 0u : uint(frame.width);
      TWO(c) x[c] = left_of(p.strip) + int(2u * pair + (column ^ c)) - 1 - int(layer);
    }
    was = wide_rows[before_at];
    before_slot = last;
    last = now;
    now = next_slot(now);
    add_input(v[5], 5u, n);
    add_input(v[6], 6u, n);
    add_input(v[7], 7u, n);
    EACH(k, 8u) s[k] = n[k];
    barrier();
  }
}

#else

// A lane multiplies a half of the channels that come in by a half of those that go out, for a pair of
// columns: a turn; two turns make a step. The inputs of a turn are asked for at the turn before; its sums go
// out at the turn after: the lanes that have the two halves of what comes in put them together first, then a
// lane keeps a column.
void wide_task(uint layer, uint twin, uint steps) {
  const uint h = lane & 3u, upper = lane >> 2u & 1u, row = lane >> 3u & 1u, half_ = lane >> 4u;
  const uint point = pick(row == 0u, upper, 3u - upper), column = h >> 1u ^ upper;
  load_taps(kWideQuads * (kWideLanes * layer + 32u * twin + lane), kWideQuads);
  is_lower = row;
  set_point(h, upper != 0u);

  // The other pair of a step is a bit away.
  const uint other_pair = act_at(0u, 0u, 0u, 0u, 0u) ^ act_at(0u, 2u, 0u, 0u, 0u);
  uint one_at = act_at(layer, 2u + half_, pick(h == 0u, 0u, 1u), point, 0u);
  uint two_at = act_at(layer, half_, pick(h == 3u, 1u, 0u), point, 0u);
  uint edge_at = act_at(layer + 1u, twin, column, 3u * row, half_);
  uint middle_at = act_at(layer + 1u, twin, column, 1u + row, half_);
  const uint lag = kWideLag[layer];
  uint now = 0u, last = 2u * kSlot;  // the slots of the step that is asked for, and of the one before
  // Two turns before the first one, whose sums are zero, and its stage.
  Place p = place_at(-1);
  uint turn_ = kPairs - 2u;
  const uint before = layer * kPairs * 64u + 32u * twin + lane;
  uint before_at = before + 64u * turn_, limit = 0u;
  int x = 0;
  uvec4 one0 = uvec4(0u), two0 = uvec4(0u), one1 = uvec4(0u), two1 = uvec4(0u);
  uint was = 0u;
  f16vec2 s[8];
  EACH(k, 8u) s[k] = both(0.0);
  idle(lag + 1u);
  [[dont_unroll]] for (uint i = 0u; i < 2u * steps + 2u; ++i) {
    const bool second = (i & 1u) != 0u;
    f16vec2 r[4], n[8], v[8];
    EACH(j, 4u) r[j] = halves(swapped(word(s[4u + j]), 16u));
    EACH(j, 4u) {
      v[j] = input_of(one0[j], two0[j]);
      v[4u + j] = input_of(one1[j], two1[j]);
    }
    EACH(k, 8u) n[k] = taps[128u + k];
    add_input(v[0], 0u, n);
    EACH(j, 4u) r[j] += s[j];
    uint t[2], q[2];
    TWO(j) {
      const uint own = word(r[2u * j]), got = swapped(word(r[2u * j + 1u]), 1u);
      t[j] = word(halves(own) + halves(got));
      q[j] = pick(middle_column, own, got);
    }
    add_input(v[1], 1u, n);
    const uint gt = swapped(t[1], 2u), gq = swapped(q[1], 2u);
    const uint one = one_at + pick(second, now, last), two = two_at + now;
    one0 = acts[one];
    two0 = acts[two];
    const uint a = word(fma(halves(gq), s_first, halves(t[0])));
    const uint b = word(fma(halves(q[0]), s_second, halves(gt)));
    add_input(v[2], 2u, n);
    const uint own = pick(middle_row, b, a), got = swapped(pick(middle_row, a, b), 4u);
    const uint inner = swapped(pick(middle_row, own, got), 8u);
    one1 = acts[one + 1u];
    two1 = acts[two + 1u];
    add_input(v[3], 3u, n);
    const f16vec2 made = fma(halves(inner), s_row, halves(own) + halves(got));
    const uint row_ = pick(uint(x) < limit, word(made + abs(made)), 0u);
    const uint sent = pick(is_lower != 0u, was, row_), other = swapped(sent, 8u);
    add_input(v[4], 4u, n);
    wide_rows[before_at] = row_;
    // The last layer has two slots.
    const uint put = pick(layer == 2u, (i >> 1u & 1u ^ 1u) * kSlot, last);
    acts[edge_at + put][lane & 3u] = word(halves(was) - halves(row_));
    acts[middle_at + put][lane & 3u] = word(fma(halves(other), s_point, halves(sent)));
    before_at += 64u;
    x += 2;
    // Here, and not at the end: the compiler of the card puts nothing beside the bookkeeping that follows a
    // branch but what the source has there.
    [[branch]] if (++turn_ == kPairs) {
      turn_ = 0u;
      before_at = before;
      advance(p);
      limit = outside(2 * p.stage + 4 - int(layer) + int(row)) ? 0u : uint(frame.width);
      x = left_of(p.strip) + int(column) - 1 - int(layer);
    }
    was = wide_rows[before_at];
    last = pick(second, now, last);
    now = pick(second, next_slot(now), now);
    one_at ^= other_pair;
    two_at ^= other_pair;
    edge_at ^= other_pair;
    middle_at ^= other_pair;
    add_input(v[5], 5u, n);
    add_input(v[6], 6u, n);
    add_input(v[7], 7u, n);
    EACH(k, 8u) s[k] = n[k];
    if (second) barrier();
  }
  idle(kOutLag - 1u - lag);
}

#endif

#endif  // KIRARI_ARTCNN_HELD_WIDE_GLSL
