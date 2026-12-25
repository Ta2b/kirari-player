// ArtCNN with its weights in the registers (artcnn_held.comp): both ends, by one subgroup. The frame comes
// in, the first layer and the skip multiply its luma, the enlarged frame goes out. The network has made its
// luma; its colours are those of the frame, enlarged by bilinear interpolation, as the exported network does.
#ifndef KIRARI_ARTCNN_HELD_ENDS_GLSL
#define KIRARI_ARTCNN_HELD_ENDS_GLSL

layout(std430, binding = 0) readonly buffer Source { uint v[]; } source;       // [3][height][width / 2]
layout(std430, binding = 1) writeonly buffer Enlarged { uint v[]; } enlarged;  // [3][2 height][width]

// --- First layer and skip ---

// Five rows of five columns around a pixel, five products each: eight channels, and two phases of the skip.
// The weights of the first four words are halved.
struct Window {
  uint at, beyond;  // of its first row in lumas: its first pair of columns, and the pair of the fifth one
  uint shift;       // of the fifth column in its word
};
struct Lights {
  f16vec2 left[5];
  f16vec2 right[5];
  f16vec2 beyond[5];
};
void load_window(Window w, out Lights v) {
  EACH(r, 5u) {
    v.left[r] = halves(lumas[w.at + r * kLumaRun]);
    v.right[r] = halves(lumas[w.at + r * kLumaRun + 1u]);
    v.beyond[r] = halves(lumas[w.beyond + r * kLumaRun] >> w.shift);
  }
}
void window_products(Lights v, const uint r, inout f16vec2 s[5]) {
  EACH(k, 5u) s[k] = fma(v.beyond[r].xx, taps[25u * r + 20u + k], s[k]);
  EACH(k, 5u) s[k] = fma(v.right[r].yy, taps[25u * r + 15u + k], s[k]);
  EACH(k, 5u) s[k] = fma(v.left[r].xx, taps[25u * r + k], s[k]);
  EACH(k, 5u) s[k] = fma(v.right[r].xx, taps[25u * r + 10u + k], s[k]);
  EACH(k, 5u) s[k] = fma(v.left[r].yy, taps[25u * r + 5u + k], s[k]);
}
// What the borders of the frame change there (artcnn_border.glsl), for the pixel (x, y): five pixels of the
// same row, or of the same column, and a one. `own`: the weights of the lane.
void window_borders(Window w, uint own, int x, int y, inout f16vec2 s[5]) {
  const uint on_row = y == 0 ? 1u : y == frame.height - 1 ? 2u : 0u;
  const uint on_column = x == 0 ? 1u : x == frame.width - 1 ? 2u : 0u;
  f16vec2 along[5], down[5];
  const f16vec2 a = halves(lumas[w.at + 2u * kLumaRun]), b = halves(lumas[w.at + 2u * kLumaRun + 1u]);
  along[0] = a.xx;
  along[1] = a.yy;
  along[2] = b.xx;
  along[3] = b.yy;
  along[4] = halves(lumas[w.beyond + 2u * kLumaRun] >> w.shift).xx;
  EACH(r, 5u) down[r] = halves(lumas[w.at + r * kLumaRun + (w.shift == 0u ? 1u : 0u)] >> w.shift).xx;
  EACH(which, 3u) {
    const uint r = which == 1u ? 0u : on_row, c = which == 0u ? 0u : on_column;
    [[branch]] if (which == 0u ? r != 0u : which == 1u ? c != 0u : r != 0u && c != 0u) {
      const uint from = kEndBorders + ((3u * r + c - 1u) * kEndLanes + own) * 8u;
      EACH(n, 6u) {
        const f16vec2 v = n == 5u ? both(1.0) : which == 0u ? along[n] : down[n];
        EACH(k, 5u) {
          const uvec4 q = weights.v[from + (5u * n + k >> 2u)];
          s[k] = fma(v, halves(q[5u * n + k & 3u]), s[k]);
        }
      }
    }
  }
}

const uint kFirstStarts = 2u;  // steps after what comes in

// Where the first layer and the skip of a lane are, and go: a row, a half of the channels or a phase of the
// rows (`part`), a column of a pair, a pair of a step. With 32 channels, the lanes of the other half of them
// have nothing of the skip nor of the image.
uint row, part, column, pair, quarter, own_weights;
bool gives;
struct First {
  Window window;
  uint before_at;  // in first_rows
  int x, y;
  uint limit;  // the pixels of the row that are in the frame
  uint hot;    // the steps of the stage that have a border, a bit each
};
void set_first_lane() {
  row = lane & 1u;
  part = lane >> 1u & 1u;
  column = lane >> 2u & 1u;
#if KIRARI_ARTCNN_CHANNELS == 16
  pair = quarter = lane >> 3u;
  own_weights = 2u * part + column;
  gives = true;
#else
  pair = lane >> 3u & 1u;
  quarter = 2u * pair + (lane >> 4u);
  own_weights = 4u * (lane >> 4u) + 2u * part + column;
  gives = lane < 16u;
#endif
}
uint first_row_at() {
  return quarter * 8u + 4u * row + 2u * column + part;
}
// The skip is that of a pixel three columns before: the one of the last layer.
uint skip_pair() {
  return pick(column == 0u, 2u, 3u) + pair;
}
// Where the skip goes: it waits for `kSkipLate` steps, until its place is free. A stage has its own rows, two
// in turn for the first row of a lane, three for the second one.
const uint kSkipLate = 3u, kSkipRows = 4u * kSkipRun;
struct Skip {
  uint turn, at, end_;  // in the stage: two pairs; the row, and where those of the lane end
  uint value[kSkipLate - 1u];
};
void set_skip(out Skip k) {
  k.turn = kPairs / 2u - (kFirstStarts + kSkipLate) * kStepPairs / 2u;
  k.at = pick(row == 0u, 1u, 4u) * kSkipRows + (2u * (1u - column) + part) * kSkipRun + (skip_pair() >> 1u);
  k.end_ = pick(row == 0u, 2u, 5u) * kSkipRows;
  EACH(i, kSkipLate - 1u) k.value[i] = 0u;
}
void put_skip(inout Skip k, f16vec2 made) {
  if (gives) phases[k.at + k.turn][skip_pair() & 1u] = k.value[0];
  k.value[0] = k.value[1];
  k.value[1] = word(made);
  k.turn += kStepPairs / 2u;
  const bool ends = k.turn == kPairs / 2u;
  const uint next_ = k.at + kSkipRows;
  k.turn = pick(ends, 0u, k.turn);
  k.at = pick(ends, pick(next_ >= k.end_, next_ - pick(row == 0u, 2u, 3u) * kSkipRows, next_), k.at);
}
// A stage begins at the next step, `starts` steps after what comes in; `number`: of the stages, among six.
// The places are given a step back, here and for the others: a step begins by going on.
void begin_first(inout First f, Place p, uint number, const uint starts) {
  f.window.at = (2u * ((number + 1u) % 3u) + row) * kLumaRun + pair + 1u - kStepPairs;
  f.window.beyond = f.window.at - 1u + 3u * column;
  f.before_at = first_row_at() - 32u;
  f.x = left_of(p.strip) + int(2u * pair + column) - int(2u * kStepPairs);
  f.y = 2 * p.stage + 5 + int(row);
  f.limit = outside(f.y) ? 0u : uint(frame.width);
  const int upper = 2 * p.stage + 5, last_row = frame.height - 1;
  const bool all = upper == 0 || upper + 1 == 0 || upper == last_row || upper + 1 == last_row;
  f.hot = all ? ~0u : steps_with(p.strip, 0);
  f.hot = f.hot << starts | f.hot >> kSteps - starts;  // its last step is the first one of the next stage
}
void go_on(inout First f) {
  f.window.at += kStepPairs;
  f.window.beyond += kStepPairs;
  f.before_at += 32u;
  f.x += int(2u * kStepPairs);
}
// The rows of the steps before are loaded first, what goes out is stored last.
struct Gone {
  uvec4 made, edge, middle;
};
void first_out(uvec4 was, f16vec2 s[5], bool inside, f16vec2 sign_, out Gone g) {
  EACH(k, 4u) g.made[k] = pick(inside, word(s[k] + abs(s[k])), 0u);
  EACH(k, 4u) {
    const uint sent = pick(row == 0u, g.made[k], was[k]);
    g.edge[k] = word(halves(was[k]) - halves(g.made[k]));
    g.middle[k] = word(fma(halves(swapped(sent, 1u)), sign_, halves(sent)));
  }
}

// --- What comes in ---

// A lane brings a pair of pixels at a step: of the luma, by blocks of the pairs of a step, those before the
// last block at the first step of a stage only; or of the colours.
const uint kLumaBlock = 4u / kStepPairs;
struct Coming {
  uint block, own;   // the block, and its pair
  int row_at, pair;  // in the source: the pair may be beside the frame
  uint put_at;       // in lumas, or in tints
  bool dark, again;  // the row is outside of the frame; it has a second place
};
struct Pixels {
  f16vec2 red, green, blue;
};
int source_plane, last_pair;  // of the source
f16vec2 red_in_luma, green_in_luma, blue_in_luma;
void set_source() {
  source_plane = frame.height * (frame.width / 2);
  last_pair = frame.width / 2 - 1;
  red_in_luma = both(frame.luma_r);
  green_in_luma = both(frame.luma_g);
  blue_in_luma = both(frame.luma_b);
}
Pixels ask(Coming c) {
  const int at = c.row_at + clamp(c.pair, 0, last_pair);
  return Pixels(halves(source.v[at]), halves(source.v[at + source_plane]),
                halves(source.v[at + 2 * source_plane]));
}
void begin_luma(inout Coming c, Place p, uint number) {
  if (c.block > kLumaBlock) return;
  const int y = 2 * p.stage + kReach + int(row);
  c.dark = outside(y);
  c.row_at = clamp(y, 0, frame.height - 1) * (frame.width / 2);
  c.pair = (left_of(p.strip) - 3) / 2 + int(kStepPairs * c.block + c.own) - int(kStepPairs);
  c.put_at = (2u * number + row) * kLumaRun + kStepPairs * c.block + c.own - kStepPairs;
  c.again = number < 2u;
}
void begin_tints(inout Coming c, Place p, uint number) {
  if (c.block <= kLumaBlock) return;
  c.row_at = clamp(2 * p.stage + 1 + int(row), 0, frame.height - 1) * (frame.width / 2);
  c.pair = (left_of(p.strip) - 5) / 2 + 1 + int(c.own) - int(kStepPairs);
  c.put_at = (2u * number + row) * kTintRun + 2u + c.own - kStepPairs;
}
void go_on(inout Coming c) {
  c.put_at += kStepPairs;
  c.pair += int(kStepPairs);
}
// Beside the frame, no light, and the colours of its first or last column: that of the nearest pair which is
// next to it.
void put(Coming c, Pixels v, bool first_step) {
  const bool beside = uint(c.pair) > uint(last_pair);
  const f16vec2 red_and_blue = fma(v.red, red_in_luma, fma(v.blue, blue_in_luma, both(-0.5)));
  const f16vec2 l = fma(v.green, green_in_luma, red_and_blue);
  const f16vec2 r = v.red - both(0.5) - l, b = v.blue - both(0.5) - l;
  // Without a branch: a lane that has nothing to put has a place of its own for it.
  const bool lights = c.block == kLumaBlock || c.block < kLumaBlock && first_step;
  const uint light = pick(beside || c.dark, kBlack, word(l)), none = 10u * kLumaRun + lane;
  lumas[pick(lights, c.put_at, none)] = light;
  lumas[pick(lights && c.again, c.put_at + 6u * kLumaRun, none)] = light;
  tints[pick(c.block == kLumaBlock + 1u, c.put_at, 4u * kTintRun + lane)] =
      uvec2(pick(beside, word(r.yx), word(r)), pick(beside, word(b.yx), word(b)));
}

// --- What leaves ---

// A lane has two pixels of a row of the enlarged frame, on a side of a pixel of the source. Their colours are
// at a quarter from this one, in both directions.
struct Leaving {
  uint near_at, far_at;  // in tints: the row of the pixel, and the other one that weighs
  int x, first, row_at;  // of the pixel; the first one that the strip gives; of the row, in enlarged
  uint wide;             // the pixels that the strip gives, none if the row is not of the group
};
// What the even pixel of its pair weighs in the two of a lane, the odd one, and the one beside this pair;
// then what the colours weigh, over their sixteen quarters of quarters.
f16vec2 by_even, by_odd, by_beside, red_in_green, blue_in_green;
void set_colours() {
  by_even = column == 0u ? both(3.0) : f16vec2(1.0, 0.0);
  by_odd = column == 0u ? f16vec2(0.0, 1.0) : both(3.0);
  by_beside = column == 0u ? f16vec2(1.0, 0.0) : f16vec2(0.0, 1.0);
  red_in_green = both(0.0625 * frame.red);
  blue_in_green = both(0.0625 * frame.blue);
}
void begin_image(inout Leaving o, Place p, uint number) {
  const uint near_row = 2u * (number ^ 1u) + 1u + row;
  o.near_at = (near_row & 3u) * kTintRun + 1u + pair - kStepPairs;
  o.far_at = (near_row + (part == 0u ? 3u : 1u) & 3u) * kTintRun + 1u + pair - kStepPairs;
  const int y = 2 * p.stage + int(row), stage = p.strip * strip_stages + p.stage;
  const bool shown = gives && p.stage >= 0 && stage >= from && stage < end && y < frame.height;
  const ivec2 its = columns_of(p.strip);
  o.x = left_of(p.strip) - 5 + int(2u * pair + column) - int(2u * kStepPairs);
  o.first = its.x;
  o.wide = shown ? uint(its.y - its.x) : 0u;
  o.row_at = (2 * y + int(part)) * frame.width;
}
void go_on(inout Leaving o) {
  o.x += int(2u * kStepPairs);
  o.near_at += kStepPairs;
  o.far_at += kStepPairs;
}
struct Colours {
  uvec2 near_own, near_other, far_own, far_other;
};
void load_colours(Leaving o, out Colours c) {
  const uint beside = column == 0u ? ~0u : 1u;
  c.near_own = tints[o.near_at];
  c.near_other = tints[o.near_at + beside];
  c.far_own = tints[o.far_at];
  c.far_other = tints[o.far_at + beside];
}
void image_out(Leaving o, Colours c, uint light, uint shift) {
  f16vec2 colour[2];
  TWO(k) {
    const f16vec2 own = fma(halves(c.near_own[k]), both(3.0), halves(c.far_own[k]));
    const f16vec2 beside = fma(halves(c.near_other[k]), both(3.0), halves(c.far_other[k]));
    const f16vec2 other = halves(word(beside) >> shift);
    colour[k] = fma(own.xx, by_even, fma(own.yy, by_odd, other.xx * by_beside));
  }
  const float16_t zero = float16_t(0.0), one = float16_t(1.0);
  const f16vec2 luma = clamp(halves(light) + taps[129], zero, one);  // with the bias of the skip
  const f16vec2 green = fma(colour[1], blue_in_green, fma(colour[0], red_in_green, luma));
  const uint rgb[3] = uint[3](word(clamp(fma(colour[0], both(0.0625), luma), zero, one)),
                              word(clamp(green, zero, one)),
                              word(clamp(fma(colour[1], both(0.0625), luma), zero, one)));
  const int at = o.row_at + o.x, plane = 2 * frame.height * frame.width;
  if (uint(o.x - o.first) < o.wide) EACH(k, 3u) enlarged.v[at + int(k) * plane] = rgb[k];
}

// --- Task ---

// The steps of a stage at which one begins for the luma, the first layer, the colours, the image.
const uint kLumaStarts = 0u;
const uint kTintStarts = (kOutLag - 1u) % kSteps, kImageStarts = kOutLag % kSteps;
const bool kTintLate = kOutLag >= kSteps + 2u, kImageLate = kOutLag >= kSteps + 1u;
// The step before one, and those that come before a start.
uint before_step(uint s) {
  return (s + kSteps - 1u) % kSteps;
}
const uint kStarts =
    1u << (kLumaStarts + kSteps - 1u) % kSteps | 1u << (kFirstStarts + kSteps - 1u) % kSteps |
    1u << (kTintStarts + kSteps - 1u) % kSteps | 1u << (kImageStarts + kSteps - 1u) % kSteps;

// What leaves at a step is made at the steps before.
uint image_slot(uint i, uint slot) {
  return C == 16u ? slot >> 2u : (i + kOutLag & 1u) * kDoneSlot;
}

void ends_task(uint steps) {
  set_first_lane();
  set_source();
  set_colours();
  load_taps(kEndsAt + kEndQuads * own_weights, kEndQuads);
  const f16vec2 sign_ = both(row == 0u ? 1.0 : -1.0);
  const uint shift = pick(column == 0u, 16u, 0u);
  const uint edge_at = act_at(0u, quarter, column, 3u * row, part);
  const uint middle_at = act_at(0u, quarter, column, 1u + row, part);
  const uint done = kDoneAt + (4u * row + 2u * column + part) * (kStepPairs / 2u) + (pair >> 1u);

  // The stage that comes in, and its number among six. The image waits for the one before.
  Place p = place_at(0);
  uint number = 0u;
  const uint block = (lane >> 1u) / kStepPairs, own = (lane >> 1u) % kStepPairs;
  Coming c = Coming(block, own, 0, 0, row * kTintRun + 2u + own - kStepPairs, false, false);
  // Away from the first pixels.
  const Window window = Window(pair + 9u - kStepPairs, pair + 8u + 3u * column - kStepPairs, shift);
  First f = First(window, first_row_at() - 32u, 0, 0, 0u, 0u);
  Leaving o = Leaving(1u + pair - kStepPairs, 1u + pair - kStepPairs, 0, 0, 0, 0u);
  begin_luma(c, p, 0u);
  uint step_ = kSteps - 1u, slot = 2u * kSlot;
  Lights w;
  EACH(r, 5u) w.left[r] = w.right[r] = w.beyond[r] = both(0.0);
  // The sums of the first layer at the step before, and where they go.
  uint was_before = first_row_at();
  bool was_inside = false;
  f16vec2 n[5];
  EACH(k, 5u) n[k] = both(0.0);
  Skip skip;
  set_skip(skip);
  // The loop begins with the end of a step, and ends with what is rare: the code of every step is in one
  // piece, for the small instruction cache of the card.
  uint i = 0u;
  [[dont_unroll]] while (true) {
    go_on(c);
    go_on(f);
    go_on(o);
    step_ = pick(step_ == kSteps - 1u, 0u, step_ + 1u);
    slot = next_slot(slot);
    window_products(w, 3u, n);
    window_products(w, 2u, n);
    f16vec2 s[5];
    EACH(k, 5u) s[k] = n[k];
    load_window(f.window, w);
    // The memory of the card is slow to answer: what comes in is asked for a step before it serves.
    const Pixels v = ask(c);
    barrier();

    const uvec4 before_ = first_rows[was_before];
    const uint light = phases[done + image_slot(i, slot)][pair & 1u];
    Colours colours;
    load_colours(o, colours);

    EACH(k, 4u) n[k] = taps[125u + k];
    n[4] = both(0.0);  // its bias, a half and more, comes last: the sums would lose bits to it
    window_products(w, 0u, n);
    window_products(w, 4u, n);
    window_products(w, 1u, n);

    Gone gone;
    first_out(before_, s, was_inside, sign_, gone);
    put(c, v, step_ == 0u);
    put_skip(skip, s[4]);
    first_rows[was_before] = gone.made;
    acts[edge_at + slot] = gone.edge;
    acts[middle_at + slot] = gone.middle;
    image_out(o, colours, light, shift);

    was_before = f.before_at;
    was_inside = uint(f.x) < f.limit;
    const bool ends = ++i > steps + kOutLag;
    [[branch]] if (((f.hot | kStarts) >> step_ & 1u) != 0u || ends) {
      if (ends) break;
      if ((f.hot >> step_ & 1u) != 0u) window_borders(f.window, own_weights, f.x, f.y, n);
      if (step_ == before_step(kLumaStarts)) {
        advance(p);
        number = pick(number == 5u, 0u, number + 1u);
        begin_luma(c, p, pick(number >= 3u, number - 3u, number));
      }
      if (step_ == before_step(kFirstStarts)) begin_first(f, p, number, kFirstStarts);
      // The colours and the image are of the stage that comes in, or of the one before.
      if (step_ == before_step(kTintStarts))
        begin_tints(c, kTintLate ? before(p) : p, number + uint(kTintLate) & 1u);
      if (step_ == before_step(kImageStarts))
        begin_image(o, kImageLate ? before(p) : p, number + uint(kImageLate) & 1u);
    }
  }
}

#endif  // KIRARI_ARTCNN_HELD_ENDS_GLSL
