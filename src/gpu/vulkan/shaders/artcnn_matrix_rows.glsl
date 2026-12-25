// The kernels of ArtCNN for matrix units: the rows of the frame that a group has in shared memory. What comes
// in of the frame, the windows of the luma that the first layer and the skip multiply, and what the borders of
// the frame change in them.
//
// The kernel gives kTurns first, how many pairs of rows it keeps.
#ifndef KIRARI_ARTCNN_MATRIX_ROWS_GLSL
#define KIRARI_ARTCNN_MATRIX_ROWS_GLSL

// --- Shared memory ---

// By turns of two rows. The luma, by pair of columns, whose first rows are there again after the last ones: a
// load takes two rows that follow each other. Then the colours, by row, two words by pair of columns. A pair
// before those of the strip and one after them.
const uint kRing = 2u * kTurns, kAgain = 4u;
const uint kHigh = (kRing + kAgain) / 2u;  // of a pair of columns, in places of two rows
const uint kAcross = 34u;
const uint kTints = kAcross * kHigh;
shared uvec2 rows[kTints + kRing * kAcross];

// The turn n steps before another one, and the next one.
uint back(uint turn, const uint n) {
  return pick(turn >= n, turn - n, turn + (kTurns - n));
}
uint next(uint turn) {
  return pick(turn == kTurns - 1u, 0u, turn + 1u);
}
uint luma_at(uint pair, uint row) {
  return rows[pair * kHigh + (row >> 1u)][row & 1u];
}

// --- What comes in ---

layout(std430, binding = 0) readonly buffer Source { uint v[]; } source;  // [3][height][width / 2]

// The rows of a stage for a half of the strip. A lane has a pair of columns of one of them; two lanes have also
// the pair before those of the strip, or the one after them.
struct Asked {
  uint red, green, blue;
};
int row_in(Place p) {
  return 2 * p.stage + kReach + int(lane & 1u);
}
int own_pair(uint half_) {
  return int(16u * half_ + (lane >> 1u));
}
int pair_beyond(uint half_) {
  return half_ == 0u ? -1 : 32;
}
// Of a pair of the strip in the source: the nearest one in the frame.
int asked_at(Place p, int pair) {
  return clamp(row_in(p), 0, frame.height - 1) * (frame.width / 2) +
         clamp(left_of(p.strip) / 2 + pair, 0, frame.width / 2 - 1);
}
Asked ask(int at) {
  const int plane = frame.height * (frame.width / 2);
  return Asked(source.v[at], source.v[at + plane], source.v[at + 2 * plane]);
}

// The luma of a pair of columns, less a half; what red and blue have more than it, over sixteen, a word each.
void split(Asked a, out uint luma, out uvec2 tint) {
  const f16vec2 r = unpackFloat2x16(a.red), g = unpackFloat2x16(a.green), b = unpackFloat2x16(a.blue);
  float l[2], red[2], blue[2];
  TWO(e) {
    l[e] = frame.luma_r * float(r[e]) + (frame.luma_g * float(g[e]) + (frame.luma_b * float(b[e]) - 0.5));
    const float less = 0.0625 * l[e] + 0.03125;
    red[e] = 0.0625 * float(r[e]) - less;
    blue[e] = 0.0625 * float(b[e]) - less;
  }
  luma = packFloat2x16(f16vec2(float16_t(l[0]), float16_t(l[1])));
  tint = uvec2(packFloat2x16(f16vec2(float16_t(red[0]), float16_t(red[1]))),
               packFloat2x16(f16vec2(float16_t(blue[0]), float16_t(blue[1]))));
}
void put_luma(uint turn, uint pair, uint v) {
  const uint at = pair * kHigh + turn;
  rows[at][lane & 1u] = v;
  if (turn < kAgain / 2u) rows[at + kTurns][lane & 1u] = v;
}
void put_tint(uint turn, uint pair, uvec2 v) {
  rows[kTints + (2u * turn + (lane & 1u)) * kAcross + pair] = v;
}
// Outside of the frame the network sees black, and its colours go on.
const uint kBlack = 0xB800B800u;  // −0.5 twice
void take_in(const uint kind, uint half_, Asked own, Asked beyond, uint turn, Place p) {
  const bool dark = kind == kAny && outside(row_in(p));
  const bool side = kind == kSide || kind == kAny && on_side(half_, p.strip);
  const uint pair = uint(own_pair(half_)) + 1u;
  uint l;
  uvec2 t;
  split(own, l, t);
  if (dark) l = kBlack;
  put_luma(turn, pair, l);
  put_tint(turn, pair, t);
  split(beyond, l, t);
  if (dark || side) l = kBlack;
  if (lane < 2u) put_luma(turn, 33u * half_, l);
  if (kind != kPlain && side) {  // the first column of the frame twice, or its last one
    TWO(k) t[k] = pick(half_ == 0u, t[k] & 0xFFFFu, t[k] >> 16u) * 0x10001u;
    if (lane < 2u) put_tint(turn, 33u * half_, t);
  }
}

// --- Windows of the luma ---

const uint kOne = 0x3C00u;  // 1.0

// Five rows by six columns around each pair of a half of the strip, then a one that brings the bias: 32 inputs.
// The lane loads three times two rows. Three lanes of four have the first four rows of a pair of columns; the
// fourth one, the fifth row of the three pairs.
uint window_at[2][3];  // by half of the pairs
void find_windows(uint half_) {
  const uint k = lane & 3u;
  TWO(h) EACH(i, 3u) {
    const uint pair = 16u * half_ + (lane >> 2u) + 8u * h;
    window_at[h][i] = pick(k == 3u, (pair + i) * kHigh + 2u, (pair + k) * kHigh + i);
  }
}
// The windows whose first row is the first one of a turn, or the next one: by row, then by half of the inputs.
void windows(out Acts m[2][2], uint turn) {
  const bool last = (lane & 3u) == 3u;
  TWO(r) TWO(c) m[r][c] = no_acts();
  TWO(h) {
    const uvec2 a = rows[window_at[h][0] + turn], b = rows[window_at[h][1] + turn], c = rows[window_at[h][2] + turn];
    set_word(m[0][0], 2u * h, a.x);
    set_word(m[0][0], 2u * h + 1u, pick(last, c.x, a.y));
    set_word(m[0][1], 2u * h, b.x);
    set_word(m[0][1], 2u * h + 1u, pick(last, kOne, b.y));
    set_word(m[1][0], 2u * h, a.y);
    set_word(m[1][0], 2u * h + 1u, pick(last, c.y, b.x));
    set_word(m[1][1], 2u * h, b.y);
    set_word(m[1][1], 2u * h + 1u, pick(last, kOne, c.x));
  }
}

// --- Borders ---

// The middle tensor of a fold is zero outside of the frame, where the folded layer goes on: what it has too
// much depends on the pixels of the border only. Sixteen inputs: the columns of the first or of the last row
// and a one; the corner and a one; the five rows around the pixel of the first or of the last column and a one
// (nets/artcnn/pack_matrix.cpp).
uint here[2];  // all the bits where the lane has the pair of that column, by half of the pairs
void find_side(uint half_) {
  TWO(h) here[h] = h == half_ && lane >> 2u == 7u * half_ ? ~0u : 0u;
}
uint side_luma(uint half_, uint row) {
  return luma_at(half_ == 0u ? 1u : 32u, row) >> 16u * half_ & 0xFFFFu;
}
// The inputs 8 + 2 (lane % 4) and the next one: two of the five rows, or one and the one.
uint side_word(uint half_, uint row) {
  const uint k = lane & 3u;
  const uint low = side_luma(half_, row + pick(k == 0u, 0u, 2u * k - 1u));
  const uint high = side_luma(half_, row + pick(k == 3u, 0u, 2u * k));
  return pick(k == 0u, 0u, pick(k == 3u, kOne, low)) | pick(k == 3u, 0u, high << 16u);
}
void side_rows(out Acts m, uint half_, uint row) {
  const uint v = side_word(half_, row);
  m = no_acts();
  TWO(h) set_word(m, 2u * h + 1u, v & here[h]);
}
void any_borders(out Acts m, uint half_, uint row, bool at_row, bool side) {
  const uint k = lane & 3u, v = side_word(half_, row), one = pick(k == 0u && at_row, kOne, 0u);
  m = no_acts();
  TWO(h) {
    const uint pair = 16u * half_ + (lane >> 2u) + 8u * h, mine = side ? here[h] : 0u;
    const uint along = luma_at(pair + min(k, 2u), row + 2u);
    const uint corner = kOne | side_luma(half_, row + 2u) << 16u & mine;
    set_word(m, 2u * h, at_row ? pick(k == 3u, corner, along) : 0u);
    set_word(m, 2u * h + 1u, (v | one) & mine);
  }
}

#endif  // KIRARI_ARTCNN_MATRIX_ROWS_GLSL
