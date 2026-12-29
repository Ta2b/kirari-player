// The last layer of a block of fused RIFE, a 4 × 4 ConvTranspose of stride 2, with the DepthToSpace after it, its
// weights in the registers of a group, on packed halves: what rife_fused_finish_held.comp and
// rife_fused_tables_held.comp share. Named before the include: VALUES, those of the 4 × 4 pixels behind each point of
// F that the group computes; SIDE, the strips that it goes down at once, side by side; TEAMS, the subgroups of 32 of a
// strip, each of 32 channels of F; feature_at(point, pack), eight channels of F.
//
// A pixel has its class, its row and its column modulo 4, and sums 2 × 2 taps of F. An invocation keeps its share from
// the first step to the last: the four taps from eight channels to the values of two classes, neighbours on a row. A
// strip has four points of F, and a group goes down a row per step; the four invocations of a subgroup that share a pair of
// classes add up their sums, each one keeping those of a point.
const uint LANES = 32u * TEAMS, EACH = 8u, TAPS = 4u;
const uint CELLS = 4u, SEEN = CELLS + 2u;  // points of F of a strip, those that its taps read
// The four rows of F that a step may read, [row][point][eight channels]: pitches without bank conflicts between the
// taps.
const uint PACKS = 4u * TEAMS, STRIDE = PACKS + 4u * (1u - TEAMS % 2u), ROW = SEEN * STRIDE + 1u;
shared uvec4 rows[SIDE * 4u * ROW];

uint lane, side;            // of the invocation: its place in its strip, which strip of the group
uint team, pair, quarter;  // of the invocation: its channels, its classes [phase (py, px)][row of the DepthToSpace]
const uint MOST = 5u;      // values of a group
const uint SHARE = TAPS * EACH * VALUES;
f16vec2 held[TAPS * EACH * MOST];  // [tap (ty, tx)][channel of the eight][value], of the two classes
void hold(uint k, uvec4 words) {
  [[unroll]] for (uint e = 0u; e < 4u; ++e) held[4u * k + e] = unpackFloat2x16(words[e]);
}

void begin_lane() {
  lane = gl_LocalInvocationIndex % LANES;
  side = gl_LocalInvocationIndex / LANES;
  team = lane / 32u;
  pair = lane / 4u % 8u;
  quarter = lane % 4u;
}

// --- The list of rows ---

// Every SIDE strips give their rows of F after an empty one, -1.
int f_rows, f_columns;
struct Spot {
  int strip, row;
};
Spot spot(int p) { return Spot(p / (f_rows + 1), p % (f_rows + 1) - 1); }
Spot after(Spot s) { return s.row + 1 < f_rows ? Spot(s.strip, s.row + 1) : Spot(s.strip + 1, -1); }
int list_of() { return (f_columns + int(SIDE * CELLS) - 1) / int(SIDE * CELLS) * (f_rows + 1); }
// The first of the two pixels, neighbours on a row, whose values the invocation keeps; above the image for an empty
// row.
ivec2 pixel_of(Spot s) {
  return ivec2((s.strip * int(SIDE) + int(side)) * 16 + int(quarter * 4u + (pair >> 1u & 1u) * 2u),
               s.row * 4 + int((pair >> 2u) * 2u + (pair & 1u)));
}

uvec4 asked_row(Spot s) {
  const int point = (s.strip * int(SIDE) + int(side)) * int(CELLS) - 1 + int(lane / PACKS);
  const bool there = lane < SEEN * PACKS && point >= 0 && point < f_columns && s.row >= 0;
  if (!there) return uvec4(0u);
  return feature_at(uint(s.row) * uint(f_columns) + uint(point), lane % PACKS);
}
void put_row(int p, uvec4 v) {
  if (lane < SEEN * PACKS) rows[(4u * side + uint(p & 3)) * ROW + lane / PACKS * STRIDE + lane % PACKS] = v;
}

// --- The products ---

f16vec2 now[MOST], next[MOST];  // the sums of a cell, of the one after

void begin_row() {
  [[unroll]] for (uint v = 0u; v < VALUES; ++v) next[v] = f16vec2(0.0);
}
// The point k of the strip, for the row p, ends the sums of the cell k - 1 (now) and begins those of the cell k.
void take_point(uint k, int p) {
  [[unroll]] for (uint v = 0u; v < VALUES; ++v) {
    now[v] = next[v];
    next[v] = f16vec2(0.0);
  }
  const uint at = (k + (pair >> 1u & 1u)) * STRIDE + team * 4u + quarter;
  [[unroll]] for (uint ty = 0u; ty < 2u; ++ty) {
    const uvec4 f = rows[(4u * side + uint((p + int(pair >> 2u) - int(ty)) & 3)) * ROW + at];
    [[unroll]] for (uint c = 0u; c < EACH; ++c) {
      const f16vec2 two = unpackFloat2x16(f[c / 2u]);
      const f16vec2 x = c % 2u == 0u ? two.xx : two.yy;
      const uint first = (ty * 2u * EACH + c) * VALUES;
      if (k > 0u) [[unroll]] for (uint v = 0u; v < VALUES; ++v) now[v] = fma(held[first + v], x, now[v]);
      if (k < CELLS)
        [[unroll]] for (uint v = 0u; v < VALUES; ++v) next[v] = fma(held[first + EACH * VALUES + v], x, next[v]);
    }
  }
}

// Of the sums a and b, and of those of the invocation `apart` from it, the invocation keeps two, added up.
void halve(inout f16vec2 a[MOST], const f16vec2 b[MOST], uint apart) {
  const bool second = (quarter & apart) != 0u;
  [[unroll]] for (uint v = 0u; v < VALUES; ++v) {
    const uint given = packFloat2x16(second ? a[v] : b[v]);
    a[v] = (second ? b[v] : a[v]) + unpackFloat2x16(subgroupShuffleXor(given, apart));
  }
}
