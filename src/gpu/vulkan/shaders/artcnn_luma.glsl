// ArtCNN in one dispatch (artcnn.comp): the frame comes in, and the two layers that read its luma, a 5 × 5
// each: the first one, to the channels, and the skip, to the four phases of the enlarged luma.
#ifndef KIRARI_ARTCNN_LUMA_GLSL
#define KIRARI_ARTCNN_LUMA_GLSL

layout(std430, binding = 0) readonly buffer Source { float16_t v[]; } source;  // [3][height][width]

// --- The frame comes in ---

// R' − luma and B' − luma of the pair of columns left − 3 + 2 · pair, in the row that comes in for the lane,
// y + side, and in the four before it that the same lane has read, two by two rows.
f16vec2 tint[5][2];

uint luma_at(int row, int slot) { return uint(row & 7) * kLumaRun + uint(slot + 3); }

// The rows y and y + 1: their luma, zero outside the frame, and their colours, those of its edge there.
void image_in(int y) {
  const int plane = frame.height * frame.width;
  const int row = y + int(side), inside_row = clamp(row, 0, frame.height - 1);
  // A lane for each pair of columns, and three pairs more than the strip has.
  for (uint i = pair + part * kPairs; i < kPairs + 3u; i += kPairs * kParts) {
    const int slot = int(i) - 1;
    f16vec2 luma;
    [[unroll]] for (int e = 0; e < 2; ++e) {
      const int x = left - 1 + 2 * slot + e, inside_x = clamp(x, 0, frame.width - 1);
      const int at = inside_row * frame.width + inside_x;
      const vec3 rgb = vec3(source.v[at], source.v[at + plane], source.v[at + 2 * plane]);
      const float l = dot(rgb, vec3(frame.luma_r, frame.luma_g, frame.luma_b));
      if (i < kPairs) tint[0][e] = f16vec2(rgb.xz - l);
      luma[e] = float16_t((x == inside_x && row == inside_row ? l : 0.0) - 0.5);
    }
    lumas[luma_at(row, slot)] = packFloat2x16(luma);
  }
}

// --- What a 5 × 5 reads ---

// Six rows of five columns, for two rows of the output: two words and a half by row, the half being the first
// column (odd = 0) or the last one.
struct Window {
  f16vec2 a[6], b[6];
  uint half_word[6];
};
Window window(int y, int slot, uint odd) {
  Window v;
  [[unroll]] for (int r = 0; r < 6; ++r) {
    v.a[r] = unpackFloat2x16(lumas[luma_at(y + r, slot)]);
    v.b[r] = unpackFloat2x16(lumas[luma_at(y + r, slot + 1)]);
    const uint c = lumas[luma_at(y + r, odd == 1u ? slot + 2 : slot - 1)];
    v.half_word[r] = odd == 1u ? c & 0xFFFFu : c >> 16u;
  }
  return v;
}
const uint kOne = 0x3C00u << 16u;  // 1, the pair of a value alone: its weight is the bias

// The thirteen words of the row r of the output: the rows two words each, then the halves.
f16vec2 tap(Window v, uint r, uint i) {
  if (i < 10u) return (i & 1u) == 0u ? v.a[r + i / 2u] : v.b[r + i / 2u];
  if (i == 12u) return unpackFloat2x16(v.half_word[r + 4u] | kOne);
  const uint at = r + 2u * (i - 10u);
  return unpackFloat2x16(v.half_word[at] | v.half_word[at + 1u] << 16u);
}

// The three words that a border reads there: the row of the output, or its column.
void border_taps(out f16vec2 to[3], Window v, uint r, bool across, uint odd) {
  if (across) {
    to[0] = v.a[r + 2u];
    to[1] = v.b[r + 2u];
    to[2] = unpackFloat2x16(v.half_word[r + 2u] | kOne);
  } else {
    float16_t c[5];
    [[unroll]] for (uint i = 0u; i < 5u; ++i) c[i] = odd == 1u ? v.b[r + i].x : v.a[r + i].y;
    to[0] = f16vec2(c[0], c[1]);
    to[1] = f16vec2(c[2], c[3]);
    to[2] = f16vec2(c[4], 1.0);
  }
}

// --- First layer ---

// The rows y and y + 1 of the activations.
void first_layer(int y, bool rim) {
  const int x = left + int(2u * pair + side);
  const Window v = window(y - 2, int(pair), side);
  const uint from = first_weights();
  sum_t s[2][kSixteen];
  clear(s[0]);
  clear(s[1]);
  start_run(from);
  [[unroll]] for (uint i = 0u; i < kFirstRun; ++i) {
    const uvec4 w[4] = next_block(from, i, kFirstRun);
    [[unroll]] for (uint r = 0u; r < 2u; ++r) mul16(s[r], tap(v, r, i), w);
  }
  if (rim) {
    for (uint i = 0u; i < kBorders; ++i) {
      const Border b = border(i);
      [[unroll]] for (uint r = 0u; r < 2u; ++r) {
        if (!on_row(b, y + int(r))) continue;
        f16vec2 to[3];
        border_taps(to, v, r, b.column == 0, side);
        sum_t less[kSixteen];
        clear(less);
        [[unroll]] for (uint j = 0u; j < 3u; ++j) mul16(less, to[j], block_at(border_first(i) + 4u * j));
        const bool on = on_column(b, x);
        [[unroll]] for (uint o = 0u; o < kSixteen; ++o) s[r][o] += on ? less[o] : sum_t(0.0);
      }
    }
  }
  f16vec2 n[2][8];
  [[unroll]] for (uint r = 0u; r < 2u; ++r)
    [[unroll]] for (uint i = 0u; i < 8u; ++i) n[r][i] = max(rounded(s[r], i), f16vec2(0.0));
  if (rim) keep_inside(n, y, x);
  give_wide(held[0], n);
}

// --- Skip ---

// What the luma adds to the rows y and y + 1 of the way out, the last two of the six; a row by part, if there
// are two.
void skip_layer(int y, bool rim) {
  const int x = left + int(2u * pair + side) - kLost;
  const uint odd = 1u - side;
  const Window v = window(y - 2, int(pair + side) - 3, odd);
  const uint from = skip_weights();
  [[unroll]] for (uint r = 0u; r < 2u; ++r) {
    if (kParts == 2u && part != r) continue;
    start_run(from);
    [[unroll]] for (uint n = 0u; n < kSkipRun; ++n) {
      const uvec4 w[4] = next_block(from, n, kSkipRun);
      [[unroll]] for (uint i = 0u; i < 4u; ++i)
        if (4u * n + i < 13u) mul4(ends[4u + r], tap(v, r, 4u * n + i), w[i]);
    }
    if (!rim) continue;
    for (uint i = 0u; i < kBorders; ++i) {
      const Border b = border(i);
      if (!on_row(b, y + int(r))) continue;
      f16vec2 to[3];
      border_taps(to, v, r, b.column == 0, odd);
      sum_t less[kFour];
      clear(less);
      [[unroll]] for (uint j = 0u; j < 3u; ++j) mul4(less, to[j], weights.w[border_skip(i) + j]);
      const bool on = on_column(b, x);
      [[unroll]] for (uint f = 0u; f < kFour; ++f) ends[4u + r][f] += on ? less[f] : sum_t(0.0);
    }
  }
}

#endif  // KIRARI_ARTCNN_LUMA_GLSL
