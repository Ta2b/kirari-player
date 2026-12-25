// The kernels of ArtCNN for matrix units: the end of the last layer, and the enlarged frame.
#ifndef KIRARI_ARTCNN_MATRIX_LAST_GLSL
#define KIRARI_ARTCNN_MATRIX_LAST_GLSL

// --- Points ---

// Two rows of the last activation, x then y, give to six rows of the enlarged luma, as a product of
// polynomials does: at 0, 1, −1, ½, −½ and infinity (onnx/artcnn_fold.h).
const uint kPoints = 6u;
Acts at_point(const uint point, Acts x, Acts y) {
  if (point == 0u) return x;
  if (point == 1u) return plus(x, y);
  if (point == 2u) return minus(x, y);
  if (point == 5u) return y;
  EACH(p, kParts) EACH(i, 8u / kParts) x.part[p][i] += float16_t(point == 3u ? 0.5 : -0.5) * y.part[p][i];
  return x;
}

// The six rows, for the half h of the pairs.
void to_rows(Sums sum[kPoints], const uint h, out f16vec2 row[6]) {
  const f16vec2 zero = both(sum[0], h), top = both(sum[5], h);
  const f16vec2 even = both(sum[1], h) + both(sum[2], h), odd = both(sum[1], h) - both(sum[2], h);
  const f16vec2 near_even = both(sum[3], h) + both(sum[4], h), near_odd = both(sum[3], h) - both(sum[4], h);
  const f16vec2 third = float16_t(-1.25) * top + (float16_t(-0.5) * near_odd + odd);
  row[0] = zero;
  row[1] = (float16_t(0.75) * odd - top) - third;
  row[2] = float16_t(-5.0) * zero + (float16_t(-0.25) * even + near_even);
  row[3] = third;
  row[4] = float16_t(4.0) * zero + (even - near_even);
  row[5] = top;
}
// The two first ones are done with what the stages before gave them; the others wait for the next stages.
void pass_on(f16vec2 row[6], const uint h, inout uint waits[4][2], inout uint done[2][2]) {
  TWO(r) {
    done[r][h] = packFloat2x16(row[r] + unpackFloat2x16(waits[r][h]));
    waits[r][h] = packFloat2x16(row[r + 2u] + unpackFloat2x16(waits[r + 2u][h]));
    waits[r + 2u][h] = packFloat2x16(row[r + 4u]);
  }
}

// --- What leaves ---

// A lane has a column of two pairs: it takes the other column of the first pair, or of the second one. `mine`
// is by half of the pairs, the result by column.
uvec2 own_columns(uint mine[2], bool second) {
  const uint kept_ = pick(second, mine[1], mine[0]);
  const uint other = subgroupShuffleXor(pick(second, mine[0], mine[1]), 2u);
  return uvec2(pick(second, other, kept_), pick(second, kept_, other));
}

// The luma that both halves of the last layer give to two columns of the frame, by column then by column of the
// enlarged one, and the colours of these columns: red then blue, enlarged by bilinear interpolation, as the
// exported network does. Red, green and blue, by column of the frame.
void to_colours(uvec2 mine, uvec2 theirs, f16vec2 tint[2][2], out uvec2 rgb[3]) {
  const float16_t zero = float16_t(0.0), one = float16_t(1.0);
  TWO(e) {
    const f16vec2 luma = clamp(unpackFloat2x16(mine[e]) + unpackFloat2x16(theirs[e]), zero, one);
    const f16vec2 red = tint[e][0], blue = tint[e][1];
    rgb[0][e] = packFloat2x16(clamp(luma + red, zero, one));
    rgb[1][e] = packFloat2x16(clamp(float16_t(frame.blue) * blue + (float16_t(frame.red) * red + luma), zero, one));
    rgb[2][e] = packFloat2x16(clamp(luma + blue, zero, one));
  }
}

#endif  // KIRARI_ARTCNN_MATRIX_LAST_GLSL
