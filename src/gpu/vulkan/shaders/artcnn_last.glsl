// ArtCNN in one dispatch (artcnn.comp): the last layer, a 5 × 5 of all the channels to the four phases of the
// enlarged luma. Its two rows of activations and the five taps of a column are the coefficients of two
// polynomials, whose product has six: what these rows add to each of the six rows around them. It takes six
// products instead of ten, at the points 0, 1, −1, ½, −½ and ∞.
#ifndef KIRARI_ARTCNN_LAST_GLSL
#define KIRARI_ARTCNN_LAST_GLSL

// The sums of the rows on their way out: the four phases of the rows y to y + 5.
sum_t ends[6][kFour];

void last_borders(int y, int x, inout sum_t s[6][kFour]) {
  for (uint i = 0u; i < kBorders; ++i) {
    const Border b = border(i);
    const uint less = border_last(i);
    if (b.row == 0) {
      // Of a column: its own activations, at the six points.
      const bool on = on_column(b, x);
      [[unroll]] for (uint p = 0u; p < 6u; ++p) {
        sum_t sum[kFour];
        clear(sum);
        [[unroll]] for (uint e = 0u; e < 2u; ++e) {
          const uvec4 a = acts[act_at(p, 2u * part + e, side, pair + 1u)];
          [[unroll]] for (uint j = 0u; j < 4u; ++j)
            mul4(sum, unpackFloat2x16(a[j]), weights.w[less + 8u * p + 4u * e + j]);
        }
        [[unroll]] for (uint f = 0u; f < kFour; ++f) s[p][f] += on ? sum[f] : sum_t(0.0);
      }
    } else {
      // Of a row: its activations as they are, the points 0 and ∞, for the same row.
      const bool on = on_column(b, x);
      [[unroll]] for (uint r = 0u; r < 2u; ++r) {
        if (!on_row(b, y + 2 + int(r))) continue;
        sum_t sum[kFour];
        clear(sum);
        [[unroll]] for (uint t = 0u; t < 5u; ++t)
          [[unroll]] for (uint e = 0u; e < 2u; ++e) {
            const uvec4 a = acts[act_at(5u * r, 2u * part + e, (side + t) & 1u, pair + ((side + t) >> 1u))];
            [[unroll]] for (uint j = 0u; j < 4u; ++j)
              mul4(sum, unpackFloat2x16(a[j]), weights.w[less + 8u * t + 4u * e + j]);
          }
        [[unroll]] for (uint f = 0u; f < kFour; ++f) ends[2u + r][f] += on ? sum[f] : sum_t(0.0);
      }
    }
  }
}

// What the rows y + 2 and y + 3 of the last wide layer add to the rows y to y + 5.
void last_layer(int y, bool rim) {
  const uint from = last_weights();
  sum_t s[6][kFour];
  start_run(from);
  [[unroll]] for (uint p = 0u; p < 6u; ++p) {
    clear(s[p]);
    [[unroll]] for (uint t = 0u; t < 5u; ++t)
      [[unroll]] for (uint e = 0u; e < 2u; ++e) {
        const uvec4 a = acts[act_at(p, 2u * part + e, (side + t) & 1u, pair + ((side + t) >> 1u))];
        const uvec4 w[4] = next_block(from, (5u * p + t) * 2u + e, kLastRun);
        [[unroll]] for (uint i = 0u; i < 4u; ++i) mul4(s[p], unpackFloat2x16(a[i]), w[i]);
      }
  }
  if (rim) last_borders(y, left + int(2u * pair + side) - kLost, s);
  [[unroll]] for (uint f = 0u; f < kFour; ++f) {
    const sum_t sum1 = s[1][f] + s[2][f], odd1 = s[1][f] - s[2][f];
    const sum_t sum2 = s[3][f] + s[4][f], odd2 = s[3][f] - s[4][f];
    ends[0][f] += s[0][f];
    ends[1][f] += fma(odd2, sum_t(0.5), fma(odd1, sum_t(-0.25), sum_t(0.25) * s[5][f]));
    ends[2][f] += fma(s[0][f], sum_t(-5.0), fma(sum1, sum_t(-0.25), sum2));
    ends[3][f] += fma(s[5][f], sum_t(-1.25), fma(odd2, sum_t(-0.5), odd1));
    ends[4][f] += fma(s[0][f], sum_t(4.0), sum1 - sum2);
    ends[5][f] += s[5][f];
  }
}

#endif  // KIRARI_ARTCNN_LAST_GLSL
