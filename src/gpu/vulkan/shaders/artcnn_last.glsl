// ArtCNN in one dispatch (artcnn.comp): the last layer, a 5 × 5 of all the channels to the four phases of the
// enlarged luma. Its two rows of activations and the five taps of a column are the coefficients of two
// polynomials, whose product has six: what these rows add to each of the six rows around them. It takes six
// products instead of ten, at the points 0, 1, −1, ½, −½ and ∞.
//
// A lane multiplies the activations of its own column, which it has in its registers, by the weights of the
// five columns that read them, and gives each of these its part. To read the activations of five columns would
// take five times as much from the shared memory.
#ifndef KIRARI_ARTCNN_LAST_GLSL
#define KIRARI_ARTCNN_LAST_GLSL

// The sums of the rows on their way out: the four phases of the rows y to y + 5.
sum_t ends[6][kFour];

// What a lane gives to the column that reads its own as the tap t, 0 to 3 from the left: three uvec4, two rows
// each. Its own output reads it as the tap 4.
uint gift_at(uint t, uint i, uint odd, uint slot) {
  const uint at = 3u * t + i;
  return act_at(at >> 1u, 2u * part + (at & 1u), odd, slot);
}

// Adds to a row that has been given.
void give_more(uint t, uint row, sum_t more[kFour]) {
  const uint at = gift_at(t, row >> 1u, side, pair + 2u), from = 2u * (row & 1u);
  [[unroll]] for (uint i = 0u; i < 2u; ++i)
    acts[at][from + i] = packFloat2x16(unpackFloat2x16(acts[at][from + i]) + rounded(more, i));
}

// From the six points to the six rows.
void add_rows(inout sum_t to[6][kFour], sum_t s[6][kFour]) {
  [[unroll]] for (uint f = 0u; f < kFour; ++f) {
    const sum_t sum1 = s[1][f] + s[2][f], odd1 = s[1][f] - s[2][f];
    const sum_t sum2 = s[3][f] + s[4][f], odd2 = s[3][f] - s[4][f];
    to[0][f] += s[0][f];
    to[1][f] += fma(odd2, sum_t(0.5), fma(odd1, sum_t(-0.25), sum_t(0.25) * s[5][f]));
    to[2][f] += fma(s[0][f], sum_t(-5.0), fma(sum1, sum_t(-0.25), sum2));
    to[3][f] += fma(s[5][f], sum_t(-1.25), fma(odd2, sum_t(-0.5), odd1));
    to[4][f] += fma(s[0][f], sum_t(4.0), sum1 - sum2);
    to[5][f] += s[5][f];
  }
}

// What the lane's column of the last wide layer, x, rows y + 2 and y + 3, adds to the rows y to y + 5: to the
// column x − 2, its own, and to the four on its right.
void last_layer(f16vec2 n[2][8], int y, int x, bool rim) {
  f16vec2 v[6][8];
  [[unroll]] for (uint i = 0u; i < 8u; ++i) {
    v[0][i] = n[0][i];
    v[1][i] = n[0][i] + n[1][i];
    v[2][i] = n[0][i] - n[1][i];
    v[3][i] = fma(n[1][i], f16vec2(0.5), n[0][i]);
    v[4][i] = fma(n[1][i], f16vec2(-0.5), n[0][i]);
    v[5][i] = n[1][i];
  }
  const uint from = last_weights();
  start_run(from);
  [[unroll]] for (uint t = 0u; t < 5u; ++t) {
    sum_t s[6][kFour];
    [[unroll]] for (uint p = 0u; p < 6u; ++p) {
      clear(s[p]);
      [[unroll]] for (uint e = 0u; e < 2u; ++e) {
        const uvec4 w[4] = next_block(from, (6u * t + p) * 2u + e, kLastRun);
        [[unroll]] for (uint i = 0u; i < 4u; ++i) mul4(s[p], v[p][4u * e + i], w[i]);
      }
    }
    if (t == 4u) {
      add_rows(ends, s);
    } else {
      sum_t rows[6][kFour];
      [[unroll]] for (uint o = 0u; o < 6u; ++o) clear(rows[o]);
      add_rows(rows, s);
      [[unroll]] for (uint i = 0u; i < 3u; ++i)
        acts[gift_at(t, i, side, pair + 2u)] =
            uvec4(packFloat2x16(rounded(rows[2u * i], 0u)), packFloat2x16(rounded(rows[2u * i], 1u)),
                  packFloat2x16(rounded(rows[2u * i + 1u], 0u)), packFloat2x16(rounded(rows[2u * i + 1u], 1u)));
    }
  }
  if (!rim) return;
  for (uint i = 0u; i < kBorders; ++i) {
    const Border b = border(i);
    const uint less = border_last(i);
    if (b.row == 0) {
      // Of a column: for itself, the tap in the middle, at the six points.
      if (!on_column(b, x)) continue;
      sum_t s[6][kFour], rows[6][kFour];
      [[unroll]] for (uint p = 0u; p < 6u; ++p) {
        clear(s[p]);
        clear(rows[p]);
        [[unroll]] for (uint j = 0u; j < 8u; ++j) mul4(s[p], v[p][j], weights.w[less + 8u * p + j]);
      }
      add_rows(rows, s);
      [[unroll]] for (uint o = 0u; o < 6u; ++o) give_more(2u, o, rows[o]);
      continue;
    }
    // Of a row: for the same row, of the five columns.
    [[unroll]] for (uint r = 0u; r < 2u; ++r) {
      if (!on_row(b, y + 2 + int(r))) continue;
      for (uint t = 0u; t < 5u; ++t) {
        if (!on_column(b, x + 2 - int(t))) continue;
        sum_t sum[kFour];
        clear(sum);
        [[unroll]] for (uint j = 0u; j < 8u; ++j) mul4(sum, n[r][j], weights.w[less + 8u * t + j]);
        if (t == 4u) {
          [[unroll]] for (uint f = 0u; f < kFour; ++f) ends[2u + r][f] += sum[f];
        } else {
          give_more(t, 2u + r, sum);
        }
      }
    }
  }
}

// What the four columns on the left of the one that the lane reads as its last tap have given.
void take_gifts() {
  [[unroll]] for (uint t = 0u; t < 4u; ++t)
    [[unroll]] for (uint i = 0u; i < 3u; ++i) {
      const uvec4 more = acts[gift_at(t, i, (side + t) & 1u, pair + ((side + t) >> 1u))];
      add_rounded(ends[2u * i], more.xy);
      add_rounded(ends[2u * i + 1u], more.zw);
    }
}

#endif  // KIRARI_ARTCNN_LAST_GLSL
