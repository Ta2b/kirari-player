// ArtCNN in one dispatch (artcnn.comp): the activations on their way from a layer to the next, and the three
// wide layers. A wide layer is a 3 × 3 of all the channels through Winograd F(2,3) in both directions: for
// two rows of two columns, sixteen products of a word of channels instead of thirty-six. The layer before
// leaves its rows at the four vertical points. Each of the two lanes of a pair of columns takes two of them
// for both columns, then passes the sums of the column that is not its own.
#ifndef KIRARI_ARTCNN_WIDE_GLSL
#define KIRARI_ARTCNN_WIDE_GLSL

// --- From a layer to the next ---

// The last two rows of the lane that a wide layer has read, for each of the three. The first layer leaves
// its own in held[0]; the one that a wide layer leaves is always held[1] (turn_held).
f16vec2 held[3][2][8];

void turn_held() {
  const f16vec2 was[2][8] = held[1];
  held[1] = held[2];
  held[2] = was;
}

void store_acts(uint plane, f16vec2 v[8]) {
  [[unroll]] for (uint e = 0u; e < 2u; ++e)
    acts[act_at(plane, 2u * part + e, side, pair + 2u)] =
        uvec4(packFloat2x16(v[4u * e]), packFloat2x16(v[4u * e + 1u]), packFloat2x16(v[4u * e + 2u]),
              packFloat2x16(v[4u * e + 3u]));
}

// Two new rows at the points of the next wide layer, with the two before them.
void give_wide(inout f16vec2 was[2][8], f16vec2 n[2][8]) {
  f16vec2 p[4][8];
  [[unroll]] for (uint i = 0u; i < 8u; ++i) {
    p[0][i] = was[0][i] - n[0][i];
    p[1][i] = was[1][i] + n[0][i];
    p[2][i] = n[0][i] - was[1][i];
    p[3][i] = n[1][i] - was[1][i];
  }
  [[unroll]] for (uint k = 0u; k < 4u; ++k) store_acts(k, p[k]);
  was = n;
}

// The same for the last layer (artcnn_last.glsl): the polynomial n0 + n1 · t at 0, 1, −1, ½, −½ and ∞.
void give_last(f16vec2 n[2][8]) {
  f16vec2 p[4][8];
  [[unroll]] for (uint i = 0u; i < 8u; ++i) {
    p[0][i] = n[0][i] + n[1][i];
    p[1][i] = n[0][i] - n[1][i];
    p[2][i] = fma(n[1][i], f16vec2(0.5), n[0][i]);
    p[3][i] = fma(n[1][i], f16vec2(-0.5), n[0][i]);
  }
  store_acts(0u, n[0]);
  [[unroll]] for (uint k = 0u; k < 4u; ++k) store_acts(1u + k, p[k]);
  store_acts(5u, n[1]);
}

// --- Wide layers ---

// All the channels of a pixel at a point.
void load_acts(out f16vec2 v[kWords], uint plane, uint odd, uint slot) {
  [[unroll]] for (uint e = 0u; e < kEights; ++e) {
    const uvec4 a = acts[act_at(plane, e, odd, slot)];
    [[unroll]] for (uint i = 0u; i < 4u; ++i) v[4u * e + i] = unpackFloat2x16(a[i]);
  }
}

// The sums of the lane's pair of columns, two rows, at two vertical points then put together.
void wide_sums(uint k, out sum_t s[2][2][kSixteen]) {
  const uint from = wide_weights(k);
  start_run(from);
  [[unroll]] for (uint r = 0u; r < 2u; ++r) {
    const uint point = side == 0u ? 1u + r : 3u * r;
    // The columns 0 to 3 around the pair, which has 1 and 2.
    f16vec2 c0[kWords], c1[kWords], c2[kWords], c3[kWords];
    load_acts(c1, point, 1u, pair + 1u);
    load_acts(c2, point, 0u, pair + 2u);
    if (r == 0u) bias16(s[r][0], from + 4u * kWideRun);
    else clear(s[r][0]);
    clear(s[r][1]);
    const uint first = 4u * r * kWords;
    [[unroll]] for (uint i = 0u; i < kWords; ++i)
      mul16(s[r][0], c2[i] + c1[i], next_block(from, first + i, kWideRun));
    [[unroll]] for (uint i = 0u; i < kWords; ++i)
      mul16(s[r][1], c2[i] - c1[i], next_block(from, first + kWords + i, kWideRun));
    cross16(s[r][0], s[r][1]);
    load_acts(c0, point, 0u, pair + 1u);
    load_acts(c3, point, 1u, pair + 2u);
    [[unroll]] for (uint i = 0u; i < kWords; ++i)
      mul16(s[r][0], c0[i] - c2[i], next_block(from, first + 2u * kWords + i, kWideRun));
    [[unroll]] for (uint i = 0u; i < kWords; ++i)
      mul16(s[r][1], c3[i] - c1[i], next_block(from, first + 3u * kWords + i, kWideRun));
  }
  // The points 1 and 2 of the first lane count for both rows, 0 and 3 of the other one for a row each.
  if (side == 0u) {
    cross16(s[0][0], s[1][0]);
    cross16(s[0][1], s[1][1]);
  }
}

void pass_sums(sum_t s[kSixteen], uint row, uint odd) {
  [[unroll]] for (uint e = 0u; e < 2u; ++e)
    acts[act_at(kSumsPlane + row, 2u * part + e, odd, pair + 2u)] =
        uvec4(packFloat2x16(rounded(s, 4u * e)), packFloat2x16(rounded(s, 4u * e + 1u)),
              packFloat2x16(rounded(s, 4u * e + 2u)), packFloat2x16(rounded(s, 4u * e + 3u)));
}

// The wide layer k, 0 to 2: rows y and y + 1.
void wide_layer(uint k, int y, bool rim) {
  sum_t own[2][kSixteen];
  {
    sum_t s[2][2][kSixteen];
    wide_sums(k, s);
    if (side == 0u) {
      [[unroll]] for (uint r = 0u; r < 2u; ++r) pass_sums(s[r][1], r, 1u);
      [[unroll]] for (uint r = 0u; r < 2u; ++r) own[r] = s[r][0];
    } else {
      [[unroll]] for (uint r = 0u; r < 2u; ++r) pass_sums(s[r][0], r, 0u);
      [[unroll]] for (uint r = 0u; r < 2u; ++r) own[r] = s[r][1];
    }
  }
  barrier();
  f16vec2 n[2][8];
  [[unroll]] for (uint r = 0u; r < 2u; ++r)
    [[unroll]] for (uint e = 0u; e < 2u; ++e) {
      const uvec4 more = acts[act_at(kSumsPlane + r, 2u * part + e, side, pair + 2u)];
      [[unroll]] for (uint i = 0u; i < 4u; ++i)
        n[r][4u * e + i] = max(rounded_sum(own[r], 4u * e + i, unpackFloat2x16(more[i])), f16vec2(0.0));
    }
  if (rim) keep_inside(n, y, left + int(2u * pair + side) - 1 - int(k));
  if (k < 2u) give_wide(held[1], n);
  else give_last(n);
}

#endif  // KIRARI_ARTCNN_WIDE_GLSL
