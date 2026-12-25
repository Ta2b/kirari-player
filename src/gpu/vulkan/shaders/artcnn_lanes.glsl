// ArtCNN in one dispatch (artcnn.comp): the products of the wide layers (artcnn_wide.glsl) by the lanes. Each
// of the two lanes of a pair of columns takes two of the vertical points for both columns, then passes the
// sums of the column that is not its own.
#ifndef KIRARI_ARTCNN_LANES_GLSL
#define KIRARI_ARTCNN_LANES_GLSL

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

// The two rows of the lane's column in the wide layer k, before their activation.
void wide_rows(uint k, out f16vec2 n[2][8]) {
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
  [[unroll]] for (uint r = 0u; r < 2u; ++r)
    [[unroll]] for (uint e = 0u; e < 2u; ++e) {
      const uvec4 more = acts[act_at(kSumsPlane + r, 2u * part + e, side, pair + 2u)];
      [[unroll]] for (uint i = 0u; i < 4u; ++i)
        n[r][4u * e + i] = rounded_sum(own[r], 4u * e + i, unpackFloat2x16(more[i]));
    }
}

#endif  // KIRARI_ARTCNN_LANES_GLSL
