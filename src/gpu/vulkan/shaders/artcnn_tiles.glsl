// ArtCNN in one dispatch (artcnn.comp): the products of the wide layers (artcnn_wide.glsl) by the matrix units
// of the card, through VK_KHR_cooperative_matrix. A tile takes the channels of kTileRows pairs of columns at
// one of the sixteen points; a subgroup makes all the points of the same pairs, for kTileCols channels, hence
// kTileRows · kTileCols / 8 lanes. The sums go through the shared memory, where each lane takes those of its
// column: which lane holds what of a tile is not known.
#ifndef KIRARI_ARTCNN_TILES_GLSL
#define KIRARI_ARTCNN_TILES_GLSL

layout(constant_id = 3) const uint kTileRows = 16u;   // pairs of columns
layout(constant_id = 4) const uint kTileInner = 16u;  // channels read
layout(constant_id = 5) const uint kTileCols = 16u;   // channels made
// The weights of sixteen channels read by sixteen made: by channel read, or by channel made (column-major) for
// the cards whose lanes read a column each (Radeon).
layout(constant_id = 6) const int kWeightsOrder = gl_CooperativeMatrixLayoutRowMajor;
const uint kInners = kChannels / kTileInner;

#if defined(KIRARI_ARTCNN_DOT2) || defined(KIRARI_ARTCNN_F32)
#define tile_sum_t float
#else
#define tile_sum_t float16_t
#endif
#define tile_acts coopmat<float16_t, gl_ScopeSubgroup, kTileRows, kTileInner, gl_MatrixUseA>
#define tile_weights coopmat<float16_t, gl_ScopeSubgroup, kTileInner, kTileCols, gl_MatrixUseB>
#define tile_sums coopmat<tile_sum_t, gl_ScopeSubgroup, kTileRows, kTileCols, gl_MatrixUseAccumulator>
#define tile_rounded coopmat<float16_t, gl_ScopeSubgroup, kTileRows, kTileCols, gl_MatrixUseAccumulator>

void load_acts(out tile_acts a, uint point, uint inner, uint odd, uint slot) {
  coopMatLoad(a, acts, act_at(point, inner * kTileInner / 8u, odd, slot), kPitch,
              gl_CooperativeMatrixLayoutRowMajor);
}
void load_weights(out tile_weights w, uint from, uint point, uint inner, uint eight) {
  const uint read = inner * kTileInner, more = read % 16u;
  const bool columns = kWeightsOrder == gl_CooperativeMatrixLayoutColumnMajor;
  const uint at = columns ? 16u * (eight % 2u) + more / 8u : 2u * more + eight % 2u;
  coopMatLoad(w, weights.w, from + 2u * (point * kChannels + read - more) + at, 2u, kWeightsOrder);
}
void store_sums(tile_sums s, uint row, uint eight, uint odd, uint slot) {
  coopMatStore(tile_rounded(s), acts, act_at(kSumsPlane + row, eight, odd, slot), kPitch,
               gl_CooperativeMatrixLayoutRowMajor);
}

// Adds the products at a vertical point to the sums of the first and of the second column. from: its weights,
// the four horizontal points one after the other (nets/artcnn/pack.cpp); eight: the first eight channels made;
// slot: of the first pair.
void add_point(uint point, uint from, uint eight, uint slot, inout tile_sums s1, inout tile_sums s2) {
  // The columns 0 to 3 around a pair, which has 1 and 2.
  tile_acts c1[kInners];
  tile_acts c2[kInners];
  tile_sums sum = tile_sums(0.0);
  tile_sums less = tile_sums(0.0);
  [[unroll]] for (uint i = 0u; i < kInners; ++i) {
    load_acts(c1[i], point, i, 1u, slot - 1u);
    load_acts(c2[i], point, i, 0u, slot);
    tile_weights w;
    load_weights(w, from, 0u, i, eight);
    sum = coopMatMulAdd(c2[i] + c1[i], w, sum);
    load_weights(w, from, 1u, i, eight);
    less = coopMatMulAdd(c2[i] - c1[i], w, less);
  }
  s1 = s1 + (sum + less);
  s2 = s2 + (sum - less);
  [[unroll]] for (uint i = 0u; i < kInners; ++i) {
    tile_acts c0;
    tile_acts c3;
    load_acts(c0, point, i, 0u, slot - 1u);
    load_acts(c3, point, i, 1u, slot);
    tile_weights w;
    load_weights(w, from, 2u, i, eight);
    s1 = coopMatMulAdd(c0 - c2[i], w, s1);
    load_weights(w, from, 3u, i, eight);
    s2 = coopMatMulAdd(c3 - c1[i], w, s2);
  }
}

// The two rows of the lane's column in the wide layer k, before their activation.
void wide_rows(uint k, out f16vec2 n[2][8]) {
  {
    const uint across = kPairs / kTileRows, slot = gl_SubgroupID % across * kTileRows + 2u;
    const uint eight = gl_SubgroupID / across * (kTileCols / 8u);
    // By vertical point, 1 and 2 for a role, 0 and 3 for the next one.
    const uint size = 8u * kChannels, near = eight / 2u * 2u * kRoleSize + k * kWideSize;
    const uint far = near + kRoleSize;
    // The points 1 and 2 count for both rows, 0 and 3 for a row each.
    tile_sums a1 = tile_sums(0.0);
    tile_sums a2 = tile_sums(0.0);
    tile_sums b1 = tile_sums(0.0);
    tile_sums b2 = tile_sums(0.0);
    add_point(1u, near, eight, slot, a1, a2);
    add_point(2u, near + size, eight, slot, b1, b2);
    tile_sums s1 = a1 + b1;
    tile_sums s2 = a2 + b2;
    b1 = a1 - b1;
    b2 = a2 - b2;
    add_point(0u, far, eight, slot, s1, s2);
    add_point(3u, far + size, eight, slot, b1, b2);
    store_sums(s1, 0u, eight, 0u, slot);
    store_sums(s2, 0u, eight, 1u, slot);
    store_sums(b1, 1u, eight, 0u, slot);
    store_sums(b2, 1u, eight, 1u, slot);
  }
  barrier();
  const uint bias = 2u * part * kRoleSize + k * kWideSize + 4u * kWideRun;
  [[unroll]] for (uint e = 0u; e < 2u; ++e) {
    const uvec4 b = weights.w[bias + e];
    [[unroll]] for (uint r = 0u; r < 2u; ++r) {
      const uvec4 sum = acts[act_at(kSumsPlane + r, 2u * part + e, side, pair + 2u)];
      [[unroll]] for (uint i = 0u; i < 4u; ++i)
        n[r][4u * e + i] = unpackFloat2x16(sum[i]) + unpackFloat2x16(b[i]);
    }
  }
}

#endif  // KIRARI_ARTCNN_TILES_GLSL
