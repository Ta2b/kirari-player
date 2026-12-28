// Products of matrices of 16 × 16 whose columns are pixels: sums (outputs × pixels) = weights (outputs × inputs) ×
// values (inputs × pixels), spread over a subgroup of 32 (net_conv_matrix_wino.glsl). The lane l takes out of the
// sums the outputs 8 (l / 16) to 8 (l / 16) + 7 of the pixel l % 16: eight channels that follow each other in a
// tensor by packs, one read or one write. Mesa's RADV spreads a matrix so on RDNA 4: under COLUMNS_HELD the lane
// finds them in its registers; otherwise they go through shared memory, by a store in columns that every driver
// allows. Vulkan promises nothing of the first: the duel compares each kernel with the reference.
//
// Under KIRARI_MATRIX_EMULATED, the same products written out, on any device, for the parity tests on a CPU driver.
//
// The includer declares scratch (shared, uvec4), weights (float16_t v[], tiles of 256 by rows of outputs), bias (float
// v[], sixteen identical rows) and COLUMNS_HELD before it. A matrix takes 32 uvec4 of scratch, a pixel after the other;
// MATRIX_VALUES_STRIDE says how many lie from a pixel of the values to the next, where they are not alone there.
#ifndef KIRARI_NET_MATRIX_COLUMNS_GLSL
#define KIRARI_NET_MATRIX_COLUMNS_GLSL

const uint MATRIX_LANES = 32u;
#ifndef MATRIX_VALUES_STRIDE
#define MATRIX_VALUES_STRIDE 2u
#endif

#ifdef KIRARI_MATRIX_ACC16
#define KIRARI_SUM float16_t
#else
#define KIRARI_SUM float
#endif

#ifndef KIRARI_MATRIX_EMULATED

#ifndef MATRIX_GROUP
#define MATRIX_GROUP gl_SubgroupID
#endif
#define MATRIX_LANE gl_SubgroupInvocationID
// The loop over the matrices of a sum of products.
#define KIRARI_PRODUCTS_LOOP [[unroll]]

#define MatrixWeights coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define MatrixValues coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define MatrixSums coopmat<KIRARI_SUM, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define MatrixFloats coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define MatrixHalves coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>

MatrixWeights matrix_weights(uint tile) {
  MatrixWeights w;
  coopMatLoad(w, weights.v, tile * 256u, 16u, gl_CooperativeMatrixLayoutRowMajor);
  return w;
}
MatrixValues matrix_values(uint at) {
  MatrixValues x;
  coopMatLoad(x, scratch, at, MATRIX_VALUES_STRIDE, gl_CooperativeMatrixLayoutColumnMajor);
  return x;
}
#define matrix_multiply_add(w, x, s) coopMatMulAdd(w, x, s)
#define matrix_sums(value) MatrixSums(value)
#define matrix_plus(s, t) ((s) + (t))
#define matrix_minus(s, t) ((s) - (t))
#define matrix_scaled(s, k) ((s) * KIRARI_SUM(k))
#define MATRIX_SUM(s, e) (s)[e]

#else

#ifndef MATRIX_GROUP
#define MATRIX_GROUP (gl_LocalInvocationIndex / MATRIX_LANES)
#endif
#define MATRIX_LANE (gl_LocalInvocationIndex % MATRIX_LANES)
// Unrolled, a CPU driver takes minutes to compile the products.
#define KIRARI_PRODUCTS_LOOP [[dont_unroll]]

// The place of the matrix: a multiplication reads it there.
#define MatrixWeights uint
#define MatrixValues uint
struct MatrixSums { KIRARI_SUM v[8]; };

#define matrix_weights(tile) (tile)
#define matrix_values(at) (at)
MatrixSums matrix_multiply_add(uint w, uint x, MatrixSums s) {
  float sums[8];
  [[unroll]] for (uint e = 0u; e < 8u; ++e) sums[e] = float(s.v[e]);
  KIRARI_PRODUCTS_LOOP for (uint k = 0u; k < 16u; ++k) {
    const uvec4 pack = scratch[x + MATRIX_LANE % 16u * MATRIX_VALUES_STRIDE + k / 8u];
    const float value = unpackHalf2x16(pack[k % 8u / 2u])[k % 2u];
    [[unroll]] for (uint e = 0u; e < 8u; ++e)
      sums[e] += value * float(weights.v[w * 256u + (MATRIX_LANE / 16u * 8u + e) * 16u + k]);
  }
  [[unroll]] for (uint e = 0u; e < 8u; ++e) s.v[e] = KIRARI_SUM(sums[e]);
  return s;
}
MatrixSums matrix_sums(float value) {
  MatrixSums s;
  [[unroll]] for (uint e = 0u; e < 8u; ++e) s.v[e] = KIRARI_SUM(value);
  return s;
}
MatrixSums matrix_plus(MatrixSums s, MatrixSums t) {
  [[unroll]] for (uint e = 0u; e < 8u; ++e) s.v[e] += t.v[e];
  return s;
}
MatrixSums matrix_minus(MatrixSums s, MatrixSums t) {
  [[unroll]] for (uint e = 0u; e < 8u; ++e) s.v[e] -= t.v[e];
  return s;
}
MatrixSums matrix_scaled(MatrixSums s, float k) {
  [[unroll]] for (uint e = 0u; e < 8u; ++e) s.v[e] *= KIRARI_SUM(k);
  return s;
}
#define MATRIX_SUM(s, e) (s).v[e]

#endif

// The pixel of a lane, which half of its sixteen outputs it has, and their place in a matrix of scratch.
#define MATRIX_PIXEL (MATRIX_LANE % 16u)
#define MATRIX_HALF (MATRIX_LANE / 16u)
#define MATRIX_LINE (MATRIX_PIXEL * 2u + MATRIX_HALF)

// The eight biases of the lane, among those from first on.
void lane_bias(uint first, out vec2 pairs[4]) {
  const uint at = first + (MATRIX_GROUP * 2u + MATRIX_HALF) * 8u;
  [[unroll]] for (uint k = 0u; k < 4u; ++k) pairs[k] = vec2(bias.v[at + 2u * k], bias.v[at + 2u * k + 1u]);
}

// The eight outputs of the lane, bias added, in float16. at: a matrix of scratch that nothing else reads, for those
// that go through it; first, row: the biases of the whole matrix, and from one of its pixels to the next.
void lane_outputs(MatrixSums s, vec2 own_bias[4], uint first, uint row, uint at, out f16vec2 pairs[4]) {
#ifndef KIRARI_MATRIX_EMULATED
  if (COLUMNS_HELD == 0u) {
    MatrixFloats base;
    coopMatLoad(base, bias.v, first + MATRIX_GROUP * 16u, row, gl_CooperativeMatrixLayoutColumnMajor);
    const MatrixHalves h = MatrixHalves(MatrixFloats(s) + base);
    coopMatStore(h, scratch, at, 2u, gl_CooperativeMatrixLayoutColumnMajor);
    subgroupMemoryBarrierShared();
    subgroupBarrier();
    const uvec4 line = scratch[at + MATRIX_LINE];
    [[unroll]] for (uint k = 0u; k < 4u; ++k) pairs[k] = unpackFloat2x16(line[k]);
    return;
  }
#endif
  [[unroll]] for (uint k = 0u; k < 4u; ++k)
    pairs[k] = f16vec2(vec2(MATRIX_SUM(s, 2u * k), MATRIX_SUM(s, 2u * k + 1u)) + own_bias[k]);
}

#endif  // KIRARI_NET_MATRIX_COLUMNS_GLSL
