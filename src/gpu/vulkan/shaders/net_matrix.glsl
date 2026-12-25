// Matrices of 16 × 16 spread over a subgroup of 32 (net_conv_matrix_wino.glsl): VK_KHR_cooperative_matrix or,
// under KIRARI_MATRIX_EMULATED, the same operations on any device, for the parity tests on a CPU driver. A
// product takes float16 matrices; the sums are in float, or in float16 under KIRARI_MATRIX_ACC16.
//
// The includer declares scratch (shared, uvec4), weights (float16_t v[], tiles of 256) and B_COLS before it. A
// float16 matrix takes 32 uvec4 of scratch, a float matrix 64, one row after the other. MATRIX_LOAD and
// MATRIX_STORE take the scalar array of a buffer, of the matrix's type; stride: values from a row to the next.
#ifndef KIRARI_NET_MATRIX_GLSL
#define KIRARI_NET_MATRIX_GLSL

const uint MATRIX_LANES = 32u;

#ifdef KIRARI_MATRIX_ACC16
#define KIRARI_SUM float16_t
#else
#define KIRARI_SUM float
#endif

#ifndef KIRARI_MATRIX_EMULATED

#define MATRIX_GROUP gl_SubgroupID
#define MATRIX_LANE gl_SubgroupInvocationID
#define MatrixInput coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define MatrixWeights coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define MatrixSums coopmat<KIRARI_SUM, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define MatrixFloats coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define MatrixHalves coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
// The loop over the matrices of a sum of products.
#define KIRARI_PRODUCTS_LOOP [[unroll]]

// The values of a matrix that the invocation holds.
#define MATRIX_VALUES(m) uint((m).length())
#define MATRIX_VALUE(m, e) (m)[e]
#define MATRIX_LOAD(m, array, at, stride) coopMatLoad(m, array, at, stride, gl_CooperativeMatrixLayoutRowMajor);
#define MATRIX_STORE(m, array, at, stride) coopMatStore(m, array, at, stride, gl_CooperativeMatrixLayoutRowMajor);

MatrixInput matrix_input(uint at) {
  MatrixInput a;
  coopMatLoad(a, scratch, at, 2u, gl_CooperativeMatrixLayoutRowMajor);
  return a;
}
MatrixHalves matrix_from_scratch(uint at) {
  MatrixHalves h;
  coopMatLoad(h, scratch, at, 2u, gl_CooperativeMatrixLayoutRowMajor);
  return h;
}
void matrix_to_scratch(MatrixHalves h, uint at) {
  coopMatStore(h, scratch, at, 2u, gl_CooperativeMatrixLayoutRowMajor);
}
void matrix_floats_to_scratch(MatrixFloats f, uint at) {
  coopMatStore(f, scratch, at, 4u, gl_CooperativeMatrixLayoutRowMajor);
}
// The writes of the subgroup to scratch seen by all its invocations.
void matrix_barrier() {
  subgroupMemoryBarrierShared();
  subgroupBarrier();
}
// The direction of a coopMatLoad is a module constant.
MatrixWeights matrix_weights(uint tile) {
  MatrixWeights b;
  if (B_COLS == 1u) {
    coopMatLoad(b, weights.v, tile * 256u, 16u, gl_CooperativeMatrixLayoutColumnMajor);
  } else {
    coopMatLoad(b, weights.v, tile * 256u, 16u, gl_CooperativeMatrixLayoutRowMajor);
  }
  return b;
}
#define matrix_multiply_add(a, b, s) coopMatMulAdd(a, b, s)
#define matrix_sums(value) MatrixSums(value)
#define matrix_plus(s, t) ((s) + (t))
#define matrix_minus(s, t) ((s) - (t))
#define matrix_scaled(s, k) ((s) * KIRARI_SUM(k))
#define matrix_floats(s) MatrixFloats(s)

#else

#define MATRIX_GROUP (gl_LocalInvocationIndex / MATRIX_LANES)
#define MATRIX_LANE (gl_LocalInvocationIndex % MATRIX_LANES)
// The place of the matrix: a multiplication reads it there.
#define MatrixInput uint
#define MatrixWeights uint
// An invocation holds half a row: eight columns.
struct MatrixSums { KIRARI_SUM v[8]; };
struct MatrixFloats { float v[8]; };
struct MatrixHalves { float16_t v[8]; };
// Unrolled, a CPU driver takes minutes to compile the products.
#define KIRARI_PRODUCTS_LOOP [[dont_unroll]]

#define MATRIX_VALUES(m) 8u
#define MATRIX_VALUE(m, e) (m).v[e]
// The place of value e in an array whose rows are stride values apart.
#define MATRIX_PLACE(at, stride, e) ((at) + MATRIX_LANE / 2u * (stride) + MATRIX_LANE % 2u * 8u + (e))
#define MATRIX_LOAD(m, array, at, stride) \
  [[unroll]] for (uint e_ = 0u; e_ < 8u; ++e_) (m).v[e_] = array[MATRIX_PLACE(at, stride, e_)];
#define MATRIX_STORE(m, array, at, stride) \
  [[unroll]] for (uint e_ = 0u; e_ < 8u; ++e_) array[MATRIX_PLACE(at, stride, e_)] = (m).v[e_];

#define matrix_input(at) (at)
MatrixHalves matrix_from_scratch(uint at) {
  MatrixHalves h;
  const uvec4 row = scratch[at + MATRIX_LANE];
  [[unroll]] for (uint k = 0u; k < 4u; ++k) {
    const f16vec2 pair = unpackFloat2x16(row[k]);
    h.v[2u * k] = pair.x;
    h.v[2u * k + 1u] = pair.y;
  }
  return h;
}
void matrix_to_scratch(MatrixHalves h, uint at) {
  uvec4 row;
  [[unroll]] for (uint k = 0u; k < 4u; ++k) row[k] = packFloat2x16(f16vec2(h.v[2u * k], h.v[2u * k + 1u]));
  scratch[at + MATRIX_LANE] = row;
}
void matrix_floats_to_scratch(MatrixFloats f, uint at) {
  scratch[at + MATRIX_LANE * 2u] = floatBitsToUint(vec4(f.v[0], f.v[1], f.v[2], f.v[3]));
  scratch[at + MATRIX_LANE * 2u + 1u] = floatBitsToUint(vec4(f.v[4], f.v[5], f.v[6], f.v[7]));
}
void matrix_barrier() { barrier(); }

#define matrix_weights(tile) (tile)
MatrixSums matrix_multiply_add(uint a, uint b, MatrixSums s) {
  const uint row = MATRIX_LANE / 2u;
  const uint column = MATRIX_LANE % 2u * 8u;
  float sums[8];
  [[unroll]] for (uint e = 0u; e < 8u; ++e) sums[e] = float(s.v[e]);
  KIRARI_PRODUCTS_LOOP for (uint k = 0u; k < 16u; ++k) {
    const vec2 pair = unpackHalf2x16(scratch[a + row * 2u + k / 8u][k % 8u / 2u]);
    const float x = k % 2u == 0u ? pair.x : pair.y;
    [[unroll]] for (uint e = 0u; e < 8u; ++e) {
      const uint w = B_COLS == 1u ? (column + e) * 16u + k : k * 16u + column + e;
      sums[e] += x * float(weights.v[b * 256u + w]);
    }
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
MatrixFloats matrix_floats(MatrixSums s) {
  MatrixFloats f;
  [[unroll]] for (uint e = 0u; e < 8u; ++e) f.v[e] = float(s.v[e]);
  return f;
}

#endif
#endif  // KIRARI_NET_MATRIX_GLSL
