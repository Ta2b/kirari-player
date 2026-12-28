// Matrices of 16 × 16 spread over a subgroup of 32 (net_conv_resident_matrix_f16.comp, net_conv_held_sums_f16.comp,
// the fused networks): VK_KHR_cooperative_matrix or, under KIRARI_MATRIX_EMULATED, the same operations on any
// device, for the parity tests on a CPU driver. A product takes float16 matrices; the sums are in float, or in
// float16 under KIRARI_MATRIX_ACC16. Under KIRARI_MATRIX_EIGHT, a matrix is two of 16 × 8 side by side, and a
// product four of eight inputs (net/matrix_form.h says for whom).
//
// The includer declares scratch (shared, uvec4), weights (float16_t v[], tiles of 256) and B_COLS before it. A
// float16 matrix takes 32 uvec4 of scratch, a float matrix 64, one row after the other; those of a product may
// have their rows further apart, MATRIX_INPUT_STRIDE uvec4 from one to the next, which the includer then
// defines. MATRIX_LOAD and MATRIX_STORE take the scalar array of a buffer, of the matrix's type; stride: values
// from a row to the next. Emulated, scratch may be a buffer: KIRARI_MATRIX_BUFFERED. Under MATRIX_WEIGHTS_BY_LANES, the
// tiles of the weights are stored in the order of the lanes (device/matrix_lanes.h): the includer reads its own part of
// each, for matrix_weights_of, and declares them value by value for the emulated form only.
#ifndef KIRARI_NET_MATRIX_GLSL
#define KIRARI_NET_MATRIX_GLSL

const uint MATRIX_LANES = 32u;
#ifndef MATRIX_INPUT_STRIDE
#define MATRIX_INPUT_STRIDE 2u
#endif
// Of the matrices of a product where they are emulated: MATRIX_INPUT_STRIDE, unless the includer makes them.
#ifndef MATRIX_PRODUCT_STRIDE
#define MATRIX_PRODUCT_STRIDE MATRIX_INPUT_STRIDE
#endif

#ifdef KIRARI_MATRIX_ACC16
#define KIRARI_SUM float16_t
#else
#define KIRARI_SUM float
#endif

#ifndef KIRARI_MATRIX_EMULATED

#define MATRIX_GROUP gl_SubgroupID
#define MATRIX_LANE gl_SubgroupInvocationID
// The loop over the matrices of a sum of products.
#define KIRARI_PRODUCTS_LOOP [[unroll]]
#define KIRARI_LOAD_ROWS(m, array, at, stride) \
  coopMatLoad(m, array, at, stride, gl_CooperativeMatrixLayoutRowMajor)
#define KIRARI_STORE_ROWS(m, array, at, stride) \
  coopMatStore(m, array, at, stride, gl_CooperativeMatrixLayoutRowMajor)

#ifndef KIRARI_MATRIX_EIGHT

#define MatrixInput coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define MatrixWeights coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define MatrixSums coopmat<KIRARI_SUM, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define MatrixFloats coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define MatrixHalves coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>

// The values of a matrix that the invocation holds.
#define MATRIX_VALUES(m) uint((m).length())
#define MATRIX_VALUE(m, e) (m)[e]
#define MATRIX_LOAD(m, array, at, stride) KIRARI_LOAD_ROWS(m, array, at, stride);
#define MATRIX_STORE(m, array, at, stride) KIRARI_STORE_ROWS(m, array, at, stride);
// The same in scratch, PER values to a uvec4.
#define KIRARI_FROM_SCRATCH(m, at, stride, PER) KIRARI_LOAD_ROWS(m, scratch, at, stride);
#define KIRARI_TO_SCRATCH(m, at, stride, PER) KIRARI_STORE_ROWS(m, scratch, at, stride);

// The tile of which the invocation has read its eight halves, and these halves.
MatrixWeights matrix_weights_of(uvec4 halves) {
  MatrixWeights b;
  [[unroll]] for (uint e = 0u; e < 8u; ++e) b[e] = unpackFloat2x16(halves[e / 2u])[e % 2u];
  return b;
}
uvec4 matrix_weights_halves(MatrixWeights b) {
  uvec4 halves;
  [[unroll]] for (uint e = 0u; e < 8u; e += 2u) halves[e / 2u] = packFloat2x16(f16vec2(b[e], b[e + 1u]));
  return halves;
}
#ifndef MATRIX_WEIGHTS_BY_LANES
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
#endif
#define matrix_multiply_add(a, b, s) coopMatMulAdd(a, b, s)
#define matrix_sums(value) MatrixSums(value)
#define matrix_plus(s, t) ((s) + (t))
#define matrix_minus(s, t) ((s) - (t))
#define matrix_scaled(s, k) ((s) * KIRARI_SUM(k))
#define matrix_floats(s) MatrixFloats(s)
#define matrix_input_plus(a, b) ((a) + (b))
#define matrix_input_minus(a, b) ((a) - (b))

#else

// What SPIR-V asks of a module with matrices; glslang says it by itself, but not when a structure holds them.
#pragma use_vulkan_memory_model

#define KIRARI_SIDES(type, use) coopmat<type, gl_ScopeSubgroup, 16, 8, use> side[2]
struct MatrixInput { KIRARI_SIDES(float16_t, gl_MatrixUseA); };
struct MatrixSums { KIRARI_SIDES(KIRARI_SUM, gl_MatrixUseAccumulator); };
struct MatrixFloats { KIRARI_SIDES(float, gl_MatrixUseAccumulator); };
struct MatrixHalves { KIRARI_SIDES(float16_t, gl_MatrixUseAccumulator); };
// [inputs / 8][outputs / 8]
struct MatrixWeights { coopmat<float16_t, gl_ScopeSubgroup, 8, 8, gl_MatrixUseB> part[4]; };

#define MATRIX_VALUES(m) 8u
// The value e of a lane in the matrix of 16 × 16 (device/matrix_lanes.h).
#define MATRIX_VALUE(m, e) (m).side[(e) >> 1u & 1u][((e) >> 1u & 2u) + ((e) & 1u)]
#define MATRIX_LOAD(m, array, at, stride)                    \
  {                                                          \
    KIRARI_LOAD_ROWS((m).side[0], array, at, stride);        \
    KIRARI_LOAD_ROWS((m).side[1], array, (at) + 8u, stride); \
  }
#define MATRIX_STORE(m, array, at, stride)                    \
  {                                                           \
    KIRARI_STORE_ROWS((m).side[0], array, at, stride);        \
    KIRARI_STORE_ROWS((m).side[1], array, (at) + 8u, stride); \
  }
#define KIRARI_FROM_SCRATCH(m, at, stride, PER)                      \
  {                                                                  \
    KIRARI_LOAD_ROWS((m).side[0], scratch, at, stride);              \
    KIRARI_LOAD_ROWS((m).side[1], scratch, (at) + 8u / PER, stride); \
  }
#define KIRARI_TO_SCRATCH(m, at, stride, PER)                         \
  {                                                                   \
    KIRARI_STORE_ROWS((m).side[0], scratch, at, stride);              \
    KIRARI_STORE_ROWS((m).side[1], scratch, (at) + 8u / PER, stride); \
  }

MatrixWeights matrix_weights_of(uvec4 halves) {
  MatrixWeights b;
  [[unroll]] for (uint p = 0u; p < 4u; ++p)
    [[unroll]] for (uint e = 0u; e < 2u; ++e) b.part[p][e] = unpackFloat2x16(halves[p / 2u + p % 2u * 2u])[e];
  return b;
}
uvec4 matrix_weights_halves(MatrixWeights b) {
  uvec4 halves;
  [[unroll]] for (uint p = 0u; p < 4u; ++p)
    halves[p / 2u + p % 2u * 2u] = packFloat2x16(f16vec2(b.part[p][0], b.part[p][1]));
  return halves;
}
#ifndef MATRIX_WEIGHTS_BY_LANES
MatrixWeights matrix_weights(uint tile) {
  MatrixWeights b;
  [[unroll]] for (uint p = 0u; p < 4u; ++p) {
    if (B_COLS == 1u) {
      coopMatLoad(b.part[p], weights.v, tile * 256u + p % 2u * 128u + p / 2u * 8u, 16u,
                  gl_CooperativeMatrixLayoutColumnMajor);
    } else {
      coopMatLoad(b.part[p], weights.v, tile * 256u + p / 2u * 128u + p % 2u * 8u, 16u,
                  gl_CooperativeMatrixLayoutRowMajor);
    }
  }
  return b;
}
#endif
MatrixSums matrix_multiply_add(MatrixInput a, MatrixWeights b, MatrixSums s) {
  [[unroll]] for (uint p = 0u; p < 4u; ++p) s.side[p % 2u] = coopMatMulAdd(a.side[p / 2u], b.part[p], s.side[p % 2u]);
  return s;
}
MatrixSums matrix_sums(float value) {
  MatrixSums s;
  s.side[0] = s.side[1] = coopmat<KIRARI_SUM, gl_ScopeSubgroup, 16, 8, gl_MatrixUseAccumulator>(value);
  return s;
}
MatrixSums matrix_plus(MatrixSums s, MatrixSums t) {
  [[unroll]] for (uint i = 0u; i < 2u; ++i) s.side[i] += t.side[i];
  return s;
}
MatrixSums matrix_minus(MatrixSums s, MatrixSums t) {
  [[unroll]] for (uint i = 0u; i < 2u; ++i) s.side[i] -= t.side[i];
  return s;
}
MatrixSums matrix_scaled(MatrixSums s, float k) {
  [[unroll]] for (uint i = 0u; i < 2u; ++i) s.side[i] = s.side[i] * KIRARI_SUM(k);
  return s;
}
MatrixFloats matrix_floats(MatrixSums s) {
  MatrixFloats f;
  [[unroll]] for (uint i = 0u; i < 2u; ++i)
    f.side[i] = coopmat<float, gl_ScopeSubgroup, 16, 8, gl_MatrixUseAccumulator>(s.side[i]);
  return f;
}
MatrixInput matrix_input_plus(MatrixInput a, MatrixInput b) {
  [[unroll]] for (uint i = 0u; i < 2u; ++i) a.side[i] += b.side[i];
  return a;
}
MatrixInput matrix_input_minus(MatrixInput a, MatrixInput b) {
  [[unroll]] for (uint i = 0u; i < 2u; ++i) a.side[i] -= b.side[i];
  return a;
}

#endif

MatrixInput matrix_input(uint at) {
  MatrixInput a;
  KIRARI_FROM_SCRATCH(a, at, MATRIX_INPUT_STRIDE, 8u)
  return a;
}
// The same, one row after the other.
MatrixInput matrix_input_packed(uint at) {
  MatrixInput a;
  KIRARI_FROM_SCRATCH(a, at, 2u, 8u)
  return a;
}
MatrixHalves matrix_from_scratch(uint at) {
  MatrixHalves h;
  KIRARI_FROM_SCRATCH(h, at, 2u, 8u)
  return h;
}
// The same, whose rows are those of a product: MATRIX_INPUT_STRIDE apart.
MatrixHalves matrix_halves_from_scratch(uint at) {
  MatrixHalves h;
  KIRARI_FROM_SCRATCH(h, at, MATRIX_INPUT_STRIDE, 8u)
  return h;
}
void matrix_to_scratch(MatrixHalves h, uint at) { KIRARI_TO_SCRATCH(h, at, 2u, 8u) }
#ifdef KIRARI_MATRIX_ACC16
void matrix_sums_to_scratch(MatrixSums m, uint at, uint stride) { KIRARI_TO_SCRATCH(m, at, stride, 8u) }
#endif
void matrix_floats_to_scratch(MatrixFloats f, uint at) { KIRARI_TO_SCRATCH(f, at, 4u, 4u) }
MatrixFloats matrix_floats_from_scratch(uint at) {
  MatrixFloats f;
  KIRARI_FROM_SCRATCH(f, at, 4u, 4u)
  return f;
}
// The writes of the subgroup to scratch seen by all its invocations.
void matrix_barrier() {
  subgroupMemoryBarrierShared();
  subgroupBarrier();
}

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
#define matrix_input_packed(at) (at)
MatrixHalves matrix_from_scratch(uint at, uint stride) {
  MatrixHalves h;
  const uvec4 row = scratch[at + MATRIX_LANE / 2u * stride + MATRIX_LANE % 2u];
  [[unroll]] for (uint k = 0u; k < 4u; ++k) {
    const f16vec2 pair = unpackFloat2x16(row[k]);
    h.v[2u * k] = pair.x;
    h.v[2u * k + 1u] = pair.y;
  }
  return h;
}
MatrixHalves matrix_from_scratch(uint at) { return matrix_from_scratch(at, 2u); }
MatrixHalves matrix_halves_from_scratch(uint at) { return matrix_from_scratch(at, MATRIX_INPUT_STRIDE); }
void matrix_to_scratch(MatrixHalves h, uint at) {
  uvec4 row;
  [[unroll]] for (uint k = 0u; k < 4u; ++k) row[k] = packFloat2x16(f16vec2(h.v[2u * k], h.v[2u * k + 1u]));
  scratch[at + MATRIX_LANE] = row;
}
#ifdef KIRARI_MATRIX_ACC16
void matrix_sums_to_scratch(MatrixSums m, uint at, uint stride) {
  uvec4 row;
  [[unroll]] for (uint k = 0u; k < 4u; ++k) row[k] = packFloat2x16(f16vec2(m.v[2u * k], m.v[2u * k + 1u]));
  scratch[at + MATRIX_LANE / 2u * stride + MATRIX_LANE % 2u] = row;
}
#endif
void matrix_floats_to_scratch(MatrixFloats f, uint at) {
  scratch[at + MATRIX_LANE * 2u] = floatBitsToUint(vec4(f.v[0], f.v[1], f.v[2], f.v[3]));
  scratch[at + MATRIX_LANE * 2u + 1u] = floatBitsToUint(vec4(f.v[4], f.v[5], f.v[6], f.v[7]));
}
MatrixFloats matrix_floats_from_scratch(uint at) {
  MatrixFloats f;
  [[unroll]] for (uint k = 0u; k < 2u; ++k) {
    const vec4 four = uintBitsToFloat(scratch[at + MATRIX_LANE * 2u + k]);
    [[unroll]] for (uint e = 0u; e < 4u; ++e) f.v[4u * k + e] = four[e];
  }
  return f;
}
void matrix_barrier() {
#ifdef KIRARI_MATRIX_BUFFERED
  memoryBarrierBuffer();
#endif
  barrier();
}

#define matrix_weights(tile) (tile)
// The place in a tile of the weight of the input `row` for the output `column`.
uint matrix_weight_at(uint row, uint column) {
#ifdef MATRIX_WEIGHTS_BY_LANES
  return (row % 8u / 2u + column % 8u * 4u) * 8u + row % 2u + row / 8u * 2u + column / 8u * 4u;
#else
  return B_COLS == 1u ? column * 16u + row : row * 16u + column;
#endif
}
MatrixSums matrix_multiply_add(uint a, uint b, MatrixSums s) {
  const uint row = MATRIX_LANE / 2u;
  const uint column = MATRIX_LANE % 2u * 8u;
  float sums[8];
  [[unroll]] for (uint e = 0u; e < 8u; ++e) sums[e] = float(s.v[e]);
  KIRARI_PRODUCTS_LOOP for (uint k = 0u; k < 16u; ++k) {
    const vec2 pair = unpackHalf2x16(scratch[a + row * MATRIX_PRODUCT_STRIDE + k / 8u][k % 8u / 2u]);
    const float x = k % 2u == 0u ? pair.x : pair.y;
    [[unroll]] for (uint e = 0u; e < 8u; ++e)
      sums[e] += x * float(weights.v[b * 256u + matrix_weight_at(k, column + e)]);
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
