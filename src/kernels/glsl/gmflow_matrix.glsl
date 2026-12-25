// What the gmflow_*_matrix.comp kernels share: the transformer of GMFlow (gmflow.glsl) on the matrix units of
// NVIDIA's cards from Ampere on (backend/nets/gmfss/transformer_matrix.h: where they run, and the layouts).
//
// A subgroup of 32 lanes holds a matrix of 16 × 16 float16, eight values to a lane. What a lane loads for
// itself is stored in the order of the lanes (backend/net/matrix_lanes.h): one read of 16 bytes, where
// coopMatLoad reads a buffer value by value. The buffers are reached by address: a bound one costs four more
// instructions a read.
//
// A tile is 32 tokens side by side; a token, sixteen lines of eight float16 channels.
#ifndef KIRARI_GMFLOW_MATRIX_GLSL
#define KIRARI_GMFLOW_MATRIX_GLSL

#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_buffer_reference2 : require

layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Line { uvec4 v; };
layout(buffer_reference, std430, buffer_reference_align = 16) writeonly buffer LineOut { uvec4 v; };

#define TWO(i) [[unroll]] for (uint i = 0u; i < 2u; ++i)
#define FOUR(i) [[unroll]] for (uint i = 0u; i < 4u; ++i)
#define EIGHT(i) [[unroll]] for (uint i = 0u; i < 8u; ++i)

// --- The products of float16 ---

// By sixteen channels or, under KIRARI_MATRIX_EIGHT, by eight, a matrix being then two or four side by side: on
// Turing, NVIDIA's Vulkan driver writes the product of sixteen as an instruction that CUDA's compiler never
// emits there (HMMA.16816), whose sums take from time to time a value of another subgroup of the processor.
// OF_A (a factor A, the sums) and OF_B: the element e, 0 to 7, that a lane holds, the same in both forms.
#define MATRIX(T, M, N, USE) coopmat<T, gl_ScopeSubgroup, M, N, USE>
#ifndef KIRARI_MATRIX_EIGHT
#define FACTOR_A MATRIX(float16_t, 16, 16, gl_MatrixUseA)
#define FACTOR_B MATRIX(float16_t, 16, 16, gl_MatrixUseB)
#define SUMS(T) MATRIX(T, 16, 16, gl_MatrixUseAccumulator)
#define OF_A(m, e) m[e]
#define OF_B(m, e) m[e]
#define CLEAR(T, sums) sums = SUMS(T)(0.0);
#define ADD_PRODUCT(sums, a, b) sums = coopMatMulAdd(a, b, sums);
#define LOAD_B(b, array, at, stride) coopMatLoad(b, array, at, stride, gl_CooperativeMatrixLayoutRowMajor);
#define LOAD_COLUMNS(b, array, at, stride) \
  coopMatLoad(b, array, at, stride, gl_CooperativeMatrixLayoutColumnMajor);
#else
#define FACTOR_A MATRIX(float16_t, 16, 8, gl_MatrixUseA)[2]
#define FACTOR_B MATRIX(float16_t, 8, 8, gl_MatrixUseB)[4]
#define SUMS(T) MATRIX(T, 16, 8, gl_MatrixUseAccumulator)[2]
#define OF_A(m, e) m[(e) >> 1u & 1u][((e) >> 1u & 2u) + ((e) & 1u)]
#define OF_B(m, e) m[((e) & 2u) + ((e) >> 2u)][(e) & 1u]
#define CLEAR(T, sums) TWO(n_) sums[n_] = MATRIX(T, 16, 8, gl_MatrixUseAccumulator)(0.0);
#define ADD_PRODUCT(sums, a, b) \
  TWO(k_) TWO(n_) sums[n_] = coopMatMulAdd(a[k_], b[2u * k_ + n_], sums[n_]);
#define LOAD_B(b, array, at, stride)                                                           \
  TWO(k_) TWO(n_) coopMatLoad(b[2u * k_ + n_], array, (at) + k_ * 8u * (stride) + n_, stride, \
                              gl_CooperativeMatrixLayoutRowMajor);
#define LOAD_COLUMNS(b, array, at, stride)                                                     \
  TWO(k_) TWO(n_) coopMatLoad(b[2u * k_ + n_], array, (at) + n_ * 8u * (stride) + k_, stride, \
                              gl_CooperativeMatrixLayoutColumnMajor);
#endif

f16vec2 halves(uint v) {
  return unpackFloat2x16(v);
}

// The elements 0 to 7 of `to`, a factor A or B, are the eight halves of a line.
#define TILE(OF, to, line)                                \
  {                                                       \
    const uvec4 line_ = line;                             \
    EIGHT(e_) {                                           \
      const f16vec2 pair_ = halves(line_[e_ >> 1u]);      \
      OF(to, e_) = (e_ & 1u) == 0u ? pair_.x : pair_.y;   \
    }                                                     \
  }

// Four values times `by`, rounded to 8 bits: a half on top of 1.5 · 2^10 has the integer in its low byte.
uint bytes_of(f16vec2 a, f16vec2 b, float16_t by) {
  const uint low = packFloat2x16(fma(a, f16vec2(by), f16vec2(1536.0)));
  const uint high = packFloat2x16(fma(b, f16vec2(by), f16vec2(1536.0)));
  return (low & 0xFFu) | (low >> 8u & 0xFF00u) | (high << 16u & 0xFF0000u) | (high << 8u & 0xFF000000u);
}

// The keys of a tile (gmflow_keys_matrix.comp): 256 lines of values, then for each token what brings a score
// back to float, sixteen lines in the order of the lanes that hold the scores.
const uint kKeyLines = 272u, kScaleLines = 256u;

// What the subgroup has written to shared memory is there.
void settle() {
  subgroupMemoryBarrierShared();
  subgroupBarrier();
}

#endif  // KIRARI_GMFLOW_MATRIX_GLSL
