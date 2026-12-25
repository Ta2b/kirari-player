// Products of 16 × 16 weights by 16 inputs of eight cells, each lane of a subgroup of 32 filling and emptying its
// own share of the matrices, without a trip through shared memory: VK_KHR_cooperative_matrix as NVIDIA's cards
// spread it over their lanes. Another card may spread the elements otherwise: the autotuner compares the output with
// the reference kernel's before it takes a kernel that relies on them (tune/autotune.h).
//
// Lane l holds, with b = l / 4 and c = l % 4:
//   of the weights, the outputs b and b + 8, from the inputs 2 c, 2 c + 1, 2 c + 8 and 2 c + 9;
//   of the inputs, those four channels at the cell b;
//   of the sums, the outputs b and b + 8 at the cells 2 c and 2 c + 1.
//
// Three forms (net/matrix_form.h). A matrix of sixteen inputs; under KIRARI_MATRIX_EIGHT, two of eight, LANE_HALVES
// for the weights and for the inputs of a product; under KIRARI_MATRIX_EMULATED, the same operations on any device,
// for the parity tests on a CPU driver: a lane computes its four sums alone, from the buffer of the weights and from
// what the eight lanes of its two cells hold of the inputs, its views. Elsewhere a lane has one view, its own.
//
// The includer declares weights before it, uvec4 v[], a lane's share of a matrix in each: [matrix][lane]; and
// KIRARI_LANE_SUM, float, if its sums are not in float16.
#ifndef KIRARI_NET_MATRIX_LANES_GLSL
#define KIRARI_NET_MATRIX_LANES_GLSL

#ifndef KIRARI_LANE_SUM
#define KIRARI_LANE_SUM float16_t
#endif

#ifndef KIRARI_MATRIX_EMULATED

#define LANE_TEAM gl_SubgroupID
#define LANE gl_SubgroupInvocationID
// What a lane does for each of its views, view.
const uint LANE_VIEWS = 1u, view = 0u;
#define LANE_EACH_VIEW
uint lane_of(const uint view_) { return LANE; }

#ifdef KIRARI_MATRIX_EIGHT
const uint LANE_HALVES = 2u;
#define LaneWeights coopmat<float16_t, gl_ScopeSubgroup, 16, 8, gl_MatrixUseA>
#define LaneInputs coopmat<float16_t, gl_ScopeSubgroup, 8, 8, gl_MatrixUseB>
#else
const uint LANE_HALVES = 1u;
#define LaneWeights coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define LaneInputs coopmat<float16_t, gl_ScopeSubgroup, 16, 8, gl_MatrixUseB>
#endif
#define LaneSums coopmat<KIRARI_LANE_SUM, gl_ScopeSubgroup, 16, 8, gl_MatrixUseAccumulator>
#define LANE_VALUE(m, e) (m)[e]
#define LANE_MULTIPLY_ADD(w, x, sums) coopMatMulAdd(w, x, sums)
// Sums at zero, a zero that the compiler does not know: before a product whose sums start from a known one, NVIDIA's
// compiler copies the four registers of the weights and waits for them.
#define LANE_ZERO(unknown_zero) LaneSums(unpackFloat2x16(unknown_zero).x)

// The weights of the matrix from, held at i. Of sixteen inputs, the words are in the order of the four registers of
// the instruction: the first inputs of both outputs, then those eight further. In the order of the elements, the
// compiler copies them before each product.
#ifdef KIRARI_MATRIX_EIGHT
#define LANE_HOLD(held, i, from)                                                         \
  {                                                                                      \
    const uvec4 words_ = weights.v[(from) * 32u + LANE];                                 \
    [[unroll]] for (uint e_ = 0u; e_ < 8u; ++e_) {                                       \
      const f16vec2 pair_ = unpackFloat2x16(words_[e_ / 2u]);                            \
      LANE_VALUE(held[2u * (i) + e_ / 4u], e_ % 4u) = e_ % 2u == 0u ? pair_.x : pair_.y; \
    }                                                                                    \
  }
#else
#define LANE_HOLD(held, i, from)                                          \
  {                                                                       \
    const uvec4 words_ = weights.v[(from) * 32u + LANE];                  \
    [[unroll]] for (uint e_ = 0u; e_ < 8u; ++e_) {                        \
      const f16vec2 pair_ = unpackFloat2x16(words_[e_ / 4u + (e_ & 2u)]); \
      LANE_VALUE(held[i], e_) = e_ % 2u == 0u ? pair_.x : pair_.y;        \
    }                                                                     \
  }
#endif
// The inputs i, for a view: a, the channels 2 c and 2 c + 1, and b, those eight further.
#ifdef KIRARI_MATRIX_EIGHT
#define LANE_FILL(inputs, i, a, b)               \
  {                                              \
    const f16vec2 a_ = (a), b_ = (b);            \
    LANE_VALUE(inputs[2u * (i)], 0) = a_.x;      \
    LANE_VALUE(inputs[2u * (i)], 1) = a_.y;      \
    LANE_VALUE(inputs[2u * (i) + 1u], 0) = b_.x; \
    LANE_VALUE(inputs[2u * (i) + 1u], 1) = b_.y; \
  }
#else
#define LANE_FILL(inputs, i, a, b)    \
  {                                   \
    const f16vec2 a_ = (a), b_ = (b); \
    LANE_VALUE(inputs[i], 0) = a_.x;  \
    LANE_VALUE(inputs[i], 1) = a_.y;  \
    LANE_VALUE(inputs[i], 2) = b_.x;  \
    LANE_VALUE(inputs[i], 3) = b_.y;  \
  }
#endif

#else

#define LANE_TEAM (gl_LocalInvocationIndex / 32u)
#define LANE (gl_LocalInvocationIndex % 32u)
const uint LANE_VIEWS = 8u;
#define LANE_EACH_VIEW [[dont_unroll]] for (uint view = 0u; view < LANE_VIEWS; ++view)
// The lane that holds inputs of the cell 2 c + view / 4.
uint lane_of(const uint view_) { return (2u * (LANE % 4u) + view_ / 4u) * 4u + view_ % 4u; }

const uint LANE_HALVES = 1u;
#define LaneWeights uint  // the rank of the matrix: a product reads it in its buffer
struct LaneInputs { f16vec4 v[LANE_VIEWS]; };
struct LaneSums { KIRARI_LANE_SUM v[4]; };
#define LANE_VALUE(m, e) (m).v[e]
#define LANE_ZERO(unknown_zero) LaneSums(KIRARI_LANE_SUM[4](0.0hf, 0.0hf, 0.0hf, 0.0hf))
#define LANE_HOLD(held, i, from) held[i] = from;
#define LANE_FILL(inputs, i, a, b) inputs[i].v[view] = f16vec4(a, b);

LaneSums LANE_MULTIPLY_ADD(uint matrix, LaneInputs x, LaneSums sums) {
  float sum[4];
  [[unroll]] for (uint e = 0u; e < 4u; ++e) sum[e] = float(sums.v[e]);
  [[dont_unroll]] for (uint c = 0u; c < 4u; ++c) {
    const uvec4 words = weights.v[matrix * 32u + LANE / 4u * 4u + c];
    [[unroll]] for (uint e = 0u; e < 4u; ++e) {  // the output e / 2, the cell e % 2
      const vec4 weight = vec4(unpackHalf2x16(words[e / 2u]), unpackHalf2x16(words[e / 2u + 2u]));
      sum[e] += dot(weight, vec4(x.v[e % 2u * 4u + c]));
    }
  }
  [[unroll]] for (uint e = 0u; e < 4u; ++e) sums.v[e] = KIRARI_LANE_SUM(sum[e]);
  return sums;
}

#endif

// The sums of an output of the lane, b or b + 8, at its two cells.
#define LANE_OUTPUT(m, second) \
  ((second) == 0u ? f16vec2(LANE_VALUE(m, 0), LANE_VALUE(m, 1)) : f16vec2(LANE_VALUE(m, 2), LANE_VALUE(m, 3)))

#endif
