// The kernels of ArtCNN for matrix units (artcnn_matrix_c16.comp, artcnn_matrix_c32.comp): the frame, the
// matrices, and what a lane has of them.
//
// They are for NVIDIA's driver: which components of a matrix a lane holds is not in the specification, and
// those written here are that driver's. The backend checks the image on the card before such a kernel serves
// (nets/artcnn/engine.h).
//
// The kernel gives kActs first, the places of its activations in shared memory.
#ifndef KIRARI_ARTCNN_MATRIX_GLSL
#define KIRARI_ARTCNN_MATRIX_GLSL

#define TWO(i) [[unroll]] for (uint i = 0u; i < 2u; ++i)
#define EACH(i, n) [[unroll]] for (uint i = 0u; i < n; ++i)

layout(push_constant) uniform Frame {
  int height;
  int width;                    // even, and that of a strip at least
  int rows;                     // of a piece, for the kernel without matrices
  float luma_r, luma_g, luma_b;
  float red;                    // green = luma + red · (R' − luma) + blue · (B' − luma)
  float blue;
  float low;                    // bounds of the enlarged luma: 0 and 1 here, whatever these two say
  float high;
} frame;

// The compiler of the card makes a branch of a choice between two values that it has to compute, not of these.
uint pick(bool which, uint a, uint b) {
  return mix(b, a, which);
}

// --- Matrices ---

// Sixteen inputs of sixteen pairs of columns, and what they weigh in eight outputs: a matrix each, or two of
// eight inputs. On Turing a product of sixteen inputs gives a wrong value now and then, one of eight never
// (nets/artcnn/plan.cpp).
#ifndef KIRARI_ARTCNN_INPUTS
#error "KIRARI_ARTCNN_INPUTS, the inputs of a product (8 or 16), is given at compile time"
#endif
const uint kParts = 16u / KIRARI_ARTCNN_INPUTS;
struct Acts {
  coopmat<float16_t, gl_ScopeSubgroup, 16, KIRARI_ARTCNN_INPUTS, gl_MatrixUseA> part[kParts];
};
struct Taps {
  coopmat<float16_t, gl_ScopeSubgroup, KIRARI_ARTCNN_INPUTS, 8, gl_MatrixUseB> part[kParts];
};
#define Sums coopmat<float16_t, gl_ScopeSubgroup, 16, 8, gl_MatrixUseAccumulator>

Acts no_acts() {
  Acts m;
  EACH(p, kParts) m.part[p] = coopmat<float16_t, gl_ScopeSubgroup, 16, KIRARI_ARTCNN_INPUTS, gl_MatrixUseA>(0.0);
  return m;
}
Acts plus(Acts a, Acts b) {
  EACH(p, kParts) a.part[p] = a.part[p] + b.part[p];
  return a;
}
Acts minus(Acts a, Acts b) {
  EACH(p, kParts) a.part[p] = a.part[p] - b.part[p];
  return a;
}
// By one of the two matrices of inputs, for the products of other sums to come in between.
Sums product(Acts x, Taps w, const uint p, Sums s) {
  return coopMatMulAdd(x.part[p], w.part[p], s);
}
Sums product(Acts x, Taps w, Sums s) {
  EACH(p, kParts) s = coopMatMulAdd(x.part[p], w.part[p], s);
  return s;
}

// By output: put together from what a lane reads of them, the driver would copy them before each product.
layout(std430, binding = 2) readonly buffer Weights { uvec4 w[]; } weights;
void load_taps(out Taps m, uint number) {
  EACH(p, kParts)
    coopMatLoad(m.part[p], weights.w, 16u * number + p, 2u, gl_CooperativeMatrixLayoutColumnMajor);
}
// The same for the sixteen pairs.
void load_bias(out Sums m, uint number, uint eight) {
  coopMatLoad(m, weights.w, 16u * number + eight, 2u, gl_CooperativeMatrixLayoutRowMajor);
}

// --- Lanes ---

uint lane;  // among the 32 of the subgroup

// A lane has words of two columns of a matrix. With sixteen columns, the word j is in the row (lane / 4) +
// 8 (j / 2), from the column 2 (lane % 4) + 8 (j % 2) on; with eight, in the row (lane / 4) + 8 j.
uint word(Sums m, uint j) {
  return packFloat2x16(f16vec2(m[2u * j], m[2u * j + 1u]));
}
f16vec2 both(Sums m, uint j) {
  return f16vec2(m[2u * j], m[2u * j + 1u]);
}
void set_word(inout Sums m, uint j, uint v) {
  const f16vec2 h = unpackFloat2x16(v);
  m[2u * j] = h.x;
  m[2u * j + 1u] = h.y;
}
uint part_of(uint j) {
  return kParts == 2u ? j & 1u : 0u;
}
uint column_of(uint j) {
  return kParts == 2u ? j & 2u : 2u * j;
}
uint word(Acts m, uint j) {
  return packFloat2x16(f16vec2(m.part[part_of(j)][column_of(j)], m.part[part_of(j)][column_of(j) + 1u]));
}
void set_word(inout Acts m, uint j, uint v) {
  const f16vec2 h = unpackFloat2x16(v);
  m.part[part_of(j)][column_of(j)] = h.x;
  m.part[part_of(j)][column_of(j) + 1u] = h.y;
}

// --- Activations ---

// By sixteen channels of a pixel, those of a pair of columns next to each other. A pair has seventeen places:
// the eight rows that a load takes are then on banks of their own.
const uint kPlaces = 17u;
shared uvec4 acts[kActs];

void load_acts(out Acts m, uint at) {
  EACH(p, kParts) coopMatLoad(m.part[p], acts, at + p, kPlaces, gl_CooperativeMatrixLayoutRowMajor);
}
// Twice the positive sums of a column of the pairs, from the place `at` on; zeros where `keep` is, by half of
// the pairs. As z + |z|, the weights being halved: two additions less than a maximum on the cards that have
// none in float16. A lane gives the channels c, c + 1, c + 8 and c + 9 of a pixel, next to each other: the
// weights that read them are in this order (nets/artcnn/pack_matrix.cpp).
void store(Sums m[2], uint at, uint keep[2]) {
  TWO(t) EACH(i, 4u) m[t][i] += abs(m[t][i]);
  TWO(h) {
    const uint to = at + kPlaces * ((lane >> 2u) + 8u * h) + (lane >> 1u & 1u);
    TWO(t) acts[to][2u * (lane & 1u) + t] = word(m[t], h) & keep[h];
  }
}

#endif  // KIRARI_ARTCNN_MATRIX_GLSL
