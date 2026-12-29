// The encoder of an image in one launch, on cooperative matrices of 16 × 16 × 16 with float16 sums, in the order of
// work of gpu/nvidia/kernels/conv/encoder.cuh (rife_fused_encode_rows.comp, tfix_fused_encode_rows.comp): a 3 × 3 Conv
// of stride 2 from the three colours to sixteen channels, two 3 × 3 that keep them, each followed by a LeakyRelu, then
// the network's own last layer; and the texels of the image itself, unless KIRARI_ENCODE_NO_COLOURS says that another
// kernel makes them. Between two layers, only a few rows exist, in the shared memory of a group.
//
// The features are cut in strips of USEFUL columns, that a group makes with some more on each side: a layer loses one
// there. The rows of all the strips follow each other in one list, below a row of zeros at the top of each, which is
// what a layer reads outside the image. A group takes its share of this list, one row per step: the first layer makes
// row v, the second one row v - 2, the third one row v - 4, and the last one takes row v - 5, each from what the step
// before left. One barrier ends a step.
//
// A row of inputs is read once: its products go at once to the three rows of outputs that it serves, of which two go on
// in registers, like the weights. Every subgroup makes sixteen columns of the four layers.
//
// The includer first gives CORNERS, 1 if the last layer gives the corners between the features, from the one before the
// first feature on, 0 if it gives the features; LAST_TILES, the tiles of its weights that the registers keep; LAST_SIZE,
// the uvec4 that a subgroup shares for this layer in a step, 32 at least; LAST_STEPS, the steps from the one where the
// first layer makes a row to the one that writes what the last layer makes of it. Then the layer itself: begin_last,
// take_row and write_last.
#ifndef KIRARI_FUSED_ENCODE_ROWS_GLSL
#define KIRARI_FUSED_ENCODE_ROWS_GLSL

#include "ten_bits.glsl"

layout(constant_id = 1) const uint B_COLS = 0;     // 1: the tiles of the weights stored in columns
layout(constant_id = 2) const uint kHalfSize = 0;  // 1: the network reads the image with its pixels averaged by fours

// The image, three planes of halves, with an even number of them to a row: two pixels to a word.
layout(std430, binding = 0) readonly buffer Image { uint v[]; } image_pairs;
// The tiles of the weights, [input][output]: three for the first layer, one per row of the image, with the inputs of
// put_pixels; nine for each of the next two, by taps; then those of the last one.
layout(std430, binding = 1) readonly buffer Weights { float16_t v[]; } weights;
// The biases, sixteen per layer, then the slope of the LeakyRelu, between 0 and 1.
layout(std430, binding = 2) readonly buffer Bias { float v[]; } bias;
#ifndef KIRARI_ENCODE_NO_COLOURS
layout(r32ui, binding = 3) writeonly uniform uimage2D colours;  // read back as A2B10G10R10
#endif

layout(push_constant) uniform Push {
  int height;  // of the image that the network reads, even
  int width;
} pc;

const uint TEAMS = gl_WorkGroupSize.x / 32u;  // tiles of sixteen columns of a strip
const uint ACROSS = 16u * TEAMS;
const uint EDGE = 4u - CORNERS;  // the first column given
const uint USEFUL = ACROSS - EDGE - 3u;

// Shared memory, in uvec4: two rows of each of the first three layers, two uvec4 per feature, with a column on each
// side that only the outputs lost read; three units of two rows of the image, a uvec4 for the two pixels of a feature,
// after one that only the outputs lost read; the sums of the last layer, of two steps.
const uint ROW = 2u * (ACROSS + 2u);
const uint RECORDS = ACROSS + 1u;
const uint IMAGE_AT = 6u * ROW;
const uint LAST_AT = IMAGE_AT + 6u * RECORDS;
const uint SIZE = LAST_AT + 2u * TEAMS * LAST_SIZE;
shared uvec4 scratch[SIZE];
#define KIRARI_MATRIX_ACC16
#include "net_matrix.glsl"

// The tiles of the weights of each layer.
const uint SECOND = 3u, THIRD = 12u, LAST = 21u, TILES = LAST + LAST_TILES;
MatrixWeights held[TILES];

// --- The list of rows ---

int rows, columns;  // of the features
int strips;
int count;  // rows of the list that the group gives

// A row: its strip, and its row there, -1 for the zeros above the strip. Outside the list, a strip that does not
// exist.
#define Spot ivec2
Spot before(Spot at, int d) {
  return at.y - d < -1 ? Spot(at.x - 1, at.y - d + rows + 1) : Spot(at.x, at.y - d);
}
Spot after(Spot at) { return at.y + 1 == rows ? Spot(at.x + 1, -1) : Spot(at.x, at.y + 1); }
// Whether it is a row of the image.
bool drawn(Spot at) { return at.x >= 0 && at.x < strips && at.y >= 0; }
// The column of the features under the column x of the strip.
int column(Spot at, uint x) { return at.x * int(USEFUL) - 4 + int(x); }
Spot v;  // the row that the first layer makes in the step

// --- Shared memory ---

uint x0;  // the first column of the subgroup in its strip
// The place of the row n of a layer, from the column x - 1 of the strip on.
uint row_at(uint layer, uint n, uint x) { return (2u * layer + (n & 1u)) * ROW + 2u * x; }
// That of the row r, 0 or 1, of a unit of the image, from the pixels of the column x - 1 on.
uint records_at(uint unit, uint r, uint x) { return IMAGE_AT + (2u * unit + r) * RECORDS + x; }
// That of the sums of the last layer that the subgroup leaves in step n.
uint last_at(uint n) { return LAST_AT + (2u * MATRIX_GROUP + (n & 1u)) * LAST_SIZE; }

// --- The image ---

// An invocation has two pixels: those of a feature, in one of its two rows. A word of the image has two of its pixels;
// at half size, they come from two words of a row and from those below.
uint feature() { return x0 + MATRIX_LANE % 16u; }
struct Asked { uvec4 of[3]; };  // by colours
Asked ask_pixels(Spot at) {
  Asked a;
  [[unroll]] for (uint k = 0u; k < 3u; ++k) a.of[k] = uvec4(0u);
  const int c = column(at, feature());
  if (!drawn(at) || c < 0 || c >= columns) return a;
  const uint row = uint(kHalfSize != 0u ? pc.width : pc.width / 2);  // in words
  const uint plane = uint(kHalfSize != 0u ? 2 * pc.height : pc.height) * row;
  const uint y = uint(2 * at.y) + MATRIX_LANE / 16u;
  uint from = kHalfSize != 0u ? 2u * (y * row + uint(c)) : y * row + uint(c);
  [[unroll]] for (uint k = 0u; k < 3u; ++k) {
    a.of[k].x = image_pairs.v[from];
    if (kHalfSize != 0u) {
      a.of[k].y = image_pairs.v[from + 1u];
      a.of[k].z = image_pairs.v[from + row];
      a.of[k].w = image_pairs.v[from + row + 1u];
    }
    from += plane;
  }
  return a;
}
// A colour of the two pixels.
vec2 pixels_from(uvec4 v) {
  if (kHalfSize == 0u) return unpackHalf2x16(v.x);
  const vec4 sums = vec4(unpackHalf2x16(v.x), unpackHalf2x16(v.y)) + vec4(unpackHalf2x16(v.z), unpackHalf2x16(v.w));
  return 0.25 * (sums.xz + sums.yw);
}
// For the first layer: the red of the two pixels, their green, their blue, then two zeros. Its products take the
// sixteen values of a feature and of the one before it.
void put_pixels(Asked a, uint unit) {
  uvec4 record = uvec4(0u);
  [[unroll]] for (uint k = 0u; k < 3u; ++k)
    record[k] = kHalfSize != 0u ? packHalf2x16(pixels_from(a.of[k])) : a.of[k].x;
  scratch[records_at(unit, MATRIX_LANE / 16u, feature() + 1u)] = record;
}
#ifdef KIRARI_ENCODE_NO_COLOURS
#define write_colours(a, at)
#else
void write_colours(Asked a, Spot at) {
  const int c = column(at, feature());
  if (at.y < 0 || c < 0 || c >= columns || feature() - EDGE >= USEFUL) return;
  const vec2 r = pixels_from(a.of[0]), g = pixels_from(a.of[1]), b = pixels_from(a.of[2]);
  [[unroll]] for (int k = 0; k < 2; ++k) {
    const ivec2 p = ivec2(2 * c + k, 2 * at.y + int(MATRIX_LANE / 16u));
    const uvec4 code = uvec4(ten_bits(vec3(r[k], g[k], b[k])));
    imageStore(colours, p, code);
#ifdef KIRARI_FIRST_AT
    if (in_first(p)) imageStore(first_colours, first_place(p), code);
#endif
  }
}
#endif

// --- The products of the first layer ---

// In float sums: those of the colours, all positive, cancel each other the most.
#ifdef KIRARI_MATRIX_EMULATED
#define Pixels uint
Pixels pixels_at(uint at) { return at; }
MatrixFloats no_floats() {
  MatrixFloats f;
  [[unroll]] for (uint e = 0u; e < 8u; ++e) f.v[e] = 0.0;
  return f;
}
MatrixFloats add_pixels(Pixels a, MatrixWeights b, MatrixFloats s) {
  const uint column = MATRIX_LANE % 2u * 8u;
  [[dont_unroll]] for (uint k = 0u; k < 16u; ++k) {
    const float x = unpackHalf2x16(scratch[a + MATRIX_LANE / 2u + k / 8u][k % 8u / 2u])[k % 2u];
    [[unroll]] for (uint e = 0u; e < 8u; ++e) {
      const uint w = B_COLS == 1u ? (column + e) * 16u + k : k * 16u + column + e;
      s.v[e] += x * float(weights.v[b * 256u + w]);
    }
  }
  return s;
}
#else
#define Pixels MatrixInput
Pixels pixels_at(uint at) {
  MatrixInput a;
  KIRARI_FROM_SCRATCH(a, at, 1u, 8u)
  return a;
}
#ifdef KIRARI_MATRIX_EIGHT
MatrixFloats no_floats() {
  MatrixFloats f;
  f.side[0] = f.side[1] = coopmat<float, gl_ScopeSubgroup, 16, 8, gl_MatrixUseAccumulator>(0.0);
  return f;
}
MatrixFloats add_pixels(Pixels a, MatrixWeights b, MatrixFloats s) {
  [[unroll]] for (uint p = 0u; p < 4u; ++p) s.side[p % 2u] = coopMatMulAdd(a.side[p / 2u], b.part[p], s.side[p % 2u]);
  return s;
}
#else
#define no_floats() MatrixFloats(0.0)
#define add_pixels(a, b, s) coopMatMulAdd(a, b, s)
#endif
#endif

// --- The outputs of a layer ---

// What an invocation holds of a matrix of sixteen pixels of sixteen values: 16 · pixel + value, a byte for each; the
// biases of these values, by layers.
uvec2 numbers;
uint number(uint e) { return bitfieldExtract(numbers[e / 4u], int(8u * (e % 4u)), 8); }
float16_t base[4][8];
float slope;

void clear_outside(inout MatrixHalves h, Spot at) {
  const int x = column(at, x0);
  [[dont_flatten]] if (!drawn(at) || x < 0 || x + 16 > columns) {
    [[unroll]] for (uint e = 0u; e < 8u; ++e) {
      const int c = x + int(number(e) / 16u);
      if (!drawn(at) || c < 0 || c >= columns) MATRIX_VALUE(h, e) = float16_t(0.0);
    }
  }
}
// The sums and the biases, then the LeakyRelu; zeros outside the image.
MatrixHalves outputs_of(MatrixFloats sums, uint layer, Spot at) {
  MatrixHalves h;
  [[unroll]] for (uint e = 0u; e < 8u; ++e) {
    const float v = MATRIX_VALUE(sums, e) + float(base[layer][e]);
    MATRIX_VALUE(h, e) = float16_t(max(v, v * slope));
  }
  clear_outside(h, at);
  return h;
}
MatrixHalves outputs_of(MatrixSums sums, uint layer, Spot at) {
  MatrixHalves h;
  const f16vec2 by = f16vec2(slope);
  [[unroll]] for (uint e = 0u; e < 8u; e += 2u) {
    const f16vec2 v = f16vec2(MATRIX_VALUE(sums, e), MATRIX_VALUE(sums, e + 1u)) +
                      f16vec2(base[layer][e], base[layer][e + 1u]);
    const f16vec2 a = max(v, v * by);
    MATRIX_VALUE(h, e) = a.x;
    MATRIX_VALUE(h, e + 1u) = a.y;
  }
  clear_outside(h, at);
  return h;
}

// --- The last layer, of the includer ---

// Before the list, between two barriers.
void begin_last();
// In step n, the products of the row of features that the step before left, before(v, 5), and what they end, left at
// last_at(n) or written at once.
void take_row(uint n);
// The texels of the row `at` that the step n ended.
void write_last(uint n, Spot at);

// --- The list, row after row ---

void main() {
  rows = pc.height / 2;
  columns = pc.width / 2;
  strips = (columns + int(CORNERS + USEFUL) - 1) / int(USEFUL);
  x0 = 16u * MATRIX_GROUP;

  // The share of the group: rows first to first + count - 1 of the list.
  const int units = strips * (rows + 1);
  const int groups = int(gl_NumWorkGroups.x), g = int(gl_WorkGroupID.x);
  const int first = g * (units / groups) + min(g, units % groups);
  count = units / groups + (g < units % groups ? 1 : 0);

  // Row v of the list starts this many rows before the first one given.
  const int early = int(EDGE) - 1;
  const int turn = rows + 1;
  v = Spot((first - early + turn) / turn - 1, (first - early + turn) % turn - 1);
  const Asked above = ask_pixels(before(v, 1)), here = ask_pixels(v);
  Asked asked = ask_pixels(after(v));
  // Some products take rows that no step has made: for nothing, but their zeros want numbers.
  [[dont_unroll]] for (uint i = gl_LocalInvocationIndex; i < SIZE; i += gl_WorkGroupSize.x) scratch[i] = uvec4(0u);
  barrier();

  // A matrix of the numbers of its values tells which ones the invocation holds.
  uvec4 four;
  [[unroll]] for (uint k = 0u; k < 4u; ++k) {
    const float m = float(8u * MATRIX_LANE + 2u * k);
    four[k] = packHalf2x16(vec2(m, m + 1.0));
  }
  scratch[last_at(0u) + MATRIX_LANE] = four;
  matrix_barrier();
  numbers = uvec2(0u);
  const MatrixHalves numbered = matrix_from_scratch(last_at(0u));
  [[unroll]] for (uint e = 0u; e < 8u; ++e) numbers[e / 4u] |= uint(MATRIX_VALUE(numbered, e)) << (8u * (e % 4u));
  [[unroll]] for (uint l = 0u; l < 4u; ++l)
    [[unroll]] for (uint e = 0u; e < 8u; ++e) base[l][e] = float16_t(bias.v[16u * l + number(e) % 16u]);
  slope = bias.v[64];
  [[unroll]] for (uint i = 0u; i < TILES; ++i) held[i] = matrix_weights(i);

  begin_last();
  // The unit of the image under the row v + 1 is put in step n, at the place (n + 1) % 3.
  put_pixels(above, 2u);
  put_pixels(here, 0u);
  barrier();
  uint place = 1u;
  Pixels pixels[3];  // the three rows of the image that the row v takes
  pixels[0] = pixels_at(records_at(2u, 1u, x0));
  pixels[1] = pixels_at(records_at(0u, 0u, x0));
  pixels[2] = pixels_at(records_at(0u, 1u, x0));
  // The rows that the layers that keep the channels take, from the column before, from the same one, from the next.
  MatrixInput second[3];
  MatrixInput third[3];
  [[unroll]] for (uint dx = 0u; dx < 3u; ++dx) {
    second[dx] = matrix_input(row_at(0u, 1u, x0 + dx));
    third[dx] = matrix_input(row_at(1u, 1u, x0 + dx));
  }
  // Their sums that lack rows of inputs.
  MatrixSums second_sums[2];
  MatrixSums third_sums[2];
  [[unroll]] for (uint i = 0u; i < 2u; ++i) second_sums[i] = third_sums[i] = matrix_sums(0.0);

  [[dont_unroll]] for (int n = 0; n < count + early + LAST_STEPS; ++n) {
    const Spot below = after(v);
    put_pixels(asked, place);
    // The rows that this step ends.
    MatrixFloats one = no_floats();
    MatrixSums two = second_sums[0];
    MatrixSums three = third_sums[0];
    KIRARI_PRODUCTS_LOOP for (uint k = 0u; k < 3u; ++k) {
      one = add_pixels(pixels[k], held[k], one);
      two = matrix_multiply_add(second[k], held[SECOND + 6u + k], two);
      three = matrix_multiply_add(third[k], held[THIRD + 6u + k], three);
    }
    matrix_to_scratch(outputs_of(one, 0u, v), row_at(0u, uint(n), x0 + 1u));
    matrix_to_scratch(outputs_of(two, 1u, before(v, 2)), row_at(1u, uint(n), x0 + 1u));
    matrix_to_scratch(outputs_of(three, 2u, before(v, 4)), row_at(2u, uint(n), x0 + 1u));
    // The texels of the image, and of what the step before ended.
    if (n >= early - 1 && n < early - 1 + count) write_colours(asked, below);
    asked = ask_pixels(after(below));
    if (n >= early + LAST_STEPS) write_last(uint(n) - 1u, before(v, LAST_STEPS));
    // The other rows that the inputs of this step serve.
    take_row(uint(n));
    second_sums[0] = second_sums[1];
    third_sums[0] = third_sums[1];
    second_sums[1] = matrix_sums(0.0);
    third_sums[1] = matrix_sums(0.0);
    KIRARI_PRODUCTS_LOOP for (uint k = 0u; k < 3u; ++k) {
      second_sums[0] = matrix_multiply_add(second[k], held[SECOND + 3u + k], second_sums[0]);
      third_sums[0] = matrix_multiply_add(third[k], held[THIRD + 3u + k], third_sums[0]);
      second_sums[1] = matrix_multiply_add(second[k], held[SECOND + k], second_sums[1]);
      third_sums[1] = matrix_multiply_add(third[k], held[THIRD + k], third_sums[1]);
    }
    barrier();
    // What the next step multiplies.
    pixels[0] = pixels[2];
    pixels[1] = pixels_at(records_at(place, 0u, x0));
    pixels[2] = pixels_at(records_at(place, 1u, x0));
    [[unroll]] for (uint dx = 0u; dx < 3u; ++dx) {
      second[dx] = matrix_input(row_at(0u, uint(n), x0 + dx));
      third[dx] = matrix_input(row_at(1u, uint(n), x0 + dx));
    }
    place = place == 2u ? 0u : place + 1u;
    v = below;
  }
}

#endif  // KIRARI_FUSED_ENCODE_ROWS_GLSL
