// What the gmflow_*_columns.comp kernels share: the transformer of GMFlow (gmflow.glsl) on the matrix units of a
// card whose lanes hold a column of a matrix each, those of AMD (backend/nets/gmfss/transformer_columns.h).
//
// The operands go in and out of the matrices by the loads and the stores of VK_KHR_cooperative_matrix, by rows or
// by columns whose order everybody knows; the softmaxes and the norms alone go value by value. A query, or a
// token, being a column of the sums, half a column is what a lane needs: under kColumns, the lane l of a subgroup
// of 32 holds the rows 8 (l / 16) to 8 (l / 16) + 7 of the column l % 16 in a factor B and in the sums, as Mesa's
// RADV spreads them from GFX11.7 on. Vulkan promises nothing of it: flow_choice.h compares the kernels with the
// portable ones when the network loads. Without kColumns, the same half columns go through shared memory, which
// any driver allows.
//
// A tile is 32 tokens side by side; a token, sixteen lines of eight float16 channels. A block is a matrix of
// 16 × 16 float16 by rows in shared memory, 32 lines in a row. Under kColumns a lane reads its own line of a block,
// and the first halves of the 32 lines come before the second ones: a Radeon reads eight bytes to a lane at a time,
// which then follow each other, 4 cycles for a block on RDNA 4. Side by side, the lanes would meet in half of the
// banks: 15 cycles, more than the product that takes it.
#ifndef KIRARI_GMFLOW_COLUMNS_GLSL
#define KIRARI_GMFLOW_COLUMNS_GLSL

#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_vote : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_buffer_reference2 : require

const uint kSubgroups = 8u, kLanes = 32u * kSubgroups;
layout(local_size_x = 256) in;

layout(constant_id = 0) const bool kColumns = true;

layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Lines { uvec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) writeonly buffer LinesOut { uvec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Words { uint v[]; };

#define EACH(i, n) [[unroll]] for (uint i = 0u; i < (n); ++i)

#define FACTOR_A coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define FACTOR_B coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define SUMS coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define SUMS16 coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define BY_ROWS gl_CooperativeMatrixLayoutRowMajor
#define BY_COLUMNS gl_CooperativeMatrixLayoutColumnMajor

const uint kBlock = 32u;  // lines

f16vec2 halves(uint v) {
  return unpackFloat2x16(v);
}

// What the subgroup has written to shared memory is there.
void settle() {
  subgroupMemoryBarrierShared();
  subgroupBarrier();
}

// --- The half column of a lane ---

shared vec4 crossing[kSubgroups * 64u];  // a matrix of floats by subgroup, column after column

uint column() {
  return gl_SubgroupInvocationID & 15u;
}
uint lower_half() {
  return gl_SubgroupInvocationID >> 4u;
}
// The other lane of the column.
float other_half(float v) {
  return subgroupShuffleXor(v, 16u);
}
uint crossing_at() {
  return gl_SubgroupID * 64u + column() * 4u + lower_half() * 2u;
}

void halves_out(SUMS sums, out float values[8]) {
  if (kColumns) {
    EACH(e, 8u) values[e] = sums[e];
    return;
  }
  settle();
  coopMatStore(sums, crossing, gl_SubgroupID * 64u, 4, BY_COLUMNS);
  settle();
  const vec4 a = crossing[crossing_at()], b = crossing[crossing_at() + 1u];
  EACH(e, 4u) {
    values[e] = a[e];
    values[e + 4u] = b[e];
  }
}
void halves16_out(SUMS16 sums, out float values[8]) {
  if (kColumns) {
    EACH(e, 8u) values[e] = float(sums[e]);
    return;
  }
  settle();
  coopMatStore(sums, crossing, gl_SubgroupID * 64u, 2, BY_COLUMNS);
  settle();
  const uint at = gl_SubgroupID * 64u + column() * 2u + lower_half();
  const uvec4 packed = floatBitsToUint(crossing[at]);
  EACH(j, 4u) {
    const vec2 pair = unpackHalf2x16(packed[j]);
    values[2u * j] = pair.x;
    values[2u * j + 1u] = pair.y;
  }
}
// Four values times `by`, rounded to 8 bits: a half on top of 1.5 * 2^10 has the integer in its low byte.
uint bytes_of(f16vec2 a, f16vec2 b, float16_t by) {
  const uint low = packFloat2x16(fma(a, f16vec2(by), f16vec2(1536.0)));
  const uint high = packFloat2x16(fma(b, f16vec2(by), f16vec2(1536.0)));
  return (low & 0xFFu) | (low >> 8u & 0xFF00u) | (high << 16u & 0xFF0000u) | (high << 8u & 0xFF000000u);
}
SUMS sums_of(float values[8]) {
  SUMS sums = SUMS(0.0);
  if (kColumns) {
    EACH(e, 8u) sums[e] = values[e];
    return sums;
  }
  settle();
  crossing[crossing_at()] = vec4(values[0], values[1], values[2], values[3]);
  crossing[crossing_at() + 1u] = vec4(values[4], values[5], values[6], values[7]);
  settle();
  coopMatLoad(sums, crossing, gl_SubgroupID * 64u, 4, BY_COLUMNS);
  return sums;
}
FACTOR_B factor_of(float values[8]) {
  FACTOR_B factor = FACTOR_B(0.0hf);
  if (kColumns) {
    EACH(e, 8u) factor[e] = float16_t(values[e]);
    return factor;
  }
  settle();
  const uint at = gl_SubgroupID * 64u + column() * 2u + lower_half();
  crossing[at] = uintBitsToFloat(uvec4(packFloat2x16(f16vec2(values[0], values[1])),
                                       packFloat2x16(f16vec2(values[2], values[3])),
                                       packFloat2x16(f16vec2(values[4], values[5])),
                                       packFloat2x16(f16vec2(values[6], values[7]))));
  settle();
  coopMatLoad(factor, crossing, gl_SubgroupID * 64u, 2, BY_COLUMNS);
  return factor;
}
// --- Blocks in shared memory ---

// The kernel says how many lines it keeps there before it includes this file.
#ifdef KIRARI_SHARED_LINES
shared uvec2 places[2u * (KIRARI_SHARED_LINES)];

// The line of a block that a lane holds in a factor.
uint own_line() {
  return column() * 2u + lower_half();
}
void put_line(uint block, uint line, uvec4 v) {
  const uint first = 2u * block + (kColumns ? line : 2u * line);
  places[first] = v.xy;
  places[first + (kColumns ? kBlock : 1u)] = v.zw;
}
FACTOR_A block_factor(uint block) {
  FACTOR_A factor;
  if (kColumns) {
    const uint first = 2u * block + own_line();
    const uvec4 line = uvec4(places[first], places[first + kBlock]);
    factor = FACTOR_A(0.0hf);
    EACH(e, 8u) factor[e] = halves(line[e >> 1u])[e & 1u];
  } else {
    coopMatLoad(factor, places, 2u * block, 4, BY_ROWS);
  }
  return factor;
}
void put_factor(uint block, FACTOR_A factor) {
  if (kColumns) {
    uvec4 line;
    EACH(j, 4u) line[j] = packFloat2x16(f16vec2(factor[2u * j], factor[2u * j + 1u]));
    put_line(block, own_line(), line);
  } else {
    coopMatStore(factor, places, 2u * block, 4, BY_ROWS);
  }
}
#endif

void line_values(uvec4 line, out float values[8]) {
  EACH(j, 4u) {
    const vec2 pair = unpackHalf2x16(line[j]);
    values[2u * j] = pair.x;
    values[2u * j + 1u] = pair.y;
  }
}

// --- The norm ---

// The LayerNorm of 128 channels, eight parts of values to a lane: its gain and its offset.
vec2 norm_of(float values[8][8], float epsilon) {
  float sum = 0.0, square = 0.0;
  EACH(n, 8u) EACH(e, 8u) {
    sum += values[n][e];
    square += values[n][e] * values[n][e];
  }
  sum += other_half(sum);
  square += other_half(square);
  const float mean = sum / 128.0;
  const float gain = inversesqrt(max(square / 128.0 - mean * mean, 0.0) + epsilon);
  return vec2(gain, -mean * gain);
}
// The line that a lane writes: eight channels of a token through the norm, plus the token's own.
uvec4 normed(float values[8], vec2 norm, uvec4 gamma, uvec4 beta, uvec4 own) {
  uvec4 line;
  EACH(j, 4u) {
    const vec2 y = vec2(values[2u * j], values[2u * j + 1u]) * norm.x + norm.y;
    line[j] = packHalf2x16(fma(y, unpackHalf2x16(gamma[j]), unpackHalf2x16(beta[j])) + unpackHalf2x16(own[j]));
  }
  return line;
}

#endif  // KIRARI_GMFLOW_COLUMNS_GLSL
