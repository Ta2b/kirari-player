// The last layer of a block and the texels that the glues after it sample, in one launch, for the cards without
// cooperative matrices whose registers hold the weights (held_corners.glsl): what rife_fused_tables_held.comp and
// gmfss_ifnet_tables_held.comp share. A step computes the values of a row of points of F, and finishes the pixels of
// the row before.
//
// Named before the include, with TEAMS and VALUES: feature, F in Nhwc16; weights and bias (rife_held_end_weights);
// pc.f_height and pc.f_width; SHARES, the groups that share the values of a row, and BIASES, the values of a pixel
// that have a bias; first_of(share), the first value of a group; then, for a pixel, ask_table(share, at), before the
// products, and store_values(share, at, values), behind some of them.
uvec4 feature_at(uint point, uint pack) { return feature.v[point * 4u * TEAMS + pack]; }
const uint SIDE = 1u;  // two or four cost up to three times more on a T4
#include "held_corners.glsl"

void ask_table(uint share, ivec2 at);
void store_values(uint share, ivec2 at, const float16_t values[MOST]);

// What the subgroups hand each other, for the rows of two steps: four values, then the fifth ones.
shared uvec4 passed[2u * LANES];
shared uint passed_last[2u * LANES];

void pass_sums(int p, const f16vec2 own[MOST]) {
  const uint at = uint(p & 1) * LANES + gl_LocalInvocationIndex;
  uvec4 four;
  [[unroll]] for (uint v = 0u; v < 4u; ++v) four[v] = packFloat2x16(own[v]);
  passed[at] = four;
  if (VALUES > 4u) passed_last[at] = packFloat2x16(own[4]);
}
// The first two subgroups each finish one of the two pixels that their invocations keep. By a choice: NVIDIA's compiler
// puts the arrays whose values are indexed by the subgroup in memory.
float16_t mine(f16vec2 two) { return team == 0u ? two.x : two.y; }
// The values of that pixel.
void gather(int p, const f16vec2 own[MOST], const f16vec2 base[MOST], out float16_t total[MOST]) {
  [[unroll]] for (uint v = 0u; v < VALUES; ++v) total[v] = mine(own[v]) + mine(base[v]);
  [[unroll]] for (uint t = 1u; t < TEAMS; ++t) {
    const uint at = uint(p & 1) * LANES + (team + t) % TEAMS * 32u + gl_LocalInvocationIndex % 32u;
    const uvec4 four = passed[at];
    [[unroll]] for (uint v = 0u; v < 4u; ++v) total[v] += mine(unpackFloat2x16(four[v]));
    if (VALUES > 4u) total[4] += mine(unpackFloat2x16(passed_last[at]));
  }
}

void main() {
  begin_lane();
  f_rows = int(pc.f_height);
  f_columns = int(pc.f_width);
  const uint share = gl_WorkGroupID.x % SHARES, first_value = first_of(share);
  const int list = list_of(), group = int(gl_WorkGroupID.x / SHARES), groups = int(gl_NumWorkGroups.x / SHARES);
  const int from = group * (list / groups) + min(group, list % groups);
  const int end = from + list / groups + (group < list % groups ? 1 : 0);
  if (from == end) return;

  [[unroll]] for (uint k = 0u; k < SHARE / 4u; ++k)
    hold(k, weights.v[(first_value * TAPS * EACH / 4u + k) * LANES + gl_LocalInvocationIndex]);
  f16vec2 base[MOST], own[MOST];
  [[unroll]] for (uint v = 0u; v < VALUES; ++v) {
    base[v] = f16vec2(bias.v[pair * BIASES + first_value + v]);
    own[v] = f16vec2(0.0);  // no step has made them before the first one
  }
  [[unroll]] for (int i = -1; i < 2; ++i) put_row(from + i, asked_row(spot(max(from + i, 0))));
  barrier();

  Spot leaves = spot(from), enters = spot(from + 2);  // of the row that the step finishes, of the one that it asks for
  [[dont_unroll]] for (int p = from - 1; p < end; ++p) {
    // Finishes the row p, computes the row p + 1, asks for the row p + 3.
    const uvec4 asked = asked_row(enters);
    const ivec2 at = pixel_of(leaves) + ivec2(team, 0);
    const bool live = team < 2u && p >= from && at.y >= 0 && at.x < 4 * f_columns;
    if (live) ask_table(share, at);
    float16_t total[MOST];
    if (team < 2u) gather(p, own, base, total);

    f16vec2 left[MOST];
    begin_row();
    take_point(0u, p + 1);
    take_point(1u, p + 1);
    own = now;
    if (live) store_values(share, at, total);
    take_point(2u, p + 1);
    halve(own, now, 1u);
    take_point(3u, p + 1);
    left = now;
    take_point(4u, p + 1);
    halve(left, now, 1u);
    halve(own, left, 2u);
    pass_sums(p + 1, own);
    put_row(p + 3, asked);
    enters = after(enters);
    if (p >= from) leaves = after(leaves);
    barrier();
  }
}
