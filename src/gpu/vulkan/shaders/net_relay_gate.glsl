// SPAN's end of a block in the dispatch of its last 3 × 3 (net_conv_relay.comp, KIRARI_RELAY_GATE): the pixels v of a
// tile stay in the group, and (v + r) × tanh(W1·v + b1) goes out. A subgroup of the back does it all for its pixels,
// after M, before its products of the 3 × 3.
//
// A subgroup has sixteen pixels, a side of four cells: the rows of its products, whose first operand is v and whose
// second one is the weights. Lane l, with b = l / 4 and c = l % 4, has the pixels b and b + 8, of v as of the sums, and
// for each sixteen of channels the columns 2 c, 2 c + 1, 2 c + 8 and 2 c + 9: four neighbours in the tensor
// (net/conv_relay.h, relay_end_weights), so that a lane keeps a quarter of the channels from end to end.
//
// v goes from the lanes that turn it back to those of the products through the places of the sums that it comes from,
// those of this subgroup alone: written once they are read, before S, and read before M gives them to the next tile.
//
// With 64 channels, the registers have no room for these weights beside those of the 3 × 3.
#ifndef KIRARI_NET_RELAY_GATE_GLSL
#define KIRARI_NET_RELAY_GATE_GLSL

const uint GATE_STEPS = 2u * KI;

#ifndef KIRARI_RELAY_GATE

void meet_kept(const bool own) {}
void keep_pixels() {}
void take_pixels() {}
void open_tile(const Tile t, const bool there) {}
void hold_gate() {}
void gate_step(const uint step_) {}
void close_pixel(const uint group_, const uint z) {}

#else

// The subgroup alone; without subgroups of 32 lanes, the whole group, whose other team comes here as well.
void meet_kept(const bool own) {
#ifndef KIRARI_MATRIX_EMULATED
  if (own) subgroupBarrier();
#else
  meet();
#endif
}

// --- v ---

// Two neighbouring channels, the half h of the four from 4 f on, at the pixels g and g + 8: eight bytes. The order is
// that of the banks, for the lanes that write as for those that read.
uint kept_at(const uint g, const uint f, const uint h) {
  const uint four = f ^ (g % 4u);
  return kept_first + g / 2u * SUMS + h * TWO + 4u * four + ((kept_pair + g % 2u) ^ four / 4u);
}
void keep_pixels() {
  [[unroll]] for (uint y = 0u; y < 2u; ++y)
    [[unroll]] for (uint cell = 0u; cell < 2u; ++cell)
      [[unroll]] for (uint h = 0u; h < 2u; ++h) {
        f16vec2 both[2];
        [[unroll]] for (uint z = 0u; z < 2u; ++z)
          both[z] = f16vec2(outputs[2u * h][y + 2u * z][cell], outputs[2u * h + 1u][y + 2u * z][cell]);
        scratch[kept_at(4u * y + 2u * (LANE / 16u) + cell, out_four, h)] =
            uvec2(packFloat2x16(both[0]), packFloat2x16(both[1]));
      }
}

#ifndef KIRARI_MATRIX_EMULATED
const uint GATE_VIEWS = 1u;
#define GATE_LANE(view_) (LANE % 4u)
#ifdef KIRARI_MATRIX_EIGHT  // the first eight inputs, then the others
#define GatePixels coopmat<float16_t, gl_ScopeSubgroup, 16, 8, gl_MatrixUseA>
#define GateWeights coopmat<float16_t, gl_ScopeSubgroup, 8, 16, gl_MatrixUseB>
GatePixels pixels[2u * KI];  // by sixteen of channels
#define GATE_PIXEL(k, view_, e) pixels[2u * (k) + (e) / 2u % 2u][(e) / 4u * 2u + (e) % 2u]
#else
#define GatePixels coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define GateWeights coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
GatePixels pixels[KI];
#define GATE_PIXEL(k, view_, e) pixels[k][e]
#endif
#define GateSums coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define GATE_SUM(m, e) (m)[e]
GateSums gate_multiply_add(const uint k, const uint matrix, const uvec4 words, const GateSums sums_) {
#ifdef KIRARI_MATRIX_EIGHT
  GateWeights w[2];
  [[unroll]] for (uint e = 0u; e < 8u; ++e)
    w[e / 2u % 2u][e / 4u * 2u + e % 2u] = unpackFloat2x16(words[e / 2u])[e % 2u];
  return coopMatMulAdd(pixels[2u * k + 1u], w[1], coopMatMulAdd(pixels[2u * k], w[0], sums_));
#else
  GateWeights w;
  [[unroll]] for (uint e = 0u; e < 8u; ++e) w[e] = unpackFloat2x16(words[e / 2u])[e % 2u];
  return coopMatMulAdd(pixels[k], w, sums_);
#endif
}
#else
// The four lanes of a pixel have its sixteen inputs: a lane reads what they all hold, and the weights of its outputs.
const uint GATE_VIEWS = 4u;
#define GATE_LANE(view_) (view_)
struct GatePixels { f16vec2 v[4][4]; };
struct GateSums { f16vec2 v[4]; };
GatePixels pixels[KI];
#define GATE_PIXEL(k, view_, e) pixels[k].v[view_][(e) / 2u][(e) % 2u]
#define GATE_SUM(m, e) (m).v[(e) / 2u][(e) % 2u]
GateSums gate_multiply_add(const uint k, const uint matrix, const uvec4 words, GateSums sums_) {
  [[unroll]] for (uint e = 0u; e < 8u; ++e) {
    const uint output_ = 2u * (LANE % 4u) + e % 2u + e / 2u % 2u * 8u;
    float sum = float(GATE_SUM(sums_, e));
    [[unroll]] for (uint c = 0u; c < 4u; ++c) {
      const uvec4 share = weights.v[matrix * 32u + output_ % 8u * 4u + c];
      [[unroll]] for (uint i = 0u; i < 4u; ++i)
        sum += float(GATE_PIXEL(k, c, e / 4u * 4u + i)) * unpackHalf2x16(share[output_ / 8u * 2u + i / 2u])[i % 2u];
    }
    GATE_SUM(sums_, e) = float16_t(sum);
  }
  return sums_;
}
#endif

void take_pixels() {
  [[unroll]] for (uint view_ = 0u; view_ < GATE_VIEWS; ++view_)
    [[unroll]] for (uint k = 0u; k < KI; ++k)
      [[unroll]] for (uint h = 0u; h < 2u; ++h) {
        const uvec2 both = scratch[kept_at(LANE / 4u, KI * GATE_LANE(view_) + k, h)];
        [[unroll]] for (uint z = 0u; z < 2u; ++z)
          [[unroll]] for (uint e = 0u; e < 2u; ++e)
            GATE_PIXEL(k, view_, 4u * z + 2u * h + e) = unpackFloat2x16(both[z])[e];
      }
}

// --- What goes out ---

// The outputs advance in two groups of sixteens, the first one and the two others, so that the registers have a part of
// the sums at a time, and so that the hyperbolic tangents of a group, as long as its products, are taken during the
// products that follow. For each sixteen o of a group:
#define EACH_OF(group_, o)                 \
  [[unroll]] for (uint o = 0u; o < KO; ++o) \
    if (min(o, 1u) == group_)

const uint GATE_MATRICES = 24u * KI * KO;  // before those of the 1 × 1, [sixteen of inputs][of outputs]
uvec4 gate_held[KI * KO];
void hold_gate() {
  [[unroll]] for (uint i = 0u; i < KI * KO; ++i) gate_held[i] = weights.v[(GATE_MATRICES + i) * 32u + LANE];
}

// The first value of the lane in each of its two pixels, in the outputs and in r, in words of eight bytes; whether the
// pixels are of the image.
uint out_at[2], rest_at[2];
bool out_there[2];
void find_pixels(const Tile t, const bool there) {
  const uint x = t.x + kept_column + 2u * (LANE / 4u % 4u), column = W % 16u == 0u ? x : min(x, W - 1u);
  const uint first = KO * (LANE % 4u);
  [[unroll]] for (uint z = 0u; z < 2u; ++z) {
    const uint row = t.y + LANE / 16u + 2u * z, inside = min(row, band.to - band.from - 1u);
    out_at[z] = (band_place(dst_first + inside, band.dst.rows) * W + column) * (band.dst.pixel / 2u) + first;
    rest_at[z] = IN_PLACE == 1u ? out_at[z]
                                : (band_place(rest_first + inside, band.src[1].rows) * W + column) *
                                          (band.src[1].pixel / 2u) + first;
    out_there[z] = there && row < band.to - band.from && (W % 16u == 0u || x < W);
  }
}
uvec2 rest[KO][2];  // r, four channels for a sixteen of outputs, in each pixel of the lane
void ask_rest(const uint group_) {
  EACH_OF(group_, o)
    [[unroll]] for (uint z = 0u; z < 2u; ++z)
      rest[o][z] = IN_PLACE == 1u ? target.v[rest_at[z] + o] : residual.v[rest_at[z] + o];
}
GateSums gate_sums[KO];
void begin_sums(const uint group_) {
  EACH_OF(group_, o) {
    const f16vec4 b1 = bias.v[C / 4u + KO * (LANE % 4u) + o];
    [[unroll]] for (uint e = 0u; e < 8u; ++e) GATE_SUM(gate_sums[o], e) = b1[e % 4u];
  }
}
// The outputs of a group at the pixel z of the lane.
void close_pixel(const uint group_, const uint z) {
  EACH_OF(group_, o) {
    const uint own = GATE_LANE(LANE % 4u);
    uvec2 done;
    [[unroll]] for (uint h = 0u; h < 2u; ++h) {
      const uint e = 4u * z + 2u * h;
      const f16vec2 v = f16vec2(GATE_PIXEL(o, own, e), GATE_PIXEL(o, own, e + 1u));
      const f16vec2 sum = f16vec2(GATE_SUM(gate_sums[o], e), GATE_SUM(gate_sums[o], e + 1u));
      done[h] = packFloat2x16((v + unpackFloat2x16(rest[o][z][h])) * tanh(sum));
    }
    if (out_there[z]) target.v[out_at[z] + o] = done;
  }
}

// Before the turn back: what comes from afar.
void open_tile(const Tile t, const bool there) {
  find_pixels(t, there);
  ask_rest(0u);
}
void gate_step(const uint step_) {
  const uint group_ = step_ / KI, k = step_ % KI;
  if (k == 0u) begin_sums(group_);
  if (step_ == 2u) ask_rest(1u);
  EACH_OF(group_, o)
    gate_sums[o] = gate_multiply_add(k, GATE_MATRICES + k * KO + o, gate_held[k * KO + o], gate_sums[o]);
  if (step_ == KI) close_pixel(0u, 0u);
  if (step_ == KI + 1u) close_pixel(0u, 1u);
}

#endif

#endif
