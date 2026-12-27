// The end of a block of SPAN in the launch of its last 3 × 3 (net_conv_relay.comp, KIRARI_RELAY_GATE): the pixels v of a
// tile stay in the group, and (v + r) × tanh(W1·v + b1) goes out, r being what MORE adds elsewhere.
//
// A subgroup of the back has sixteen pixels, a side of four cells: the rows of its products, of which v is the first
// operand and the weights the second. Lane l, with b = l / 4 and c = l % 4, has the pixels b and b + 8, of v as of the
// sums, and for each sixteen of channels the columns 2 c, 2 c + 1, 2 c + 8 and 2 c + 9: four neighbours in the tensor
// (net/conv_relay.h, relay_end_weights), so that a lane keeps C / 4 of them from end to end. The 1 × 1 has no room beside
// the weights that the registers hold: each tile reads its weights again, a step ahead.
//
// v goes from the lanes that turn it back to those of the products through the places of the sums that it comes from,
// those of this subgroup alone: written once they are read, before S, and read before M gives them to the next tile.
#ifndef KIRARI_NET_RELAY_GATE_GLSL
#define KIRARI_NET_RELAY_GATE_GLSL

#ifndef KIRARI_RELAY_GATE

void meet_kept(const bool own) {}
void keep_pixels() {}
void take_pixels() {}
void close_tile(const Tile t, bool there) {}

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
        f16vec2 rows_[2];
        [[unroll]] for (uint z = 0u; z < 2u; ++z)
          rows_[z] = f16vec2(outputs[2u * h][y + 2u * z][cell], outputs[2u * h + 1u][y + 2u * z][cell]);
        scratch[kept_at(4u * y + 2u * (LANE / 16u) + cell, out_four, h)] =
            uvec2(packFloat2x16(rows_[0]), packFloat2x16(rows_[1]));
      }
}

#ifndef KIRARI_MATRIX_EMULATED
const uint GATE_VIEWS = 1u;
#define GATE_LANE(view_) (LANE % 4u)
#define GatePixels coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define GateWeights coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define GateSums coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define GATE_PIXEL(m, view_, e) (m)[e]
#define GATE_SUM(m, e) (m)[e]
#define GATE_ADD(sums_, x, words_, at_)                                                                  \
  {                                                                                                      \
    GateWeights w_;                                                                                      \
    [[unroll]] for (uint e_ = 0u; e_ < 8u; ++e_) w_[e_] = unpackFloat2x16(words_[e_ / 2u])[e_ % 2u];     \
    sums_ = coopMatMulAdd(x, w_, sums_);                                                                 \
  }
#else
// The four lanes of a pixel have its sixteen inputs: a lane reads what they all hold, and the weights of its outputs.
const uint GATE_VIEWS = 4u;
#define GATE_LANE(view_) (view_)
struct GatePixels { f16vec2 v[4][4]; };
struct GateSums { f16vec2 v[4]; };
#define GATE_PIXEL(m, view_, e) (m).v[view_][(e) / 2u][(e) % 2u]
#define GATE_SUM(m, e) (m).v[(e) / 2u][(e) % 2u]
#define GATE_ADD(sums_, x, words_, at_)                                                                  \
  {                                                                                                      \
    [[unroll]] for (uint e_ = 0u; e_ < 8u; ++e_) {                                                       \
      const uint column_ = 2u * (LANE % 4u) + e_ % 2u + e_ / 2u % 2u * 8u;                               \
      float sum_ = float(GATE_SUM(sums_, e_));                                                           \
      [[unroll]] for (uint c_ = 0u; c_ < 4u; ++c_) {                                                     \
        const uvec4 w_ = weights.v[(at_) * 32u + column_ % 8u * 4u + c_];                                \
        [[unroll]] for (uint i_ = 0u; i_ < 4u; ++i_)                                                     \
          sum_ += float(GATE_PIXEL(x, c_, e_ / 4u * 4u + i_)) *                                          \
                  unpackHalf2x16(w_[column_ / 8u * 2u + i_ / 2u])[i_ % 2u];                              \
      }                                                                                                  \
      GATE_SUM(sums_, e_) = float16_t(sum_);                                                             \
    }                                                                                                    \
  }
#endif

GatePixels pixels[KI];  // by sixteen of channels
void take_pixels() {
  [[unroll]] for (uint view_ = 0u; view_ < GATE_VIEWS; ++view_)
    [[unroll]] for (uint k = 0u; k < KI; ++k)
      [[unroll]] for (uint h = 0u; h < 2u; ++h) {
        const uvec2 both = scratch[kept_at(LANE / 4u, KI * GATE_LANE(view_) + k, h)];
        [[unroll]] for (uint z = 0u; z < 2u; ++z)
          [[unroll]] for (uint e = 0u; e < 2u; ++e)
            GATE_PIXEL(pixels[k], view_, 4u * z + 2u * h + e) = unpackFloat2x16(both[z])[e];
      }
}

// --- What goes out ---

// The outputs advance in two groups of sixteens, so that the registers have half of the sums at a time.
const uint GATE_STEPS = 2u * KI;
uint group_first(const uint group_) { return group_ == 0u ? 0u : KO - 2u; }
uint group_last(const uint group_) { return group_ == 0u ? KO - 2u : KO; }
// The weights of the sixteen inputs k, for the outputs o of the group: the second operand of a product.
uint gate_matrix(const uint k, const uint o) { return 24u * KI * KO + k * KO + o; }
uvec4 gate_weights[2][2];
void ask_gate(const uint step_) {
  const uint group_ = step_ / KI;
  [[unroll]] for (uint o = group_first(group_); o < group_last(group_); ++o)
    gate_weights[step_ % 2u][o - group_first(group_)] = weights.v[gate_matrix(step_ % KI, o) * 32u + LANE];
}

// The place of the pixel of the lane in one of its rows, z of 2, and whether it is one of the image.
struct Place { uint row, x; bool there; };
Place place_of_pixel(const Tile t, const uint z) {
  const uint row = t.y + LANE / 16u + 2u * z, x = t.x + kept_column + 2u * (LANE / 4u % 4u);
  return Place(row, x, row < band.to - band.from && (!PAST || x < W));
}
uvec4 rest[2];  // r, eight channels of each pixel of the lane; with 48 channels, four or eight
void ask_rest(const Tile t, const uint group_) {
  [[unroll]] for (uint z = 0u; z < 2u; ++z) {
    const Place at = place_of_pixel(t, z);
    const uint row = min(at.row, band.to - band.from - 1u), x = PAST ? min(at.x, W - 1u) : at.x;
    const Rows tensor = MORE == 1u ? band.dst : band.src[1];
    const uint from = tensor.first + band_place((MORE == 1u ? dst_first : more_first) + row, tensor.rows) * tensor.row +
                      x * tensor.pixel;
    if (C == 64u) {
      const uint of = from / 4u + 2u * (LANE % 4u) + group_;
      rest[z] = MORE == 1u ? dst4.v[of] : more4.v[of];
    } else {
      [[unroll]] for (uint o = group_first(group_); o < group_last(group_); ++o) {
        const uint of = from / 2u + 3u * (LANE % 4u) + o;
        const uvec2 four = MORE == 1u ? dst.v[of] : more.v[of];
        if (o == group_first(group_)) rest[z].xy = four; else rest[z].zw = four;
      }
    }
  }
}
GateSums gate_sums[2];
void begin_sums(const uint group_) {
  [[unroll]] for (uint o = group_first(group_); o < group_last(group_); ++o) {
    const f16vec4 b1 = bias.v[C / 4u + KO * (LANE % 4u) + o];
    [[unroll]] for (uint e = 0u; e < 8u; ++e) GATE_SUM(gate_sums[o - group_first(group_)], e) = b1[e % 4u];
  }
}
void close_group(const Tile t, const uint group_, bool there) {
  [[unroll]] for (uint z = 0u; z < 2u; ++z) {
    uvec4 done = uvec4(0u);
    [[unroll]] for (uint o = group_first(group_); o < group_last(group_); ++o) {
      const uint i = o - group_first(group_);
      [[unroll]] for (uint h = 0u; h < 2u; ++h) {
        const uint e = 4u * z + 2u * h;
        const f16vec2 v = f16vec2(GATE_PIXEL(pixels[o], GATE_LANE(LANE % 4u), e), GATE_PIXEL(pixels[o], GATE_LANE(LANE % 4u), e + 1u));
        const f16vec2 sum = f16vec2(GATE_SUM(gate_sums[i], e), GATE_SUM(gate_sums[i], e + 1u));
        done[2u * i + h] = packFloat2x16((v + unpackFloat2x16(rest[z][2u * i + h])) * tanh(sum));
      }
    }
    const Place at = place_of_pixel(t, z);
    if (there && at.there) {
      const uint to = band.dst.first + band_place(dst_first + at.row, band.dst.rows) * band.dst.row + at.x * band.dst.pixel;
      if (C == 64u) {
        dst4.v[to / 4u + 2u * (LANE % 4u) + group_] = done;
      } else {
        const uint of = to / 2u + 3u * (LANE % 4u) + group_first(group_);
        dst.v[of] = done.xy;
        if (group_last(group_) - group_first(group_) > 1u) dst.v[of + 1u] = done.zw;
      }
    }
  }
}

void close_tile(const Tile t, bool there) {
  ask_gate(0u);
  [[unroll]] for (uint step_ = 0u; step_ < GATE_STEPS; ++step_) {
    const uint group_ = step_ / KI, k = step_ % KI;
    if (step_ + 1u < GATE_STEPS) ask_gate(step_ + 1u);
    if (k == 0u) {
      ask_rest(t, group_);
      begin_sums(group_);
    }
    [[unroll]] for (uint o = group_first(group_); o < group_last(group_); ++o)
      GATE_ADD(gate_sums[o - group_first(group_)], pixels[k], gate_weights[step_ % 2u][o - group_first(group_)], gate_matrix(k, o))
    if (k == KI - 1u) close_group(t, group_, there);
  }
}

#endif

#endif
