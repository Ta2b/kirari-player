// ArtCNN in one dispatch (artcnn.comp): the enlarged frame goes out. The network has made its luma; its
// colours are those of the frame, enlarged by bilinear interpolation, as the exported network does.
#ifndef KIRARI_ARTCNN_IMAGE_GLSL
#define KIRARI_ARTCNN_IMAGE_GLSL

layout(std430, binding = 1) writeonly buffer Enlarged { f16vec2 v[]; } enlarged;  // [3][2 height][2 width]

// The colours of the lane's column and of its neighbours, rows y − 1 to y + 2: the lane of the first part has
// read them for the pair of columns 3 before those that the strip makes.
void near_colours(out f16vec2 c[4][3]) {
  [[unroll]] for (uint r = 0u; r < 2u; ++r) {
    const uint from = r * kPairs + max(pair, 2u);
    const uvec4 before = passed[from - 2u], here = passed[from - 1u], after = passed[r * kPairs + pair];
    [[unroll]] for (uint i = 0u; i < 2u; ++i) {
      c[2u * i + r][0] = unpackFloat2x16(side == 0u ? before[2u * i + 1u] : here[2u * i]);
      c[2u * i + r][1] = unpackFloat2x16(side == 0u ? here[2u * i] : here[2u * i + 1u]);
      c[2u * i + r][2] = unpackFloat2x16(side == 0u ? here[2u * i + 1u] : after[2u * i]);
    }
  }
}

// The rows y and y + 1 of the frame, enlarged; a row by part, if there are two. The piece ends at the row
// `bottom`.
void image_out(int y, int bottom) {
  if (part == 0u)
    passed[side * kPairs + pair] = uvec4(packFloat2x16(tint[4][0]), packFloat2x16(tint[4][1]),
                                         packFloat2x16(tint[3][0]), packFloat2x16(tint[3][1]));
  if (kParts == 2u) passed[(2u + role) * kPairs + pair] = pass4(ends[1u - part]);
  barrier();
  if (kParts == 2u) add4(ends[part], passed[(4u - 2u * part + side) * kPairs + pair]);
  f16vec2 c[4][3];
  near_colours(c);

  const int x = left + int(2u * pair + side) - kLost;
  const int from = gl_WorkGroupID.x == 0u ? 0 : left + kLost;
  const int to = min(left + int(kStrip) - kLost, frame.width);
  if (x < from || x >= to) return;
  [[unroll]] for (uint r = 0u; r < 2u; ++r) {
    if (kParts == 2u && part != r) continue;
    const int row = y + int(r);
    if (row >= bottom) continue;
    [[unroll]] for (uint i = 0u; i < 2u; ++i) {
      f16vec2 v[3];
      [[unroll]] for (uint k = 0u; k < 3u; ++k)
        v[k] = float16_t(0.25) * c[r + 2u * i][k] + float16_t(0.75) * c[r + 1u][k];
      vec3 rgb[2];
      [[unroll]] for (uint e = 0u; e < 2u; ++e) {
        const vec2 rb = vec2(float16_t(0.25) * v[2u * e] + float16_t(0.75) * v[1]);
        const float l = clamp(phase(ends[r], 2u * i + e), frame.low, frame.high);
        rgb[e] = clamp(vec3(l + rb.x, l + frame.red * rb.x + frame.blue * rb.y, l + rb.y), 0.0, 1.0);
      }
      const int at = (2 * row + int(i)) * frame.width + x;
      [[unroll]] for (int k = 0; k < 3; ++k)
        enlarged.v[at + 2 * k * frame.height * frame.width] = f16vec2(rgb[0][k], rgb[1][k]);
    }
  }
}

// The next stage is two rows further.
void next_rows() {
  [[unroll]] for (uint o = 0u; o < 6u; ++o)
    [[unroll]] for (uint f = 0u; f < kFour; ++f) ends[o][f] = o < 4u ? ends[o + 2u][f] : sum_t(0.0);
  [[unroll]] for (uint i = 4u; i > 0u; --i) tint[i] = tint[i - 1u];
}

// The activations are 0 and the luma is black above the frame and on the left of the strip.
const uint kBlack = 0xB800B800u;  // −0.5 twice: spirv-opt 2025.1 folds a packFloat2x16 of it into an invalid word
void clear_group() {
  [[unroll]] for (uint k = 0u; k < 3u; ++k)
    [[unroll]] for (uint r = 0u; r < 2u; ++r)
      [[unroll]] for (uint i = 0u; i < 8u; ++i) held[k][r][i] = f16vec2(0.0);
  [[unroll]] for (uint o = 0u; o < 6u; ++o) clear(ends[o]);
  [[unroll]] for (uint i = 0u; i < 5u; ++i) tint[i][0] = tint[i][1] = f16vec2(0.0);
  const uint lane = role * kPairs + pair;
  // The first two slots of each run.
  for (uint i = lane; i < kPlanes * kEights * 2u * 2u; i += gl_WorkGroupSize.x)
    acts[i / (2u * kPitch) * kPitch * kRun + i % (2u * kPitch)] = uvec4(0u);
  for (uint i = lane; i < 8u * kLumaRun; i += gl_WorkGroupSize.x) lumas[i] = kBlack;
}

#endif  // KIRARI_ARTCNN_IMAGE_GLSL
