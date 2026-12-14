// La fin de RIFE fusionné, commune à rife_fused_finish (Y du dernier bloc lu) et rife_fused_finish_conv (Y
// calculé par la ConvTranspose finale) : flot du dernier bloc ajouté au flot accumulé ; puis l'image (warp des
// deux images, bilinéaire ou, CUBIC = 1, Catmull-Rom ; masque sigmoïde, mélange), ou, variante mouvement
// (MOTION = 1), le flot final et le masque. S'inclut après les déclarations de l'appelant : constantes MOTION,
// CUBIC et XHWC, tampons input_planes, x_last (et x_last_packed en FP16), image et mask, pc.height et pc.width.
#ifndef KIRARI_RIFE_FUSED_FINISH_GLSL
#define KIRARI_RIFE_FUSED_FINISH_GLSL

float plane_tap(uint p, FusedTap t) {
  uint base = p * pc.height * pc.width;
  return mix4(float(input_planes.v[base + t.y0 * pc.width + t.x0]),
              float(input_planes.v[base + t.y0 * pc.width + t.x1]),
              float(input_planes.v[base + t.y1 * pc.width + t.x0]),
              float(input_planes.v[base + t.y1 * pc.width + t.x1]), t.wx, t.wy);
}

// Catmull-Rom (kernels/spec/rife_fused.h : RifeWarp), comme le noyau CUDA : 4 × 4 points en FP32 autour de la
// position du tap (déjà ramenée dans l'image), points répétés au bord, sortie bornée aux quatre points centraux (C50-08).
vec4 catmull_rom(float t) {
  float t2 = t * t;
  float t3 = t2 * t;
  return vec4(-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1.0, -1.5 * t3 + 2.0 * t2 + 0.5 * t,
              0.5 * t3 - 0.5 * t2);
}

float plane_cubic(uint p, FusedTap t) {
  uint base = p * pc.height * pc.width;
  vec4 wx = catmull_rom(t.wx);
  vec4 wy = catmull_rom(t.wy);
  precise float sum = 0.0;
  float lo = 3.4e38;
  float hi = -3.4e38;
  [[unroll]] for (int j = 0; j < 4; ++j) {
    uint yy = uint(clamp(int(t.y0) - 1 + j, 0, int(pc.height) - 1));
    precise float row = 0.0;
    [[unroll]] for (int i = 0; i < 4; ++i) {
      uint xx = uint(clamp(int(t.x0) - 1 + i, 0, int(pc.width) - 1));
      float v = float(input_planes.v[base + yy * pc.width + xx]);
      row += v * wx[i];
      if ((i == 1 || i == 2) && (j == 1 || j == 2)) {
        lo = min(lo, v);
        hi = max(hi, v);
      }
    }
    sum += row * wy[j];
  }
  return min(max(sum, lo), hi);
}

// Le flot accumulé du pixel i (canaux 24 à 27 de X_last, ou le flot seul, XHWC = 2).
void accumulated_flow(uint i, uint plane, out float flow[4]) {
#ifdef KIRARI_TENSOR_F16
  if (XHWC != 0u) {
    uvec2 packed = x_last_packed.v[XHWC == 2u ? i : i * 8u + 6u];
    vec2 a = unpackHalf2x16(packed.x);
    vec2 b = unpackHalf2x16(packed.y);
    flow = float[4](a.x, a.y, b.x, b.y);
    return;
  }
#endif
  [[unroll]] for (uint k = 0u; k < 4u; ++k)
    flow[k] = float(x_last.v[XHWC == 2u ? i * 4u + k : XHWC == 1u ? i * 32u + 24u + k : (24u + k) * plane + i]);
}

// La fin au pixel (x, y), d'indice i, depuis z : les canaux 0 à 4 de Z du dernier bloc en ce point (flot,
// masque avant sa sigmoïde).
void finish_pixel(uint x, uint y, uint i, uint plane, float z[5]) {
  float flow[4];
  accumulated_flow(i, plane, flow);
  float fl[4];
  [[unroll]] for (uint k = 0u; k < 4u; ++k) {
    precise float sum = flow[k] + z[k];
    fl[k] = rounded(sum);
  }
  float sig = rounded(1.0 / (1.0 + exp(-z[4])));
  if (MOTION == 1u) {
    [[unroll]] for (uint k = 0u; k < 4u; ++k) image.v[k * plane + i] = KIRARI_TENSOR(fl[k]);
    mask.v[i] = KIRARI_TENSOR(sig);
    return;
  }
  float warped[6];
  [[unroll]] for (uint n = 0u; n < 2u; ++n) {
    FusedTap tap = pixel_tap(x, y, fl[2u * n], fl[2u * n + 1u], pc.width, pc.height);
    [[unroll]] for (uint ch = 0u; ch < 3u; ++ch)
      warped[3u * n + ch] = rounded(CUBIC == 1u ? plane_cubic(3u * n + ch, tap) : plane_tap(3u * n + ch, tap));
  }
  float rest = rounded(1.0 - sig);
  [[unroll]] for (uint ch = 0u; ch < 3u; ++ch) {
    precise float v = rounded(warped[ch] * sig) + rounded(warped[3u + ch] * rest);
    image.v[ch * plane + i] = KIRARI_TENSOR(v);
  }
}

#endif  // KIRARI_RIFE_FUSED_FINISH_GLSL
