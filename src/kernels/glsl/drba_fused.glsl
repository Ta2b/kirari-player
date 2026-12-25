// Glue of fused DistilDRBA (kernels/spec/drba_fused.h), shared by the drba_fused_pre, _post, _glue and _finish kernels:
// the counterpart of the assembly and the end of the CUDA backend (gpu/nvidia/nets/drba/glue.cuh, end.cu). The warp
// grid is in FP32, from the position in pixels (rife_fused.glsl, pixel_tap). Included after tensor.glsl
// and rife_fused.glsl (rounded, pixel_tap, bilinear_blend).
#ifndef KIRARI_DRBA_FUSED_GLSL
#define KIRARI_DRBA_FUSED_GLSL

// The side of the graph chosen: true if tau < 1 (image 0), false otherwise (image 2); tau = 2 × plane 6 of
// pair01.
bool drba_before(float half_tau) {
  float tau = 2.0 * half_tau;
  return clamp((1.0 - tau) * 4096.0, 0.0, 1.0) >= 0.5;
}

// The plane of X_1 or X_2 that holds channel c, 0-8 (the images of the trio) or 9-56 (their encodings): image n
// is in the slot (first + n) modulo 3 (gpu/image_ring.h), where the next trios read it without a copy.
uint drba_slot(uint n, uint first) {
  const uint slot = first + n;
  return slot < 3u ? slot : slot - 3u;
}

uint drba_kept_plane(uint c, uint first) {
  if (c < 9u) return 3u * drba_slot(c / 3u, first) + c % 3u;
  return 9u + 16u * drba_slot((c - 9u) / 16u, first) + (c - 9u) % 16u;
}

// Half-pixel bilinear Resize of factor s (source coordinates clamped): the four neighbors and fractions.
struct DrbaEnlarge {
  uint x0;
  uint x1;
  uint y0;
  uint y1;
  float wx;
  float wy;
};

DrbaEnlarge drba_enlarge(uint px, uint py, uint s, uint zh, uint zw) {
  float inv = 1.0 / float(s);
  precise float sy = (float(py) + 0.5) * inv - 0.5;
  precise float sx = (float(px) + 0.5) * inv - 0.5;
  sy = min(max(sy, 0.0), float(zh - 1u));
  sx = min(max(sx, 0.0), float(zw - 1u));
  DrbaEnlarge e;
  e.y0 = uint(sy);
  e.x0 = uint(sx);
  e.y1 = min(e.y0 + 1u, zh - 1u);
  e.x1 = min(e.x0 + 1u, zw - 1u);
  e.wy = sy - float(e.y0);
  e.wx = sx - float(e.x0);
  return e;
}

// DepthToSpace (CRD, 2) read on the fly: Z[c][zy][zx] = Y[4c + 2 (zy & 1) + (zx & 1)][zy >> 1][zx >> 1]. The
// kernel that includes this file defines DRBA_Y(index): the read of Y.
#define DRBA_READ_Z(c, zy, zx, zh, zw) \
  float(DRBA_Y(((4u * (c) + 2u * ((zy) & 1u) + ((zx) & 1u)) * ((zh) / 2u) + ((zy) >> 1u)) * ((zw) / 2u) + ((zx) >> 1u)))

#endif  // KIRARI_DRBA_FUSED_GLSL
