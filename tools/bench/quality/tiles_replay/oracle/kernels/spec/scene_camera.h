// Frozen copy, kept only as tiles_replay's oracle: the scene map (NVOF) it describes is retired from the
// player. The files it cites (app/play/scene_map.cpp, gpu/nvidia/scene_*.cu, carte_lecteur.py,
// nvof_mesures.py, carte_rejeu) no longer exist outside git history; the product's code is not here.
//
// Contract of the refinement of the scene map's camera (the camera gate of the NVIDIA flow plan, the bench's
// method: tools/bench/quality/nvof_mesures.py, refine_affine and photo_residual). The affine model the map
// fits on the NVOF vectors (ref::scene_camera_of) is biased below the pixel on slow cameras (on a slow pan of
// the bench, NVOF invents a shear of about 2 pixels at 720p); global Lucas-Kanade on the background pixels
// removes it. On the bench's per-pair measurements, 391 pairs out of 407 thus pass the gate (median
// difference below 0.5 pixel at 720p, at least 40 % background).
//
// Frame of reference. Flow pixels (spec/scene_flow.h), the centre of pixel (i, j) at (i + 1/2, j + 1/2);
// reduced coordinates X = (i + 1/2 − cx) / s, Y = (j + 1/2 − cy) / s (scene_camera_frame), in float. Model p
// (6 doubles, read as float per pixel): the point (x, y) of a is at (x + dx, y + dy) in b, with dx = p0 + p1
// X + p2 Y and dy = p3 + p4 X + p5 Y; b is therefore read at (i + dx, j + dy), pixel indices.
//
// Inputs: the pair's flow lumas, a and b (8 bits, W × H), the starting model (NVOF's) and the background
// tiles (cols × rows, those the fit kept).
//
// Refinement. The lumas blurred by a (2r + 1)² box: mean, edges repeated, in float, sum along the row then
// along the column, each in the order of offsets from −r to r, then × 1/(2r + 1)². r is kRefineCoarseRadius
// for kRefineSteps steps (the reach), then kRefineFineRadius for kRefineSteps steps (the precision). A
// Gauss-Newton step on the pixels (i, j) of the background tiles whose i and j are multiples of kRefineStride
// (scene_warp_term, scene_refine_terms):
//   the pixel counts if 1 ≤ i + dx < W − 2 and 1 ≤ j + dy < H − 2;
//   w = B(i + dx, j + dy) (bilinear), gx and gy: centred differences of B at ±1 pixel of the point;
//   e = A(i, j) − w; J = (gx, gx X, gx Y, gy, gy X, gy Y);
//   Huber weight: 1 if |e| ≤ c, c / |e| otherwise, c = kRefineHuber × max(m, kRefineHuberFloor), m the median
//   of the step's |e| read from scene_refine_bin's histogram (scene_refine_median);
//   H = Σ weight J Jᵀ, g = Σ weight J e, in double; p += H⁻¹ g (scene_refine_solve).
// H ill-conditioned (ratio of its eigenvalues beyond kRefineMaxCondition, or a zero eigenvalue): the step is
// not made, nor any other; p stays that of the last step.
//
// Check, the one the camera gate measures, on each tile of the image (background or not). Lumas blurred in (2
// kCheckRadius + 1)², kCheckSteps Lucas-Kanade steps on the offset (sx, sy) that remains after the refined
// model, on all the pixels of the tile in the image (scene_warp_term, at the point i + dx + sx): sums Σ gx²,
// Σ gx gy, Σ gy², Σ gx e, Σ gy e and the number of pixels counted, then scene_check_step. Returns (sx, sy,
// l1, l2, pixels) of the last step. At the first step, on the model alone, also Σ |e|, the number of moving
// pixels (scene_pixel_moving), of those that move by brightening (e < 0: b brighter than a) and of those that
// change by a sharp edge (scene_change_sharp), returned per counted pixel (scene_check_seen): the difference
// after the camera, what the map sees of a drawing moving apart from it or of a light changing in place
// (ref::scene_motion_of). At the last step, Σ |e| per counted pixel again, at the previous step's offset
// (scene_check_settled): what the tile's realignment explains of it. ref::scene_camera_apply draws the
// camera's difference from the background tiles only.
//
// Reference: ref::scene_camera_refine (kernels/ref/scene_camera.cpp); port: gpu/nvidia
// (scene_camera_kernels.cu). The port's sums are in float per thread then in double: the result follows the
// reference within rounding, not to the bit.
#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "kernels/spec/fp_off_begin.h"  // IWYU pragma: keep

#if defined(__CUDACC__)
#define KIRARI_SCENE_HD __host__ __device__
#else
#define KIRARI_SCENE_HD
#endif

namespace kirari::kernels {

namespace scene {
inline constexpr int kRefineCoarseRadius = 3;  // 7 × 7 blur: the reach of the first steps
inline constexpr int kRefineFineRadius = 1;    // 3 × 3 blur: the precision of the last ones
inline constexpr int kRefineSteps = 3;         // Gauss-Newton steps per blur
// One pixel in two in x and in y: 6 parameters, tens of thousands of background pixels at 960 × 540, and the
// cost on the SMs divided by four (the per-frame time gate is 0.3 ms).
inline constexpr int kRefineStride = 2;
inline constexpr int kRefineMinPixels = 1000;  // flow pixels of the background tiles, otherwise no refinement
inline constexpr double kRefineMaxCondition = 1e8;     // ratio of H's eigenvalues at most
inline constexpr float kRefineHuber = 2.5F * 1.4826F;  // × the median of |e|
inline constexpr float kRefineHuberFloor = 0.25F;      // median taken at least at this, in codes
inline constexpr int kRefineBins = 256;                // histogram of |e|: 1/8 of a code per bin
inline constexpr float kRefineBinsPerCode = 8.0F;
inline constexpr int kRefineSums = 27;  // H (21, upper triangle row by row), then g (6)
inline constexpr int kCheckRadius = 1;  // 3 × 3 blur, the one of the last steps
inline constexpr int kCheckSteps = 2;
// Per-pixel structure (gradient levels²) of a resolved direction: above the grain, about 2 after the 3 × 3
// blur.
inline constexpr float kCheckFloor = 8.0F;
inline constexpr float kCheckClip = 2.0F;    // check offset per axis at most, flow pixels
inline constexpr float kCheckCover = 0.25F;  // share of a tile's pixels counted, at least
inline constexpr int kCheckMinTiles = 3;     // tiles measured at least for a difference
static_assert(kCheckRadius == kRefineFineRadius, "the check reuses the lumas of the last blur");
// A pixel moves after the camera if |e| exceeds what an offset of kMovingSlack pixels at 720p explains:
// |e| > kMovingCodes + slack × |∇b| (scene_pixel_moving). Grain, blurred in 3 × 3, stays below 2 to 3 codes;
// a stroke misaligned by less than half a pixel (the camera gate) stays below the gradient term. Set without
// measurement, to be revisited on the "image" line of the player's map bench (carte_lecteur.py).
inline constexpr float kMovingCodes = 6.0F;
inline constexpr float kMovingSlack = 0.5F;  // pixels at 720p
// A pixel changes by a sharp edge if |∇e| = |∇a − ∇b| (at the displaced point) reaches kSharpEdge codes per
// pixel (scene_change_sharp): the edge of a mouth that opens, of an eye that blinks, of an object that
// appears (a step of 30 codes, blurred in 3 × 3, gives 10). A glow changes smoothly: 60 codes of peak over a
// radius of 8 pixels give less than 5. Set without measurement.
inline constexpr float kSharpEdge = 8.0F;
}  // namespace scene

// What the player asks for a pair, and what it reads back.
struct SceneCameraRequest {
  std::array<double, 6> model{};         // start: NVOF's affine model, frame of reference above
  std::vector<std::uint8_t> background;  // cols × rows, 1: background tile
};

struct SceneTileCheck {
  float sx = 0.0F;  // offset remaining after the model, flow pixels
  float sy = 0.0F;
  float l1 = 0.0F;  // eigenvalues of the last step's structure tensor (sums over the tile)
  float l2 = 0.0F;
  float pixels = 0.0F;  // pixels counted at the last step
  // At the first step, on the model alone: mean difference |e| (codes, blurred lumas), share of moving pixels
  // (scene_pixel_moving), of those that move by brightening (e < 0) and of those that move by a sharp edge,
  // over the counted pixels.
  float error = 0.0F;
  float moving = 0.0F;
  float brighter = 0.0F;
  float sharp = 0.0F;  // share of the pixels that move and change by a sharp edge (scene_change_sharp)
  // At the last step: mean difference |e| at the previous step's offset. Well below error if the tile moved
  // (the realignment explains it), barely less if its light changed.
  float settled = 0.0F;
};
static_assert(sizeof(SceneTileCheck) == 10 * sizeof(float));

struct SceneCameraRefined {
  std::array<double, 6> model{};      // refined; the request's one if no step was made
  int steps = 0;                      // Gauss-Newton steps made, 2 × kRefineSteps at most
  std::vector<SceneTileCheck> tiles;  // cols × rows
};

struct SceneCameraFrame {
  float cx = 0.0F;
  float cy = 0.0F;
  float inv_scale = 1.0F;  // 1 / s
};

// The frame of reference of a flow image of width × height: centre, and s = max(1, max(W, H) / 2). That of
// the fit on the tiles (ref::scene_camera_of), where the tiles are at their centre.
KIRARI_SCENE_HD inline SceneCameraFrame scene_camera_frame(int width, int height) {
  const float half = 0.5F * static_cast<float>(width > height ? width : height);
  return {0.5F * static_cast<float>(width), 0.5F * static_cast<float>(height),
          1.0F / (half > 1.0F ? half : 1.0F)};
}

// Reduced coordinates and displacement of model p at pixel (i, j).
struct SceneModelAt {
  float x = 0.0F;
  float y = 0.0F;
  float dx = 0.0F;
  float dy = 0.0F;
};
KIRARI_SCENE_HD inline SceneModelAt scene_model_at(const float* p, const SceneCameraFrame& f, int i, int j) {
  SceneModelAt m;
  m.x = (static_cast<float>(i) + 0.5F - f.cx) * f.inv_scale;
  m.y = (static_cast<float>(j) + 0.5F - f.cy) * f.inv_scale;
  m.dx = p[0] + p[1] * m.x + p[2] * m.y;
  m.dy = p[3] + p[4] * m.x + p[5] * m.y;
  return m;
}

// Bilinear read of img (width wide) at (x, y), pixel indices; x0 + 1 and y0 + 1 inside the image.
KIRARI_SCENE_HD inline float scene_bilinear(const float* img, int width, float x, float y) {
  const int x0 = static_cast<int>(x);
  const int y0 = static_cast<int>(y);
  const float fx = x - static_cast<float>(x0);
  const float fy = y - static_cast<float>(y0);
  const float* r0 = img + static_cast<std::size_t>(y0) * static_cast<std::size_t>(width) + x0;
  const float* r1 = r0 + width;
  const float top = r0[0] + fx * (r0[1] - r0[0]);
  const float bottom = r1[0] + fx * (r1[1] - r1[0]);
  return top + fy * (bottom - top);
}

// A pixel's term: gradient of b at the displaced point and difference to a; valid is false outside the image.
struct SceneWarpTerm {
  float gx = 0.0F;
  float gy = 0.0F;
  float e = 0.0F;
  bool valid = false;
};
KIRARI_SCENE_HD inline SceneWarpTerm scene_warp_term(const float* a, const float* b, int width, int height,
                                                     int i, int j, float dx, float dy) {
  SceneWarpTerm t;
  const float xs = static_cast<float>(i) + dx;
  const float ys = static_cast<float>(j) + dy;
  // Written so that a NaN does not count.
  if (!(xs >= 1.0F && xs < static_cast<float>(width - 2) && ys >= 1.0F &&
        ys < static_cast<float>(height - 2)))
    return t;
  const float w = scene_bilinear(b, width, xs, ys);
  t.gx = 0.5F * (scene_bilinear(b, width, xs + 1.0F, ys) - scene_bilinear(b, width, xs - 1.0F, ys));
  t.gy = 0.5F * (scene_bilinear(b, width, xs, ys + 1.0F) - scene_bilinear(b, width, xs, ys - 1.0F));
  t.e = a[static_cast<std::size_t>(j) * static_cast<std::size_t>(width) + static_cast<std::size_t>(i)] - w;
  t.valid = true;
  return t;
}

// The bin of |e| in the step's histogram, and the median read from it (the middle of the bin where the
// cumulative count reaches half, rounded up).
KIRARI_SCENE_HD inline int scene_refine_bin(float abs_e) {
  const float bin = abs_e * scene::kRefineBinsPerCode;
  return bin < static_cast<float>(scene::kRefineBins - 1) ? static_cast<int>(bin) : scene::kRefineBins - 1;
}
KIRARI_SCENE_HD inline float scene_refine_median(const unsigned* histogram, unsigned count) {
  const unsigned half = (count + 1U) / 2U;
  unsigned run = 0;
  for (int k = 0; k < scene::kRefineBins; ++k) {
    run += histogram[k];
    if (count > 0U && run >= half) return (static_cast<float>(k) + 0.5F) / scene::kRefineBinsPerCode;
  }
  return 0.0F;
}
KIRARI_SCENE_HD inline float scene_huber_weight(float e, float median) {
  const float c =
      scene::kRefineHuber * (median > scene::kRefineHuberFloor ? median : scene::kRefineHuberFloor);
  const float magnitude = e < 0.0F ? -e : e;
  return magnitude <= c ? 1.0F : c / magnitude;
}

// A pixel's 27 contributions: H (upper triangle) then g, already weighted.
KIRARI_SCENE_HD inline void scene_refine_terms(const SceneWarpTerm& t, const SceneModelAt& m, float weight,
                                               float* out) {
  const float jac[6] = {t.gx, t.gx * m.x, t.gx * m.y, t.gy, t.gy * m.x, t.gy * m.y};
  int k = 0;
  for (int r = 0; r < 6; ++r) {
    const float wr = weight * jac[r];
    for (int c = r; c < 6; ++c) out[k++] = wr * jac[c];
  }
  for (int r = 0; r < 6; ++r) out[21 + r] = weight * jac[r] * t.e;
}

// A Jacobi rotation of the symmetric matrix e, which cancels e[a][b].
KIRARI_SCENE_HD inline void scene_jacobi_rotate(double (&e)[6][6], int a, int b) {
  if (e[a][b] == 0.0) return;
  const double theta = (e[b][b] - e[a][a]) / (2.0 * e[a][b]);
  const double t = (theta >= 0.0 ? 1.0 : -1.0) / (fabs(theta) + sqrt(theta * theta + 1.0));
  const double co = 1.0 / sqrt(t * t + 1.0);
  const double si = t * co;
  for (int r = 0; r < 6; ++r) {
    const double ra = e[r][a];
    const double rb = e[r][b];
    e[r][a] = co * ra - si * rb;
    e[r][b] = si * ra + co * rb;
  }
  for (int c = 0; c < 6; ++c) {
    const double ac = e[a][c];
    const double bc = e[b][c];
    e[a][c] = co * ac - si * bc;
    e[b][c] = si * ac + co * bc;
  }
}

// H well enough conditioned: eigenvalues (Jacobi) all positive, the largest at most kRefineMaxCondition times
// the smallest.
KIRARI_SCENE_HD inline bool scene_refine_conditioned(const double (&h)[6][6]) {
  double e[6][6];
  for (int r = 0; r < 6; ++r) {
    for (int c = 0; c < 6; ++c) e[r][c] = h[r][c];
  }
  for (int sweep = 0; sweep < 50; ++sweep) {
    double off = 0.0;
    double diag = 0.0;
    for (int r = 0; r < 6; ++r) {
      diag += e[r][r] * e[r][r];
      for (int c = r + 1; c < 6; ++c) off += e[r][c] * e[r][c];
    }
    if (!(off > 1e-30 * diag)) break;
    for (int a = 0; a < 5; ++a) {
      for (int b = a + 1; b < 6; ++b) scene_jacobi_rotate(e, a, b);
    }
  }
  double low = e[0][0];
  double high = e[0][0];
  for (int r = 1; r < 6; ++r) {
    low = e[r][r] < low ? e[r][r] : low;
    high = e[r][r] > high ? e[r][r] : high;
  }
  return low > 0.0 && high <= scene::kRefineMaxCondition * low;
}

// H delta = g by Cholesky (H = L Lᵀ); false if H is not positive definite or if delta is out of proportion.
KIRARI_SCENE_HD inline bool scene_refine_cholesky(const double (&h)[6][6], const double* g, double* delta) {
  double l[6][6] = {};
  for (int r = 0; r < 6; ++r) {
    for (int c = 0; c <= r; ++c) {
      double s = h[r][c];
      for (int q = 0; q < c; ++q) s -= l[r][q] * l[c][q];
      if (r != c) {
        l[r][c] = s / l[c][c];
      } else if (s > 0.0) {
        l[r][r] = sqrt(s);
      } else {
        return false;
      }
    }
  }
  double y[6];
  for (int r = 0; r < 6; ++r) {
    double s = g[r];
    for (int q = 0; q < r; ++q) s -= l[r][q] * y[q];
    y[r] = s / l[r][r];
  }
  bool bounded = true;
  for (int r = 5; r >= 0; --r) {
    double s = y[r];
    for (int q = r + 1; q < 6; ++q) s -= l[q][r] * delta[q];
    delta[r] = s / l[r][r];
    bounded = bounded && fabs(delta[r]) < 1e6;  // NaN included
  }
  return bounded;
}

// The Gauss-Newton step: false, p unchanged, if H is ill-conditioned (scene_refine_conditioned); otherwise p
// += H⁻¹ g (scene_refine_cholesky).
KIRARI_SCENE_HD inline bool scene_refine_solve(const double* sums, double* p) {
  double h[6][6];
  int k = 0;
  for (int r = 0; r < 6; ++r) {
    for (int c = r; c < 6; ++c) {
      h[r][c] = sums[k];
      h[c][r] = sums[k];
      ++k;
    }
  }
  double delta[6];
  if (!scene_refine_conditioned(h) || !scene_refine_cholesky(h, sums + 21, delta)) return false;
  for (int r = 0; r < 6; ++r) p[r] += delta[r];
  return true;
}

// A step of a tile's check: structure tensor, each direction textured enough resolved, the other left alone
// (on an edge, the difference along the edge is undetermined).
struct SceneCheckSums {
  float xx = 0.0F;
  float xy = 0.0F;
  float yy = 0.0F;
  float bx = 0.0F;
  float by = 0.0F;
  float pixels = 0.0F;
  float error = 0.0F;     // Σ |e|
  float moving = 0.0F;    // moving pixels
  float brighter = 0.0F;  // of which those that brighten (e < 0)
  float sharp = 0.0F;     // of which those that change by a sharp edge
};
KIRARI_SCENE_HD inline void scene_check_step(const SceneCheckSums& s, SceneTileCheck& out) {
  const float half = 0.5F * (s.xx + s.yy);
  const float d = 0.5F * (s.xx - s.yy);
  const float disc = sqrtf(d * d + s.xy * s.xy);
  out.l1 = half + disc;
  out.l2 = half - disc;
  out.pixels = s.pixels;
  const float theta = 0.5F * atan2f(2.0F * s.xy, s.xx - s.yy);
  const float c = cosf(theta);
  const float si = sinf(theta);
  const float floor = scene::kCheckFloor * (s.pixels > 1.0F ? s.pixels : 1.0F);
  const float p1 = out.l1 >= floor ? (c * s.bx + si * s.by) / (out.l1 > 1e-6F ? out.l1 : 1e-6F) : 0.0F;
  const float p2 = out.l2 >= floor ? (c * s.by - si * s.bx) / (out.l2 > 1e-6F ? out.l2 : 1e-6F) : 0.0F;
  const float ux = p1 * c - p2 * si;
  const float uy = p1 * si + p2 * c;
  out.sx += ux < -scene::kCheckClip ? -scene::kCheckClip : (ux > scene::kCheckClip ? scene::kCheckClip : ux);
  out.sy += uy < -scene::kCheckClip ? -scene::kCheckClip : (uy > scene::kCheckClip ? scene::kCheckClip : uy);
}

// scene_pixel_moving's tolerance for a flow of height lines: kMovingSlack pixels at 720p.
KIRARI_SCENE_HD inline float scene_moving_slack(int height) {
  return scene::kMovingSlack * static_cast<float>(height) / 720.0F;
}
// The pixel moves after the camera: its difference is not that of an offset of at most slack pixels.
KIRARI_SCENE_HD inline bool scene_pixel_moving(const SceneWarpTerm& t, float slack) {
  const float magnitude = t.e < 0.0F ? -t.e : t.e;
  return magnitude > scene::kMovingCodes + slack * sqrtf(t.gx * t.gx + t.gy * t.gy);
}
// The change of pixel (i, j) has a sharp edge: |∇a(i, j) − (t.gx, t.gy)| ≥ kSharpEdge, ∇a in centred
// differences (one-sided at the image's edge).
KIRARI_SCENE_HD inline bool scene_change_sharp(const float* a, int width, int height, int i, int j,
                                               const SceneWarpTerm& t) {
  const int il = i > 0 ? i - 1 : i;
  const int ir = i + 1 < width ? i + 1 : i;
  const int ju = j > 0 ? j - 1 : j;
  const int jd = j + 1 < height ? j + 1 : j;
  const std::size_t w = static_cast<std::size_t>(width);
  const float* row = a + static_cast<std::size_t>(j) * w;
  const float ax = ir > il ? (row[ir] - row[il]) / static_cast<float>(ir - il) : 0.0F;
  const float ay = jd > ju ? (a[static_cast<std::size_t>(jd) * w + static_cast<std::size_t>(i)] -
                              a[static_cast<std::size_t>(ju) * w + static_cast<std::size_t>(i)]) /
                                 static_cast<float>(jd - ju)
                           : 0.0F;
  const float ex = ax - t.gx;
  const float ey = ay - t.gy;
  return ex * ex + ey * ey >= scene::kSharpEdge * scene::kSharpEdge;
}
// The first step of the check: the difference after the camera, per counted pixel.
KIRARI_SCENE_HD inline void scene_check_seen(const SceneCheckSums& s, SceneTileCheck& out) {
  const float count = s.pixels > 1.0F ? s.pixels : 1.0F;
  out.error = s.error / count;
  out.moving = s.moving / count;
  out.brighter = s.brighter / count;
  out.sharp = s.sharp / count;
}
// The last step of the check: the difference that remains at the previous step's offset, per counted pixel.
KIRARI_SCENE_HD inline void scene_check_settled(const SceneCheckSums& s, SceneTileCheck& out) {
  out.settled = s.error / (s.pixels > 1.0F ? s.pixels : 1.0F);
}

}  // namespace kirari::kernels

#include "kernels/spec/fp_off_end.h"  // IWYU pragma: keep
