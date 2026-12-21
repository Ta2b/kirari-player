// Frozen copy, kept only as tiles_replay's oracle: the scene map (NVOF) it describes is retired from the
// player. The files it cites (app/play/scene_map.cpp, gpu/nvidia/scene_*.cu, carte_lecteur.py,
// nvof_mesures.py, carte_rejeu) no longer exist outside git history; the product's code is not here.
//
// The fit of the scene map's camera on its tiles (ref::scene_camera_of, kernels/ref/scene_flow.h): internal
// to the reference, between scene_flow.cpp (the tiles, the classification) and scene_fit.cpp (the fit).
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

#include "kernels/spec/scene_flow.h"

namespace kirari::kernels::ref::scene_fit {

// A tile read on the host: its means.
struct TileView {
  float cx = 0.0F;  // centre, flow pixels
  float cy = 0.0F;
  float mx = 0.0F;  // mean vector, flow pixels
  float my = 0.0F;
  float spread = 0.0F;   // standard deviation of the vectors
  float matched = 0.0F;  // share of safe vectors
  float texture = 0.0F;  // per pixel
  float change = 0.0F;   // mean |b − a|
  float shift = 0.0F;    // mean (b − a)
  float cost = 0.0F;     // mean cost of the vectors
  bool valid = false;
};

inline bool fit_candidate(const TileView& v) {
  return v.valid && v.matched >= scene::kFitMatched && v.texture >= scene::kFitTexture &&
         v.spread <= scene::kSpreadMax;
}

inline float texture_weight(const TileView& v) {
  return std::clamp(v.texture / scene::kTextureFloor, 0.0F, 1.0F);
}

// The model's displacement at (x, y): d = (c0 + c1 x + c2 y, c3 + c4 x + c5 y), flow pixels.
struct Displacement {
  std::array<double, 6> c{};
  double dx(double x, double y) const { return c[0] + c[1] * x + c[2] * y; }
  double dy(double x, double y) const { return c[3] + c[4] * x + c[5] * y; }
};

struct CameraFit {
  bool fit = false;
  Displacement model;  // in centred and reduced coordinates
  double residual = 0.0;
  std::vector<std::uint8_t> background;  // per tile: kept in the last round
};

// The median, numpy's: the mean of the two middle values for an even count.
double median_of(std::vector<double> values);

// The camera on the views tiles, frame of reference centred at (cx, cy) and reduced by scale; unit: flow
// pixels per pixel at 720p. fit is false if too few tiles remain.
CameraFit fit_camera(const std::vector<TileView>& views, double cx, double cy, double scale, double unit);

}  // namespace kirari::kernels::ref::scene_fit
