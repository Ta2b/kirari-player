// CUDA backend loaded as the player loads it (by its path), on the RTX: warp and blend by the motion, RIFE's
// input, measurements of a pair, RTX HDR, and AnimeJaNai's real SPAN model if it is installed (read in place,
// never copied). Without an NVIDIA GPU, each test SKIPs.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cuda_runtime_api.h>
#include <filesystem>
#include <fstream>
#include <memory>
#include <type_traits>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "backend_fixture.h"
#include "backend_frames.h"
#include "core/utf8_path.h"
#include "gpu/backend.h"
#include "gpu/rife_trials.h"
#include "gpu/span_fp8/onnx_weights.h"
#include "gpu/span_fp8/package.h"
#include "kernels/ref/color.h"
#include "kernels/ref/half.h"
#include "kernels/ref/resample.h"
#include "kernels/ref/warp.h"
#include "kernels/spec/detect.h"
#include "kernels/spec/resample.h"
#include "kernels/spec/rife.h"
#include "kernels/spec/tolerance.h"
#include "lower/import.h"
#include "lower/interpreter.h"
#include "node_parity.h"
#include "onnx/sha256.h"

namespace {

using namespace kirari;
using namespace kirari::test;

// Motion in pw × ph planes, image in the area window; images 1.5 times larger (motion estimated at 720p, warp
// at 1080p). tolerance: the accepted difference from the reference, for warp_blend and warp_blend_poses.
struct WarpCase {
  int pw = 0;
  int ph = 0;
  int w = 0;
  int h = 0;
  kernels::Window area;
  double tolerance = 0.0;
  double max_nmse = 1e-5;  // the node's parity (node_parity.h)
  // Non-zero: the warp with poses (pose instant from the flow, interpolated between the motion's points) is
  // judged at this NMSE threshold rather than at the largest difference, which concentrates on the drawing's
  // motion edges.
  double poses_max_nmse = 0.0;
  std::uint32_t trials = 0;  // BackendInit::trials
};

void check_warp(const WarpCase& wc) {
  const int pw = wc.pw;
  const int ph = wc.ph;
  const int w = wc.w;
  const int h = wc.h;
  const kernels::Window area = wc.area;
  const auto q = [](float v) { return kernels::ref::half_to_float(kernels::ref::float_to_half(v)); };
  kernels::ref::Motion motion;
  for (auto& plane : motion.flow) plane = kernels::PlaneF(pw, ph);
  motion.mask = kernels::PlaneF(pw, ph);
  motion.area = area;
  std::vector<float> flow(static_cast<std::size_t>(4 * pw * ph));
  std::vector<float> mask(static_cast<std::size_t>(pw * ph));
  for (int y = 0; y < ph; ++y) {
    for (int x = 0; x < pw; ++x) {
      for (int c = 0; c < 4; ++c) {
        const float v =
            q(4.0F * std::sin(0.21F * static_cast<float>(x + 3 * c) + 0.37F * static_cast<float>(y)));
        motion.flow[static_cast<std::size_t>(c)].at(x, y) = v;
        flow[static_cast<std::size_t>((c * ph + y) * pw + x)] = v;
      }
      const float m =
          q(0.5F + 0.3F * std::cos(0.17F * static_cast<float>(x) - 0.23F * static_cast<float>(y)));
      motion.mask.at(x, y) = m;
      mask[static_cast<std::size_t>(y * pw + x)] = m;
    }
  }
  kernels::RgbImage a(w, h);
  kernels::RgbImage b(w, h);
  std::vector<float> va(static_cast<std::size_t>(3 * w * h));
  std::vector<float> vb(va.size());
  for (int c = 0; c < 3; ++c) {
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        const std::size_t i = static_cast<std::size_t>((c * h + y) * w + x);
        va[i] = q(0.5F + 0.4F * std::sin(0.3F * static_cast<float>(x) + 0.5F * static_cast<float>(c) +
                                         0.1F * static_cast<float>(y)));
        vb[i] = q(0.5F + 0.4F * std::cos(0.2F * static_cast<float>(y) - 0.4F * static_cast<float>(c) +
                                         0.15F * static_cast<float>(x)));
        a.planes[static_cast<std::size_t>(c)].at(x, y) = va[i];
        b.planes[static_cast<std::size_t>(c)].at(x, y) = vb[i];
      }
    }
  }
  Loaded loaded(wc.trials);
  REQUIRE(loaded.backend != nullptr);
  auto alloc = [&](std::int64_t c, std::int64_t hh, std::int64_t ww) {
    auto t = loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, c, hh, ww}});
    REQUIRE(t);
    return std::move(*t);
  };
  auto ta = alloc(3, h, w);
  auto tb = alloc(3, h, w);
  auto out = alloc(3, h, w);
  auto tflow = alloc(4, ph, pw);
  auto tmask = alloc(1, ph, pw);
  upload(ta->tensor(), va);
  upload(tb->tensor(), vb);
  upload(tflow->tensor(), flow);
  upload(tmask->tensor(), mask);
  const gpu::Motion gm{.flow = tflow->tensor(), .mask = tmask->tensor(), .area = area};
  // The images read bilinearly, then by Catmull-Rom (Motion::warp), against the same reference.
  for (const kernels::RifeWarp warp : {kernels::RifeWarp::Bilinear, kernels::RifeWarp::CatmullRom}) {
    for (const float t : {0.5F, 0.25F, 0.75F}) {
      CAPTURE(t, static_cast<int>(warp));
      gpu::Motion read = gm;
      read.warp = warp;
      kernels::ref::Motion reference = motion;
      reference.warp = warp;
      REQUIRE(loaded.backend->kernels()->warp_blend(ta->tensor(), tb->tensor(), read, t, out->tensor()));
      const auto got = download(out->tensor());
      const auto want = kernels::ref::warp_blend_at(a, b, reference, t);
      REQUIRE(want);
      double worst = 0.0;
      std::vector<float> wanted(got.size());
      for (int c = 0; c < 3; ++c) {
        for (int y = 0; y < h; ++y) {
          for (int x = 0; x < w; ++x) {
            const auto i = static_cast<std::size_t>((c * h + y) * w + x);
            wanted[i] = want->planes[static_cast<std::size_t>(c)].at(x, y);
            worst = std::max(worst, static_cast<double>(std::fabs(wanted[i] - got[i])));
          }
        }
      }
      CHECK(worst < wc.tolerance);
      check_node(
          std::string("warp.") + (warp == kernels::RifeWarp::CatmullRom ? "catmull-rom" : "bilineaire"), got,
          wanted, wc.max_nmse);
    }
  }
  // Keep the poses: the previous pair moved at 30 % (exact FP16 values), then was held.
  kernels::ref::Motion before = motion;
  std::vector<float> before_flow(flow.size());
  for (std::size_t i = 0; i < flow.size(); ++i) before_flow[i] = q(0.3F * flow[i]);
  for (int c = 0; c < 4; ++c) {
    for (int y = 0; y < ph; ++y) {
      for (int x = 0; x < pw; ++x)
        before.flow[static_cast<std::size_t>(c)].at(x, y) =
            before_flow[static_cast<std::size_t>((c * ph + y) * pw + x)];
    }
  }
  auto tbefore = alloc(4, ph, pw);
  upload(tbefore->tensor(), before_flow);
  const gpu::Motion gbefore{.flow = tbefore->tensor(), .mask = tmask->tensor(), .area = area};
  for (const bool held : {false, true}) {
    for (const float t : {0.25F, 0.5F, 0.75F}) {
      CAPTURE(held, t);
      REQUIRE(loaded.backend->kernels()->warp_blend_poses(ta->tensor(), tb->tensor(), gm,
                                                          held ? nullptr : &gbefore, t, out->tensor()));
      const auto got = download(out->tensor());
      const auto want = kernels::ref::warp_blend_poses(a, b, motion, held ? nullptr : &before, t);
      REQUIRE(want);
      double worst = 0.0;
      std::vector<float> wanted(got.size());
      for (int c = 0; c < 3; ++c) {
        for (int y = 0; y < h; ++y) {
          for (int x = 0; x < w; ++x) {
            const auto i = static_cast<std::size_t>((c * h + y) * w + x);
            wanted[i] = want->planes[static_cast<std::size_t>(c)].at(x, y);
            worst = std::max(worst, static_cast<double>(std::fabs(wanted[i] - got[i])));
          }
        }
      }
      const bool field = wc.poses_max_nmse > 0.0;
      if (!field) CHECK(worst < wc.tolerance);
      check_node(std::string("warp.poses") + (field ? ".flot" : "") + (held ? ".tenue" : ""), got, wanted,
                 field ? wc.poses_max_nmse : wc.max_nmse);
    }
  }
  const auto max = loaded.backend->kernels()->flow_max_now(gm);
  REQUIRE(max);
  const auto want_max = kernels::ref::flow_max(motion);
  REQUIRE(want_max);
  CHECK(*max == *want_max);
  // An instant outside ]0, 1[ and a malformed motion are refused by name.
  CHECK(loaded.backend->kernels()
            ->warp_blend(ta->tensor(), tb->tensor(), gm, 1.0F, out->tensor())
            .error()
            .code == RefusalCode::FieldOutOfRange);
  const gpu::Motion outside{
      .flow = tflow->tensor(),
      .mask = tmask->tensor(),
      .area = {.x = 0, .y = ph - area.height + 1, .width = area.width, .height = area.height}};
  CHECK(loaded.backend->kernels()
            ->warp_blend(ta->tensor(), tb->tensor(), outside, 0.5F, out->tensor())
            .error()
            .code == RefusalCode::ShapeInvalid);
}

TEST_CASE("Backend CUDA : warp et mélange par le mouvement, contre la référence",
          "[backend_cuda][cuda][parity]") {
  if (!has_cuda()) SKIP("pas de GPU NVIDIA");
  // Widths of 80 and 120 bytes, off the 32-byte pitch of texture objects: the exact read, up to the output's
  // FP16 rounding.
  check_warp({.pw = 40,
              .ph = 32,
              .w = 60,
              .h = 36,
              .area = {.x = 0, .y = 4, .width = 40, .height = 24},
              .tolerance = 2e-3});
}

TEST_CASE("Backend CUDA : warp exact aux largeurs de 128 et 192 octets (C01-01)", "[backend_cuda][cuda]") {
  if (!has_cuda()) SKIP("pas de GPU NVIDIA");
  // Widths of 128 and 192 bytes: the read stays exact, up to the output's FP16 rounding.
  check_warp({.pw = 64,
              .ph = 48,
              .w = 96,
              .h = 48,
              .area = {.x = 0, .y = 8, .width = 64, .height = 32},
              .tolerance = 2e-3});
}

// The pose instant from the flow (kTrialPoseField, the player's default): computed at the motion's points
// then interpolated; the warp without poses does not change, the warp with poses stays close to the exact
// reference.
TEST_CASE("Backend CUDA : warp avec l'instant des poses au flot, près de la référence",
          "[backend_cuda][cuda][pose_field][parity]") {
  if (!has_cuda()) SKIP("pas de GPU NVIDIA");
  check_warp({.pw = 40,
              .ph = 32,
              .w = 80,
              .h = 48,
              .area = {.x = 0, .y = 4, .width = 40, .height = 24},
              .tolerance = 2e-3,
              .poses_max_nmse = 1e-2,  // measured 3.8e-3 at worst on this drawing (65.5 dB at worst on the
                                       // clips)
              .trials = gpu::kTrialPoseField});
}

TEST_CASE("Backend CUDA : entrée de RIFE, 11 plans remplis, puis recadrage de la fenêtre",
          "[backend_cuda][cuda][rife]") {
  if (!has_cuda()) SKIP("pas de GPU NVIDIA");
  constexpr int w = 64;
  constexpr int h = 36;  // padded to 64: 14 rows above (even number), 14 below
  const kernels::RifeGeometry g = kernels::rife_geometry(w, h);
  REQUIRE(g.padded_height == 64);
  REQUIRE(g.top == 14);
  Loaded loaded;
  REQUIRE(loaded.backend != nullptr);
  auto a = loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, 3, h, w}});
  auto b = loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, 3, h, w}});
  auto input =
      loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, 11, g.padded_height, g.padded_width}});
  auto back = loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, 3, h, w}});
  REQUIRE(a);
  REQUIRE(b);
  REQUIRE(input);
  REQUIRE(back);
  const std::vector<float> va = ramp(w, h);
  std::vector<float> vb = ramp(w, h);
  for (float& v : vb) v += 0.25F;
  upload((*a)->tensor(), va);
  upload((*b)->tensor(), vb);
  REQUIRE(loaded.backend->kernels()->rife_input((*a)->tensor(), (*b)->tensor(), 0.25F, (*input)->tensor()));
  const auto got = download((*input)->tensor());
  const int pw = g.padded_width;
  const int ph = g.padded_height;
  const auto plane = [&](int c, int x, int y) {
    return got[static_cast<std::size_t>((c * ph + y) * pw + x)];
  };
  const float tol = 1e-3F;
  CHECK(std::fabs(plane(0, 5, g.top + 3) - va[static_cast<std::size_t>(3 * w + 5)]) < tol);
  CHECK(std::fabs(plane(5, 7, g.top) - vb[static_cast<std::size_t>(2 * h * w + 7)]) < tol);
  CHECK(plane(1, 5, 0) == 0.0F);       // studio black above
  CHECK(plane(4, 5, ph - 1) == 0.0F);  // and below
  CHECK(std::fabs(plane(6, 9, 9) - 0.25F) < tol);
  CHECK(std::fabs(plane(7, 0, 0) - kernels::rife_mesh(0, pw)) < tol);
  CHECK(std::fabs(plane(8, 0, ph - 1) - kernels::rife_mesh(ph - 1, ph)) < tol);
  CHECK(std::fabs(plane(9, 3, 3) - kernels::rife_mesh_step(pw)) < 1e-4F);
  CHECK(std::fabs(plane(10, 3, 3) - kernels::rife_mesh_step(ph)) < 1e-4F);

  // Cropping: planes 0 to 2 of the input give back a, to the bit.
  auto rgb = loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, 3, ph, pw}});
  REQUIRE(rgb);
  REQUIRE(cudaMemcpy(reinterpret_cast<void*>((*rgb)->tensor().handle),
                     reinterpret_cast<const void*>((*input)->tensor().handle),
                     static_cast<std::size_t>(3 * ph * pw) * 2, cudaMemcpyDeviceToDevice) == cudaSuccess);
  REQUIRE(loaded.backend->kernels()->rife_crop((*rgb)->tensor(), (*back)->tensor()));
  const auto cropped = download((*back)->tensor());
  double worst = 0.0;
  for (std::size_t i = 0; i < cropped.size(); ++i) {
    worst = std::max(worst, static_cast<double>(std::fabs(cropped[i] - kernels::ref::round_to_half(va[i]))));
  }
  CHECK(worst == 0.0);

  // Named refusals: instant outside ]0, 1[, sizes that do not go together.
  CHECK(loaded.backend->kernels()
            ->rife_input((*a)->tensor(), (*b)->tensor(), 1.0F, (*input)->tensor())
            .error()
            .code == RefusalCode::FieldOutOfRange);
  CHECK(loaded.backend->kernels()->rife_crop((*back)->tensor(), (*back)->tensor()).error().code ==
        RefusalCode::ShapeInvalid);
}

TEST_CASE("Backend CUDA : réduction Area de moitié, celle de l'échelle par paire",
          "[backend_cuda][cuda][rife]") {
  if (!has_cuda()) SKIP("pas de GPU NVIDIA");
  constexpr int w = 64;
  constexpr int h = 36;
  Loaded loaded;
  REQUIRE(loaded.backend != nullptr);
  auto full = loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, 3, h, w}});
  auto half = loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, 3, h / 2, w / 2}});
  REQUIRE(full);
  REQUIRE(half);
  const std::vector<float> values = ramp(w, h);
  upload((*full)->tensor(), values);
  REQUIRE(loaded.backend->kernels()->resample((*full)->tensor(), kernels::Filter::Area, (*half)->tensor()));
  const auto got = download((*half)->tensor());
  const auto in = [&](int c, int x, int y) {
    return kernels::ref::round_to_half(values[static_cast<std::size_t>((c * h + y) * w + x)]);
  };
  double worst = 0.0;
  for (int c = 0; c < 3; ++c) {
    for (int y = 0; y < h / 2; ++y) {
      for (int x = 0; x < w / 2; ++x) {
        const float mean = (in(c, 2 * x, 2 * y) + in(c, 2 * x + 1, 2 * y) + in(c, 2 * x, 2 * y + 1) +
                            in(c, 2 * x + 1, 2 * y + 1)) /
                           4.0F;
        const float out = got[static_cast<std::size_t>((c * (h / 2) + y) * (w / 2) + x)];
        worst = std::max(worst, static_cast<double>(std::fabs(out - mean)));
      }
    }
  }
  CHECK(worst < 1e-3);
  // Enlarging is not an Area reduction: refused; reducing in Spline36 neither.
  CHECK_FALSE(
      loaded.backend->kernels()->resample((*half)->tensor(), kernels::Filter::Area, (*full)->tensor()));
  CHECK_FALSE(
      loaded.backend->kernels()->resample((*full)->tensor(), kernels::Filter::Spline36, (*half)->tensor()));
}

TEST_CASE("Backend CUDA : agrandissement Spline36, celui de l'image du milieu de GMFSS",
          "[backend_cuda][cuda][gmfss]") {
  if (!has_cuda()) SKIP("pas de GPU NVIDIA");
  constexpr int w = 40;  // 40x24 to 60x36: the 1.5 ratio from 720p to 1080p
  constexpr int h = 24;
  constexpr int ow = 60;
  constexpr int oh = 36;
  Loaded loaded;
  REQUIRE(loaded.backend != nullptr);
  auto small = loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, 3, h, w}});
  auto large = loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, 3, oh, ow}});
  REQUIRE(small);
  REQUIRE(large);
  const std::vector<float> values = ramp(w, h);
  upload((*small)->tensor(), values);
  REQUIRE(
      loaded.backend->kernels()->resample((*small)->tensor(), kernels::Filter::Spline36, (*large)->tensor()));
  const auto got = download((*large)->tensor());
  kernels::RgbImage in(w, h);
  for (int c = 0; c < 3; ++c) {
    for (int i = 0; i < w * h; ++i) {
      in.planes[static_cast<std::size_t>(c)].data[static_cast<std::size_t>(i)] =
          kernels::ref::round_to_half(values[static_cast<std::size_t>(c * w * h + i)]);
    }
  }
  const auto want = kernels::ref::resize(in, ow, oh, kernels::Filter::Spline36);
  REQUIRE(want);
  double worst = 0.0;
  for (int c = 0; c < 3; ++c) {
    for (int i = 0; i < ow * oh; ++i) {
      const float expected = want->planes[static_cast<std::size_t>(c)].data[static_cast<std::size_t>(i)];
      const float out = got[static_cast<std::size_t>(c * ow * oh + i)];
      worst = std::max(worst, static_cast<double>(std::fabs(out - expected)));
    }
  }
  CHECK(worst < 2e-3);  // FP16 output, float weights in a single pass instead of two
}

TEST_CASE("Backend CUDA : mesures d'une paire, coupe de scène et pire bloc", "[backend_cuda][cuda][rife]") {
  if (!has_cuda()) SKIP("pas de GPU NVIDIA");
  constexpr int w = 64;
  constexpr int h = 36;
  Loaded loaded;
  REQUIRE(loaded.backend != nullptr);
  auto a = loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, 3, h, w}});
  auto b = loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, 3, h, w}});
  REQUIRE(a);
  REQUIRE(b);
  const std::vector<float> gray(static_cast<std::size_t>(3 * w * h), 0.5F);
  upload((*a)->tensor(), gray);
  upload((*b)->tensor(), gray);
  auto same = loaded.backend->kernels()->scores_now((*a)->tensor(), (*b)->tensor());
  REQUIRE(same);
  CHECK(same->identical);
  CHECK(same->worst_block == 0);
  CHECK_FALSE(kernels::is_scene_cut(same->scene_score));

  // The top-left 32 × 32 block brighter by 0.25 in R, G and B: luma +0.25.
  std::vector<float> lit = gray;
  for (int c = 0; c < 3; ++c) {
    for (int y = 0; y < 32; ++y) {
      for (int x = 0; x < 32; ++x) lit[static_cast<std::size_t>((c * h + y) * w + x)] = 0.75F;
    }
  }
  upload((*b)->tensor(), lit);
  auto moved = loaded.backend->kernels()->scores_now((*a)->tensor(), (*b)->tensor());
  REQUIRE(moved);
  CHECK_FALSE(moved->identical);
  CHECK(moved->worst_block == static_cast<std::uint32_t>(0.25F * 219.0F * 256.0F));
  // The cut score divides by the source's area, w × h, no longer by RIFE's filled area.
  const double area = static_cast<double>(w) * static_cast<double>(h);
  const double expected = 32.0 * 32.0 * 0.25 * (219.0 / 255.0) / area;
  CHECK(std::fabs(moved->scene_score - expected) < 1e-4);

  // A full-range source, where ΔY = 1 covers the 255 codes: the cut score follows the range, like the worst
  // block, instead of staying at the 219/255 step.
  kernels::YuvImage image(kernels::Format::Nv12, w, h, 128, 128, 128);
  auto ingested = loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, 3, h, w}});
  REQUIRE(ingested);
  DecodedFrame frame = frame_of(std::make_shared<CudaNv12>(image), w, h);
  frame.color =
      ColorInfo{.matrix = ColorMatrix::Bt709, .range = ColorRange::Full, .siting = ChromaSiting::Left};
  REQUIRE(loaded.backend->kernels()->ingest(frame, {}, (*ingested)->tensor()));
  auto full = loaded.backend->kernels()->scores_now((*a)->tensor(), (*b)->tensor());
  REQUIRE(full);
  CHECK(full->worst_block == static_cast<std::uint32_t>(0.25F * 255.0F * 256.0F));
  const double expected_full = 32.0 * 32.0 * 0.25 / area;
  CHECK(std::fabs(full->scene_score - expected_full) < 1e-4);
}

// An anime drawing: slow gradients, bright flat areas close to white, one-point black lines and a different
// pattern per channel. A permutation of the channels, a ×2 unshuffle shifted by one point or an FP16 overflow
// on the bright flat areas no longer pass.
float drawn(int c, int x, int y, int w, int h) {
  const bool line = x % 23 == 7 || y % 19 == 5 || (x + 2 * y) % 41 == 0;
  if (line) return 0.04F;
  if (x > w / 2 && y < h / 3) return c == 1 ? 0.97F : 0.99F;  // aplat clair
  const float fx = static_cast<float>(x) / static_cast<float>(w - 1);
  const float fy = static_cast<float>(y) / static_cast<float>(h - 1);
  return c == 0 ? 0.15F + 0.7F * fx : c == 1 ? 0.2F + 0.6F * fy : 0.3F + 0.5F * fx * fy;
}

TEST_CASE("Backend CUDA : le vrai SPAN d'AnimeJaNai en FP16 natif face à l'interpréteur FP32 (B40-03)",
          "[backend_cuda][cuda][span]") {
  if (!has_cuda()) SKIP("pas de GPU NVIDIA");
  const std::filesystem::path model(KIRARI_SPAN_MODEL);
  if (!std::filesystem::is_regular_file(model)) SKIP("modèle AnimeJaNai absent : " + core::to_utf8(model));
  Loaded loaded;
  REQUIRE(loaded.backend != nullptr);
  constexpr int w = 96;
  constexpr int h = 64;
  gpu::Progress progress;
  const auto sha256 = onnx::sha256_file(model);
  REQUIRE(sha256);
  // The package the player draws from the model (span_variants.cpp): the weights as they are, in FP16.
  auto package = gpu::span_fp8::package_from_onnx_file(model);
  REQUIRE(package);
  package->fp16 = true;
  const std::vector<std::byte> bytes = gpu::span_fp8::serialize(*package);
  const auto packed = loaded.cache / (core::to_utf8(model.stem()) + "-fp16.span8");
  {
    std::ofstream out(packed, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    REQUIRE(out.good());
  }
  const gpu::ModelSpec spec{.id = core::to_utf8(model.stem()), .onnx_path = packed, .sha256 = *sha256};
  const gpu::Shape in_shape{.dims = {1, 3, h, w}};
  auto artifact = loaded.backend->build(spec, {.min = in_shape, .opt = in_shape, .max = in_shape}, progress);
  REQUIRE(artifact);
  auto engine = loaded.backend->load(*artifact);
  REQUIRE(engine);
  auto input = loaded.backend->alloc_tensor(gpu::TensorType::F16, in_shape);
  auto output = loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, 3, 2 * h, 2 * w}});
  REQUIRE(input);
  REQUIRE(output);

  // The input rounded to FP16 once: the kernels and the interpreter read the same values.
  std::vector<std::uint16_t> halves(static_cast<std::size_t>(3 * w * h));
  kirari::lower::Value value{.type = kirari::lower::DataType::F16, .dims = {1, 3, h, w}};
  value.f.resize(halves.size());
  for (int c = 0; c < 3; ++c) {
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        const auto i = static_cast<std::size_t>((c * h + y) * w + x);
        halves[i] = kernels::ref::float_to_half(drawn(c, x, y, w, h));
        value.f[i] = kernels::ref::half_to_float(halves[i]);
      }
    }
  }
  REQUIRE(cudaMemcpy(reinterpret_cast<void*>((*input)->tensor().handle), halves.data(), halves.size() * 2,
                     cudaMemcpyHostToDevice) == cudaSuccess);
  const std::array inputs{(*input)->tensor()};
  std::array outputs{(*output)->tensor()};
  REQUIRE(loaded.backend->enqueue(**engine, inputs, outputs));
  const auto got = download((*output)->tensor());

  // Reference: the same ONNX in the IR's CPU interpreter, in FP32.
  auto graph = kirari::lower::load_onnx_file(model);
  REQUIRE(graph);
  REQUIRE(graph->inputs.size() == 1);
  const std::array named{
      kirari::lower::NamedValue{.name = graph->tensors[graph->inputs[0]].name, .value = value}};
  auto reference = kirari::lower::run(*graph, named);
  REQUIRE(reference);
  REQUIRE(reference->size() == 1);
  const kirari::lower::Value& want = reference->front().value;
  REQUIRE(want.dims == kirari::lower::Dims{1, 3, 2 * h, 2 * w});
  REQUIRE(got.size() == want.f.size());

  // Per channel: PSNR over [0, 1] and largest difference.
  const std::size_t plane = static_cast<std::size_t>(4 * w * h);
  for (std::size_t c = 0; c < 3; ++c) {
    double squares = 0.0;
    double worst = 0.0;
    for (std::size_t i = c * plane; i < (c + 1) * plane; ++i) {
      const double gap = static_cast<double>(got[i]) - static_cast<double>(want.f[i]);
      squares += gap * gap;
      worst = std::max(worst, std::fabs(gap));
    }
    const double mse = std::max(squares / static_cast<double>(plane), 1e-12);
    const double psnr = 10.0 * std::log10(1.0 / mse);
    CAPTURE(c, psnr, worst);
    CHECK(psnr > 45.0);
    CHECK(worst < 0.05);
  }
}

}  // namespace
