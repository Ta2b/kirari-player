// The native CUDA kernels' verdict, its part without a GPU: the image, the measurement, the tensor bytes and
// the cache (app/play/engines/kernel_verdict.h).
#include "app/play/engines/kernel_verdict.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "core/utf8_path.h"
#include "gpu/backend.h"
#include "kernels/ref/warp.h"

namespace kirari::app::play {
namespace {

std::filesystem::path fresh_dir(const std::string& name) {
  const std::filesystem::path dir = kirari::test::scratch_root() / ("kirari-verdict-" + name);
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  return dir;
}

TEST_CASE("Verdict: the frame is the same on every call and stays within [0, 1]", "[app][kernel_verdict]") {
  const kernels::RgbImage a = verdict_image(96, 64);
  CHECK(a == verdict_image(96, 64));
  for (const kernels::PlaneF& plane : a.planes)
    for (const float v : plane.data) REQUIRE((v >= 0.0F && v <= 1.0F));
  CHECK(std::isinf(verdict_psnr(a, a)));
}

TEST_CASE("Verdict: a slight deviation passes the threshold, a wrong frame does not",
          "[app][kernel_verdict]") {
  const kernels::RgbImage a = verdict_image(64, 48);
  kernels::RgbImage near = a;
  for (kernels::PlaneF& plane : near.planes)
    for (float& v : plane.data) v += 1.0F / 1024.0F;  // FP16 rounding
  CHECK(verdict_psnr(a, near) > kKernelVerdictMinDb);
  kernels::RgbImage swapped = a;  // two planes swapped: a wrong layout
  std::swap(swapped.planes[0], swapped.planes[2]);
  CHECK(verdict_psnr(a, swapped) < kKernelVerdictMinDb);
  kernels::RgbImage broken = a;  // a NaN counts as a whole error
  broken.planes[1].data[5] = std::nanf("");
  CHECK(verdict_psnr(a, broken) < verdict_psnr(a, near));
  CHECK(verdict_psnr(a, verdict_image(32, 48)) == 0.0);
}

TEST_CASE("Verdict: a wrong tile passes the global PSNR, not the per-tile judgment",
          "[app][kernel_verdict]") {
  // 1024 × 576: a black 32 × 32 tile dilutes its error in the global one, like a 128 × 128 tile in 4K.
  const kernels::RgbImage a = verdict_image(1024, 576);
  kernels::RgbImage hole = a;
  for (kernels::PlaneF& plane : hole.planes)
    for (int y = 200; y < 232; ++y)
      for (int x = 300; x < 332; ++x) plane.data[plane.index(x, y)] = 0.0F;
  CHECK(verdict_psnr(a, hole) > 30.0);  // the former floor
  CHECK(verdict_worst_tile_psnr(a, hole) < kKernelVerdictTileMinDb);
  // FP16 alone stays far above both thresholds.
  const auto f16 = tensor_bytes(a, gpu::TensorType::F16);
  const kernels::RgbImage near = image_from_bytes(f16, 1024, 576, gpu::TensorType::F16);
  CHECK(verdict_worst_tile_psnr(a, near) > 60.0);
  CHECK(std::isinf(verdict_worst_tile_psnr(a, a)));
}

// 800 × 450 leaves two rows under its seven tiles: right kernels of GMFSS kept 32.05 dB on them, for a floor
// of 32.
TEST_CASE("Verdict: a strip narrower than half a tile is judged with its neighbour",
          "[app][kernel_verdict]") {
  const auto shifted_under = [](int from, int height) {
    const kernels::RgbImage a = verdict_image(256, height);
    kernels::RgbImage b = a;
    for (kernels::PlaneF& plane : b.planes)
      for (int y = from; y < height; ++y)
        for (int x = 0; x < plane.width; ++x) plane.at(x, y) += 0.05F;
    return measure_verdict(a, b);
  };
  // 26 dB on the rows that deviate: two of the 66 of their tiles, then all of them.
  const VerdictMeasure strip = shifted_under(128, 130);
  CHECK(strip.tile_db > 40.0);
  CHECK(strip.tile_bias < kKernelVerdictTileBias);
  const VerdictMeasure half = shifted_under(128, 160);
  CHECK(half.tile_db < 27.0);
  CHECK(half.tile_bias > kKernelVerdictTileBias);
}

// The defects the audits proved visible and above 30 dB, the former floor (rapports 08 and 63): each one has
// its criterion.
TEST_CASE("Verdict: the defects a PSNR lets through are refused, FP16 rounding is not",
          "[app][kernel_verdict]") {
  constexpr int kW = 960;
  constexpr int kH = 540;
  const kernels::RgbImage a = verdict_image(kW, kH);
  const auto refused = [&](const kernels::RgbImage& b) {
    return !verdict_failure(measure_verdict(a, b)).empty();
  };
  const auto changed = [&](auto&& change) {
    kernels::RgbImage b = a;
    change(b);
    return b;
  };
  // FP16 rounding, and a noise of RMS 0.005 (46 dB) without a sign: they pass every criterion.
  const kernels::RgbImage f16 =
      image_from_bytes(tensor_bytes(a, gpu::TensorType::F16), kW, kH, gpu::TensorType::F16);
  CHECK(verdict_failure(measure_verdict(a, f16)).empty());
  std::uint32_t seed = 12345U;
  const kernels::RgbImage noisy = changed([&](kernels::RgbImage& b) {
    for (kernels::PlaneF& plane : b.planes)
      for (float& v : plane.data) {
        seed = seed * 1664525U + 1013904223U;
        v += (static_cast<float>(seed >> 8U) / 16777216.0F - 0.5F) * 0.0173F;
      }
  });
  INFO(verdict_measure_text(measure_verdict(a, noisy)));
  CHECK(verdict_failure(measure_verdict(a, noisy)).empty());
  // A uniform shift of 8 levels: 30.5 dB, refused by the plane bias.
  const kernels::RgbImage offset = changed([](kernels::RgbImage& b) {
    for (kernels::PlaneF& plane : b.planes)
      for (float& v : plane.data) v += 8.0F / 255.0F;
  });
  CHECK(verdict_psnr(a, offset) > 30.0);
  CHECK(refused(offset));
  // A blue cast of 13 levels.
  const kernels::RgbImage cast = changed([](kernels::RgbImage& b) {
    for (float& v : b.planes[2].data) v += 13.0F / 255.0F;
  });
  CHECK(verdict_psnr(a, cast) > 30.0);
  CHECK(refused(cast));
  // A 3 × 3 blur of the whole image.
  const kernels::RgbImage blur = changed([&](kernels::RgbImage& b) {
    for (std::size_t c = 0; c < 3; ++c)
      for (int y = 1; y + 1 < kH; ++y)
        for (int x = 1; x + 1 < kW; ++x) {
          float sum = 0.0F;
          for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) sum += a.planes[c].at(x + dx, y + dy);
          b.planes[c].at(x, y) = sum / 9.0F;
        }
  });
  CHECK(refused(blur));
  // A wrong full-width row of 0.4, and a wrong column every 128 pixels of 0.3.
  const kernels::RgbImage row = changed([](kernels::RgbImage& b) {
    for (kernels::PlaneF& plane : b.planes)
      for (int x = 0; x < kW; ++x) plane.at(x, 300) += 0.4F;
  });
  CHECK(verdict_worst_tile_psnr(a, row) > kKernelVerdictTileMinDb);
  CHECK(refused(row));
  const kernels::RgbImage seams = changed([](kernels::RgbImage& b) {
    for (kernels::PlaneF& plane : b.planes)
      for (int y = 0; y < kH; ++y)
        for (int x = 127; x < kW; x += 128) plane.at(x, y) += 0.3F;
  });
  CHECK(refused(seams));
  // One 64 × 64 tile shifted by 0.05: 26 dB on its tile, above the tile threshold.
  const kernels::RgbImage tile = changed([](kernels::RgbImage& b) {
    for (kernels::PlaneF& plane : b.planes)
      for (int y = 128; y < 192; ++y)
        for (int x = 256; x < 320; ++x) plane.at(x, y) += 0.05F;
  });
  CHECK(verdict_worst_tile_psnr(a, tile) > kKernelVerdictTileMinDb);
  CHECK(refused(tile));
  // A NaN is a whole error; another size is refused.
  const kernels::RgbImage nan = changed([](kernels::RgbImage& b) { b.planes[1].data[5] = std::nanf(""); });
  CHECK(measure_verdict(a, nan).psnr_db < measure_verdict(a, f16).psnr_db);
  CHECK(refused(verdict_image(32, 48)));
}

// A motion wrong by an eighth of a pixel in one place, where there are thin lines, like hair. The usual
// floors let it through.
TEST_CASE("Verdict: a network that estimates its motion has higher floors", "[app][kernel_verdict]") {
  const kernels::RgbImage behind = verdict_image(960, 540, VerdictCells::kApart);
  // Eight dark lines one pixel wide on one tile, `moved` pixels to the right.
  const auto drawn = [&](float moved) {
    kernels::RgbImage image = behind;
    for (kernels::PlaneF& plane : image.planes)
      for (int y = 384; y < 448; ++y)
        for (int x = 324; x < 384; x += 8) {
          plane.at(x, y) = std::lerp(0.0F, plane.at(x, y), moved);
          plane.at(x + 1, y) = std::lerp(plane.at(x + 1, y), 0.0F, moved);
        }
    return image;
  };
  const kernels::RgbImage still = drawn(0.0F);
  const auto failure = [&](const kernels::RgbImage& b, const VerdictFloors& floors) {
    INFO(verdict_measure_text(measure_verdict(still, b)));
    return verdict_failure(measure_verdict(still, b), floors);
  };
  CHECK(failure(drawn(0.04F), kGmfssVerdictFloors).empty());
  const kernels::RgbImage beside = drawn(0.125F);
  CHECK(failure(beside, {}).empty());
  CHECK(failure(beside, kGmfssVerdictFloors).contains("worst tile"));
  // Rounding alone moves lines as much in a small image.
  CHECK(gmfss_verdict_floors(640, 360).tile_db == kGmfssVerdictFloors.tile_db);
  CHECK(failure(beside, gmfss_verdict_floors(640, 272)).empty());
}

// F63-01: a noise of 5 levels RMS (34 dB) and a 6-bit or 8-bit banding (47 dB) passed the 30 dB floor; FP16
// rounding and a noise of 1.3 levels still pass.
TEST_CASE("Verdict: a 5-level noise and a banded gradient are refused, FP16 is not",
          "[app][kernel_verdict]") {
  constexpr int kW = 960;
  constexpr int kH = 540;
  const kernels::RgbImage a = verdict_image(kW, kH);
  const auto failure = [&](const kernels::RgbImage& b) { return verdict_failure(measure_verdict(a, b)); };
  std::uint32_t seed = 777U;
  const auto noise = [&](float rms) {
    kernels::RgbImage b = a;
    // Uniform in [-h, h]: RMS h / sqrt(3).
    const float half = rms * std::sqrt(3.0F);
    for (kernels::PlaneF& plane : b.planes)
      for (float& v : plane.data) {
        seed = seed * 1664525U + 1013904223U;
        v += (static_cast<float>(seed >> 8U) / 16777216.0F * 2.0F - 1.0F) * half;
      }
    return b;
  };
  const kernels::RgbImage five = noise(0.02F);
  INFO(verdict_measure_text(measure_verdict(a, five)));
  CHECK(measure_verdict(a, five).psnr_db > 30.0);
  CHECK_FALSE(failure(five).empty());
  CHECK(failure(noise(0.005F)).empty());
  const auto quantized = [&](int bits) {
    kernels::RgbImage b = a;
    const auto top = static_cast<float>((1 << bits) - 1);
    for (kernels::PlaneF& plane : b.planes)
      for (float& v : plane.data) v = std::round(v * top) / top;
    return b;
  };
  for (const int bits : {6, 8}) {
    const kernels::RgbImage banded = quantized(bits);
    CAPTURE(bits);
    INFO(verdict_measure_text(measure_verdict(a, banded)));
    CHECK(measure_verdict(a, banded).psnr_db > kKernelVerdictMinDb);
    CHECK(failure(banded).contains("banding"));
  }
  const kernels::RgbImage f16 =
      image_from_bytes(tensor_bytes(a, gpu::TensorType::F16), kW, kH, gpu::TensorType::F16);
  CHECK(measure_verdict(a, f16).levels > 0.95);
  CHECK(failure(f16).empty());
  CHECK(failure(quantized(12)).empty());
  // A frame without a gradient to count is not judged on its levels.
  const kernels::RgbImage flat(64, 48);
  CHECK(measure_verdict(flat, flat).levels == 1.0);
}

// F08-02: the scene's frames drawn together are the frames drawn one by one.
TEST_CASE("Verdict: the scene's frames share one background, the same images", "[app][kernel_verdict]") {
  const std::vector<kernels::RgbImage> frames = verdict_scene_frames(1, 2, 96, 64);
  REQUIRE(frames.size() == 2);
  CHECK(frames[0] == verdict_scene_frame(1, 96, 64));
  CHECK(frames[1] == verdict_scene_frame(2, 96, 64));
  CHECK(verdict_scene_frames(0, 0, 96, 64).empty());
}

// The global motion's shots give a still flow: its estimate has to take over there, and a warp that leaves it
// out has to show.
TEST_CASE("Verdict: the global motion follows the slow pan", "[app][kernel_verdict]") {
  const std::array sizes{std::pair{320, 240}, std::pair{512, 384}, std::pair{640, 360}, std::pair{800, 450}};
  for (const auto& [width, height] : sizes) {
    CAPTURE(width, height);
    const std::vector<kernels::RgbImage> frames = verdict_scene_frames(1, 2, width, height);
    const kernels::RgbImage slow = verdict_slow_pan(frames[1]);
    const kernels::PanEstimate pan = kernels::ref::pan_estimate(frames[0], slow);
    CHECK(pan.sure);
    CHECK(std::hypot(pan.dx - 1.0F, pan.dy - 1.0F) < 0.7F);
    kernels::ref::Motion motion{.mask = kernels::PlaneF(width, height),
                                .area = {.x = 0, .y = 0, .width = width, .height = height},
                                .pan_lock = true,
                                .at_instant = true};
    for (kernels::PlaneF& plane : motion.flow) plane = kernels::PlaneF(width, height);
    std::ranges::fill(motion.mask.data, 0.0625F);
    const auto followed = kernels::ref::warp_blend_at(frames[0], slow, motion, 0.4F);
    motion.pan_lock = false;
    const auto left_out = kernels::ref::warp_blend_at(frames[0], slow, motion, 0.4F);
    REQUIRE((followed && left_out));
    CHECK(verdict_psnr(*followed, *left_out) < 0.5 * kWarpVerdictFloors.image_db);
  }
}

// Where the cells are alike, a motion and the same one plus a cell look the same.
TEST_CASE("Verdict: cells apart have each a colour of their own", "[app][kernel_verdict]") {
  constexpr int kCell = 48;
  // How many cells above the saturated band have the colour of the one before them, dark lines left out.
  const auto alike = [](const kernels::RgbImage& frame) {
    int count = 0;
    for (int y = 0; y + kCell <= frame.height() * 7 / 8; y += kCell) {
      std::array<float, 3> before{};
      for (int x = 0; x + kCell <= frame.width(); x += kCell) {
        std::array<float, 3> color{};
        for (std::size_t c = 0; c < 3; ++c)
          for (int k = 1; k < kCell; ++k)
            color[c] = std::max(color[c], frame.planes[c].at(x + k, y + kCell / 2));
        float apart = 0.0F;
        for (std::size_t c = 0; c < 3; ++c) apart = std::max(apart, std::abs(color[c] - before[c]));
        count += apart < 0.01F ? 1 : 0;
        before = color;
      }
    }
    return count;
  };
  const int same = alike(verdict_image(1920, 1080));
  const int own = alike(verdict_image(1920, 1080, VerdictCells::kApart));
  INFO(same << " cells of 720 alike, then " << own);
  CHECK(own * 4 < same);
}

TEST_CASE("Verdict: the frame has saturated flats, pure black and white", "[app][kernel_verdict]") {
  const kernels::RgbImage a = verdict_image(480, 270);
  bool red = false;
  bool white = false;
  bool black = false;
  for (int y = 0; y < a.height(); ++y)
    for (int x = 0; x < a.width(); ++x) {
      const float r = a.planes[0].at(x, y);
      const float g = a.planes[1].at(x, y);
      const float b = a.planes[2].at(x, y);
      red = red || (r == 1.0F && g == 0.0F && b == 0.0F);
      white = white || (r == 1.0F && g == 1.0F && b == 1.0F);
      black = black || (r == 0.0F && g == 0.0F && b == 0.0F);
    }
  CHECK(red);
  CHECK(white);
  CHECK(black);
  CHECK(verdict_scene_frame(2, 96, 64) == verdict_scene_frame(2, 96, 64));
  CHECK(verdict_scene_frame(2, 96, 64) != verdict_scene_frame(3, 96, 64));
}

TEST_CASE("Verdict: the bytes of an F16 and F32 tensor make the round trip", "[app][kernel_verdict]") {
  const kernels::RgbImage a = verdict_image(20, 12);
  const auto f32 = tensor_bytes(a, gpu::TensorType::F32);
  CHECK(f32.size() == 3U * 20U * 12U * 4U);
  CHECK(image_from_bytes(f32, 20, 12, gpu::TensorType::F32) == a);
  const auto f16 = tensor_bytes(a, gpu::TensorType::F16);
  CHECK(f16.size() == 3U * 20U * 12U * 2U);
  CHECK(verdict_psnr(a, image_from_bytes(f16, 20, 12, gpu::TensorType::F16)) > 60.0);
  CHECK(image_from_bytes(f16, 20, 11, gpu::TensorType::F16).width() == 0);  // wrong size
}

TEST_CASE("Verdict: a damaged line is no verdict, and the file keeps the latest keys",
          "[app][kernel_verdict]") {
  const std::filesystem::path dir = fresh_dir("damaged");
  const std::filesystem::path model = dir / "span.onnx";
  const std::filesystem::path module = dir / "module.so";
  std::ofstream(model) << "model";
  std::ofstream(module) << "module";
  KernelVerdictKey key{.card = "RTX",
                       .driver = "1",
                       .module = core::to_utf8(module),
                       .model = model,
                       .width = 64,
                       .height = 64};
  const std::filesystem::path file = dir / "kernel-verdicts.tsv";
  std::ofstream(file) << verdict_key_text(key) << "\tok\tabc\n";
  CHECK_FALSE(cached_verdict(file, key));
  std::ofstream(file) << verdict_key_text(key) << "\tok\tnan\n";
  CHECK_FALSE(cached_verdict(file, key));
  // One card after another (a new driver on the same card replaces its line): the oldest keys go, the latest
  // stays.
  for (int card = 0; card < 100; ++card) {
    key.card = "RTX " + std::to_string(card);
    REQUIRE(keep_verdict(file, key, {.state = VerdictState::Passed, .psnr_db = 40.0}));
  }
  CHECK(cached_verdict(file, key));
  key.card = "RTX 0";
  CHECK_FALSE(cached_verdict(file, key));
  int lines = 0;
  {
    // Closed before the cleanup: Windows does not remove a file another handle holds open.
    std::ifstream in(file);
    for (std::string line; std::getline(in, line);) ++lines;
  }
  CHECK(lines <= 64);
  std::filesystem::remove_all(dir);
}

// F08-07: a full file drops its passed verdicts first, a kept crash stays.
TEST_CASE("Verdict: a full file keeps its crashes and refusals before its passed verdicts",
          "[app][kernel_verdict]") {
  const std::filesystem::path dir = fresh_dir("evict");
  const std::filesystem::path model = dir / "span.onnx";
  std::ofstream(model) << "model";
  const std::filesystem::path file = dir / "kernel-verdicts.tsv";
  KernelVerdictKey crash{
      .network = "crash:span", .card = "RTX", .driver = "1", .module = "m", .model = model};
  crash.width = 64;
  crash.height = 64;
  REQUIRE(keep_verdict(file, crash, {.state = VerdictState::Crashed, .kept = std::time(nullptr)}));
  KernelVerdictKey refused = crash;
  refused.network = "span";
  REQUIRE(keep_verdict(file, refused, {.state = VerdictState::Refused, .psnr_db = 20.0}));
  KernelVerdictKey passed = crash;
  passed.network = "rife-motion";
  for (int size = 0; size < 70; ++size) {
    passed.width = 100 + size;
    REQUIRE(keep_verdict(file, passed, {.state = VerdictState::Passed, .psnr_db = 50.0}));
  }
  REQUIRE(cached_verdict(file, crash));
  CHECK(cached_verdict(file, crash)->state == VerdictState::Crashed);
  REQUIRE(cached_verdict(file, refused));
  CHECK(cached_verdict(file, refused)->state == VerdictState::Refused);
  CHECK(cached_verdict(file, passed));  // the latest
  std::filesystem::remove_all(dir);
}

TEST_CASE("Verdict: a full file drops its expired lines before a passed verdict", "[app][kernel_verdict]") {
  const std::filesystem::path dir = fresh_dir("expired");
  const std::filesystem::path model = dir / "span.onnx";
  std::ofstream(model) << "model";
  const std::filesystem::path file = dir / "kernel-verdicts.tsv";
  const std::time_t now = 1'800'000'000;
  KernelVerdictKey key{.network = "span",
                       .card = "RTX",
                       .driver = "1",
                       .module = "m",
                       .model = model,
                       .width = 1,
                       .height = 64};
  REQUIRE(keep_verdict(file, key, {.state = VerdictState::Passed, .psnr_db = 50.0, .kept = now}));
  // 63 more lines: a crash of another age, then missing references a day old when the file is full.
  key.width = 2;
  REQUIRE(keep_verdict(file, key, {.state = VerdictState::Crashed, .kept = now}));
  for (key.width = 3; key.width <= 64; ++key.width)
    REQUIRE(keep_verdict(file, key, {.state = VerdictState::NoReference, .kept = now}));
  const std::time_t later = now + (std::time_t{kVerdictNoReferenceDays} * 24 * 3600) + 1;
  REQUIRE(keep_verdict(file, key, {.state = VerdictState::Passed, .psnr_db = 50.0, .kept = later}));
  CHECK(cached_verdict(file, key, later));
  key.width = 1;
  CHECK(cached_verdict(file, key, later));
  key.width = 2;
  CHECK(cached_verdict(file, key, later));
  std::filesystem::remove_all(dir);
}

TEST_CASE("Verdict: kept by key, replaced, lost when the model changes", "[app][kernel_verdict]") {
  const std::filesystem::path dir = fresh_dir("cache");
  const std::filesystem::path model = dir / "span.onnx";
  std::ofstream(model) << "modele";
  const KernelVerdictKey key{.network = "span",
                             .card = "RTX\t4070",
                             .driver = "580.1",
                             .module = "libkirari_backend_cuda.so:10:1",
                             .model = model,
                             .width = 1280,
                             .height = 720};
  const std::filesystem::path file = dir / "kernel-verdicts.tsv";
  CHECK_FALSE(cached_verdict(file, key));
  REQUIRE(keep_verdict(file, key, {.state = VerdictState::Refused, .psnr_db = 12.5}));
  KernelVerdictKey variant = key;
  variant.variant = 1;
  KernelVerdictKey trials = key;
  trials.trials = 1U << 30U;
  KernelVerdictKey network = key;
  network.network = "rife-motion";
  CHECK(verdict_key_text(variant) != verdict_key_text(key));
  CHECK(verdict_key_text(trials) != verdict_key_text(key));
  CHECK(verdict_key_text(network) != verdict_key_text(key));
  // A SPAN kernel trial replays SPAN's verdict; the Vulkan-only bits do not.
  KernelVerdictKey winograd = key;
  winograd.trials = gpu::kDisableSharp1Winograd;
  CHECK(verdict_key_text(winograd) != verdict_key_text(key));
  KernelVerdictKey vulkan = key;
  vulkan.trials = gpu::kStrictPrecision | gpu::kTrialVkNoMatrix | gpu::kReferenceKernels;
  CHECK(verdict_key_text(vulkan) == verdict_key_text(key));
  // SPAN's Winograd does not replay RIFE's.
  KernelVerdictKey rife = network;
  rife.trials = gpu::kDisableSharp1Winograd;
  CHECK(verdict_key_text(rife) == verdict_key_text(network));
  // Another card or another module replays the verdict.
  KernelVerdictKey card = key;
  card.card = "RTX 5070";
  KernelVerdictKey library = key;
  library.module = "libkirari_backend_cuda.so:11:2";
  for (const KernelVerdictKey* changed : {&card, &library}) {
    CHECK(verdict_key_text(*changed) != verdict_key_text(key));
    CHECK_FALSE(cached_verdict(file, *changed));
  }
  KernelVerdictKey other = key;
  other.width = 1920;
  REQUIRE(keep_verdict(file, other, {.state = VerdictState::Passed, .psnr_db = INFINITY}));
  auto kept = cached_verdict(file, key);
  REQUIRE(kept);
  CHECK_FALSE(kept->passed());
  CHECK(kept->psnr_db == 12.5);
  CHECK(kept->kept > 0);
  REQUIRE(keep_verdict(file, key, {.state = VerdictState::Passed, .psnr_db = 48.0}));
  kept = cached_verdict(file, key);
  REQUIRE(kept);
  CHECK(kept->passed());
  REQUIRE(cached_verdict(file, other));
  CHECK(cached_verdict(file, other)->psnr_db == 999.0);
  std::ofstream(model, std::ios::app) << " replaced";
  CHECK_FALSE(cached_verdict(file, key));
  std::filesystem::remove_all(dir);
}

TEST_CASE("Verdict: a new driver or module drops the old lines of the card", "[app][kernel_verdict]") {
  const std::filesystem::path dir = fresh_dir("purge");
  const std::filesystem::path model = dir / "span.onnx";
  std::ofstream(model) << "modele";
  const std::filesystem::path file = dir / "kernel-verdicts.tsv";
  const KernelVerdictKey old_driver{.network = "span",
                                    .card = "RTX 4070 Ti",
                                    .driver = "580.1",
                                    .module = "m:1:1",
                                    .model = model,
                                    .width = 64};
  KernelVerdictKey other_card = old_driver;
  other_card.card = "RTX 3060";
  REQUIRE(keep_verdict(file, old_driver, {.state = VerdictState::Passed, .psnr_db = 45.0}));
  REQUIRE(keep_verdict(file, other_card, {.state = VerdictState::Passed, .psnr_db = 45.0}));
  KernelVerdictKey new_driver = old_driver;
  new_driver.driver = "590.2";
  REQUIRE(keep_verdict(file, new_driver, {.state = VerdictState::Passed, .psnr_db = 46.0}));
  CHECK_FALSE(cached_verdict(file, old_driver));
  CHECK(cached_verdict(file, other_card));
  CHECK(cached_verdict(file, new_driver));
  // A line from before the network entered the key matches nothing, and an unknown state is not read.
  std::ofstream(file, std::ios::app) << "RTX 4070 Ti|590.2|m:1:1|x|64x0|v-1|t00000000\tok\t48.00\n"
                                     << verdict_key_text(other_card) << "x\tmaybe\t1.0\n";
  CHECK(cached_verdict(file, new_driver));
  std::filesystem::remove_all(dir);
}

TEST_CASE("Verdict: a missing reference is kept for a day, then tried again", "[app][kernel_verdict]") {
  const std::filesystem::path dir = fresh_dir("noref");
  const std::filesystem::path model = dir / "tfix.onnx";
  std::ofstream(model) << "modele";
  const std::filesystem::path file = dir / "kernel-verdicts.tsv";
  const KernelVerdictKey key{.network = "temporalfix-half", .card = "RTX 4060", .model = model};
  const std::time_t now = 1'800'000'000;
  REQUIRE(keep_verdict(file, key, {.state = VerdictState::NoReference, .kept = now}));
  const auto soon = cached_verdict(file, key, now + 3600);
  REQUIRE(soon);
  CHECK(soon->state == VerdictState::NoReference);
  CHECK_FALSE(cached_verdict(file, key, now + (kVerdictNoReferenceDays + 1) * 24 * 3600));
  // E52-03: a short life, not a week without a verdict.
  CHECK_FALSE(cached_verdict(file, key, now + 2 * 24 * 3600));
  std::filesystem::remove_all(dir);
}

TEST_CASE("Verdict: a kept crash or loss expires (E57-01, E63-07)", "[app][kernel_verdict]") {
  const std::filesystem::path dir = fresh_dir("crash");
  const std::filesystem::path model = dir / "span.onnx";
  std::ofstream(model) << "modele";
  const std::filesystem::path file = dir / "kernel-verdicts.tsv";
  const std::time_t now = 1'800'000'000;
  constexpr std::time_t kDay = 24 * 3600;
  const KernelVerdictKey crash{.network = "crash:gmfss:span", .card = "RTX 4070 Ti", .model = model};
  KernelVerdictKey lost = crash;
  lost.network = "crash:rife-motion:span";
  KernelVerdictKey seen = crash;
  seen.network = "crash:span";
  REQUIRE(keep_verdict(file, crash, {.state = VerdictState::Crashed, .kept = now}));
  REQUIRE(keep_verdict(file, lost, {.state = VerdictState::LostTwice, .kept = now}));
  REQUIRE(keep_verdict(file, seen, {.state = VerdictState::LossSeen, .kept = now}));
  // Read back as kept, each under its own chain: a crash in GMFSS is not RIFE's.
  REQUIRE(cached_verdict(file, crash, now + kDay));
  CHECK(cached_verdict(file, crash, now + kDay)->state == VerdictState::Crashed);
  CHECK(cached_verdict(file, lost, now + kDay)->state == VerdictState::LostTwice);
  CHECK(cached_verdict(file, seen, now + 60)->state == VerdictState::LossSeen);
  // A first loss is only one for kVerdictLossWindowS; a repeated loss for days; a crash for a month.
  CHECK_FALSE(cached_verdict(file, seen, now + kVerdictLossWindowS + 1));
  CHECK_FALSE(cached_verdict(file, lost, now + (kVerdictLostTwiceDays * kDay) + 1));
  CHECK(cached_verdict(file, crash, now + (kVerdictCrashDays * kDay) - 1));
  CHECK_FALSE(cached_verdict(file, crash, now + (kVerdictCrashDays * kDay) + 1));
  // A passed or refused image keeps no date of end.
  CHECK_FALSE(verdict_life_s(VerdictState::Passed));
  CHECK_FALSE(verdict_life_s(VerdictState::Refused));
  std::filesystem::remove_all(dir);
}

TEST_CASE("Verdict: \"Retry\" forgets every kept refusal but the passed verdicts (E52-17)",
          "[app][kernel_verdict]") {
  const std::filesystem::path dir = fresh_dir("forget");
  const std::filesystem::path model = dir / "span.onnx";
  std::ofstream(model) << "modele";
  const std::filesystem::path file = dir / "kernel-verdicts.tsv";
  CHECK(forget_refusals(file));  // no file: nothing to forget
  const KernelVerdictKey passed{.network = "span", .card = "RTX 4070 Ti", .model = model, .width = 1920};
  KernelVerdictKey refused = passed;
  refused.width = 1280;
  KernelVerdictKey noref = passed;
  noref.network = "gmfss";
  KernelVerdictKey crash = passed;
  crash.network = "crash:span";
  REQUIRE(keep_verdict(file, passed, {.state = VerdictState::Passed, .psnr_db = 45.0}));
  REQUIRE(keep_verdict(file, refused, {.state = VerdictState::Refused, .psnr_db = 20.0}));
  REQUIRE(keep_verdict(file, noref, {.state = VerdictState::NoReference}));
  REQUIRE(keep_verdict(file, crash, {.state = VerdictState::Crashed}));
  std::ofstream(file, std::ios::app) << "an old crash line\trefus\t0.00\n";
  REQUIRE(forget_refusals(file));
  CHECK(cached_verdict(file, passed));
  CHECK_FALSE(cached_verdict(file, refused));
  CHECK_FALSE(cached_verdict(file, noref));
  CHECK_FALSE(cached_verdict(file, crash));
  int lines = 0;
  {
    std::ifstream in(file);
    for (std::string line; std::getline(in, line);) ++lines;
  }
  CHECK(lines == 1);
  std::filesystem::remove_all(dir);
}

}  // namespace
}  // namespace kirari::app::play
