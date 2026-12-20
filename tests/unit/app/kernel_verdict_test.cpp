// The native CUDA kernels' verdict, its part without a GPU: the image, the measurement, the tensor bytes and
// the cache (app/play/engines/kernel_verdict.h).
#include "app/play/engines/kernel_verdict.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "gpu/gmfss_trials.h"
#include "gpu/rife_trials.h"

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
  CHECK(verdict_psnr(a, hole) > kKernelVerdictMinDb);
  CHECK(verdict_worst_tile_psnr(a, hole) < kKernelVerdictTileMinDb);
  // FP16 alone stays far above both thresholds.
  const auto f16 = tensor_bytes(a, gpu::TensorType::F16);
  const kernels::RgbImage near = image_from_bytes(f16, 1024, 576, gpu::TensorType::F16);
  CHECK(verdict_worst_tile_psnr(a, near) > 60.0);
  CHECK(std::isinf(verdict_worst_tile_psnr(a, a)));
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
  KernelVerdictKey key{
      .card = "RTX", .driver = "1", .module = module, .model = model, .width = 64, .height = 64};
  const std::filesystem::path file = dir / "kernel-verdicts.tsv";
  std::ofstream(file) << verdict_key_text(key) << "\tok\tabc\n";
  CHECK_FALSE(cached_verdict(file, key));
  std::ofstream(file) << verdict_key_text(key) << "\tok\tnan\n";
  CHECK_FALSE(cached_verdict(file, key));
  // One driver after another: the oldest keys go, the latest stays.
  for (int driver = 0; driver < 100; ++driver) {
    key.driver = std::to_string(driver);
    REQUIRE(keep_verdict(file, key, {.passed = true, .psnr_db = 40.0}));
  }
  CHECK(cached_verdict(file, key));
  key.driver = "0";
  CHECK_FALSE(cached_verdict(file, key));
  std::ifstream in(file);
  int lines = 0;
  for (std::string line; std::getline(in, line);) ++lines;
  CHECK(lines <= 64);
  std::filesystem::remove_all(dir);
}

TEST_CASE("Verdict: kept by key, replaced, lost when the model changes", "[app][kernel_verdict]") {
  const std::filesystem::path dir = fresh_dir("cache");
  const std::filesystem::path model = dir / "span.onnx";
  const std::filesystem::path module = dir / "libkirari_backend_cuda.so";
  std::ofstream(model) << "modele";
  std::ofstream(module) << "module";
  const KernelVerdictKey key{
      .card = "RTX\t4070", .driver = "580.1", .module = module, .model = model, .width = 1280, .height = 720};
  const std::filesystem::path file = dir / "kernel-verdicts.tsv";
  CHECK_FALSE(cached_verdict(file, key));
  REQUIRE(keep_verdict(file, key, {.passed = false, .psnr_db = 12.5}));
  KernelVerdictKey variant = key;
  variant.variant = 1;
  KernelVerdictKey trials = key;
  trials.trials = 1U << 30U;
  CHECK(verdict_key_text(variant) != verdict_key_text(key));
  CHECK(verdict_key_text(trials) != verdict_key_text(key));
  // A SPAN kernel trial replays the verdict; interpolation ones do not.
  KernelVerdictKey winograd = key;
  winograd.trials = gpu::kDisableSharp1Winograd;
  CHECK(verdict_key_text(winograd) != verdict_key_text(key));
  KernelVerdictKey motion = key;
  motion.trials = gpu::kTrialPoseField | gpu::kTrialPackedWarp | gpu::kTrialGmfssFeatureReuse |
                  gpu::kTrialGmfssDirectSplats;
  CHECK(verdict_key_text(motion) == verdict_key_text(key));
  // Another driver, another card or another module replays the verdict.
  KernelVerdictKey driver = key;
  driver.driver = "580.2";
  KernelVerdictKey card = key;
  card.card = "RTX 5070";
  KernelVerdictKey library = key;
  library.module = dir / "other_module.so";
  std::ofstream(library.module) << "module";
  for (const KernelVerdictKey* changed : {&driver, &card, &library}) {
    CHECK(verdict_key_text(*changed) != verdict_key_text(key));
    CHECK_FALSE(cached_verdict(file, *changed));
  }
  KernelVerdictKey other = key;
  other.width = 1920;
  REQUIRE(keep_verdict(file, other, {.passed = true, .psnr_db = INFINITY}));
  auto kept = cached_verdict(file, key);
  REQUIRE(kept);
  CHECK_FALSE(kept->passed);
  CHECK(kept->psnr_db == 12.5);
  REQUIRE(keep_verdict(file, key, {.passed = true, .psnr_db = 48.0}));
  kept = cached_verdict(file, key);
  REQUIRE(kept);
  CHECK(kept->passed);
  REQUIRE(cached_verdict(file, other));
  CHECK(cached_verdict(file, other)->psnr_db == 999.0);
  // The module updated in place (same name, another size) replays the verdict, like the model.
  std::ofstream(module, std::ios::app) << " 1.1";
  CHECK_FALSE(cached_verdict(file, key));
  REQUIRE(keep_verdict(file, key, {.passed = true, .psnr_db = 48.0}));
  REQUIRE(cached_verdict(file, key));
  std::ofstream(model, std::ios::app) << " replaced";
  CHECK_FALSE(cached_verdict(file, key));
  std::filesystem::remove_all(dir);
}

}  // namespace
}  // namespace kirari::app::play
