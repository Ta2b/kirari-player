// Le verdict des noyaux CUDA natifs, sa partie sans GPU : l'image, la mesure, les octets des tenseurs et le
// cache (app/play/engines/kernel_verdict.h).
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

TEST_CASE("Verdict : l'image est la même à chaque appel et reste dans [0, 1]", "[app][kernel_verdict]") {
  const kernels::RgbImage a = verdict_image(96, 64);
  CHECK(a == verdict_image(96, 64));
  for (const kernels::PlaneF& plane : a.planes)
    for (const float v : plane.data) REQUIRE((v >= 0.0F && v <= 1.0F));
  CHECK(std::isinf(verdict_psnr(a, a)));
}

TEST_CASE("Verdict : un léger écart passe le seuil, une image fausse non", "[app][kernel_verdict]") {
  const kernels::RgbImage a = verdict_image(64, 48);
  kernels::RgbImage near = a;
  for (kernels::PlaneF& plane : near.planes)
    for (float& v : plane.data) v += 1.0F / 1024.0F;  // l'arrondi du FP16
  CHECK(verdict_psnr(a, near) > kKernelVerdictMinDb);
  kernels::RgbImage swapped = a;  // deux plans échangés : une disposition fausse
  std::swap(swapped.planes[0], swapped.planes[2]);
  CHECK(verdict_psnr(a, swapped) < kKernelVerdictMinDb);
  kernels::RgbImage broken = a;  // un NaN compte comme une erreur entière
  broken.planes[1].data[5] = std::nanf("");
  CHECK(verdict_psnr(a, broken) < verdict_psnr(a, near));
  CHECK(verdict_psnr(a, verdict_image(32, 48)) == 0.0);
}

TEST_CASE("Verdict : une tuile fausse passe le PSNR global, pas le jugement par tuile",
          "[app][kernel_verdict]") {
  // 1024 × 576 : une tuile de 32 × 32 noire dilue son erreur dans le global, comme une tuile 128 × 128 en 4K.
  const kernels::RgbImage a = verdict_image(1024, 576);
  kernels::RgbImage hole = a;
  for (kernels::PlaneF& plane : hole.planes)
    for (int y = 200; y < 232; ++y)
      for (int x = 300; x < 332; ++x) plane.data[plane.index(x, y)] = 0.0F;
  CHECK(verdict_psnr(a, hole) > kKernelVerdictMinDb);
  CHECK(verdict_worst_tile_psnr(a, hole) < kKernelVerdictTileMinDb);
  // Le FP16 seul reste loin au-dessus des deux seuils.
  const auto f16 = tensor_bytes(a, gpu::TensorType::F16);
  const kernels::RgbImage near = image_from_bytes(f16, 1024, 576, gpu::TensorType::F16);
  CHECK(verdict_worst_tile_psnr(a, near) > 60.0);
  CHECK(std::isinf(verdict_worst_tile_psnr(a, a)));
}

TEST_CASE("Verdict : les octets d'un tenseur F16 et F32 font l'aller-retour", "[app][kernel_verdict]") {
  const kernels::RgbImage a = verdict_image(20, 12);
  const auto f32 = tensor_bytes(a, gpu::TensorType::F32);
  CHECK(f32.size() == 3U * 20U * 12U * 4U);
  CHECK(image_from_bytes(f32, 20, 12, gpu::TensorType::F32) == a);
  const auto f16 = tensor_bytes(a, gpu::TensorType::F16);
  CHECK(f16.size() == 3U * 20U * 12U * 2U);
  CHECK(verdict_psnr(a, image_from_bytes(f16, 20, 12, gpu::TensorType::F16)) > 60.0);
  CHECK(image_from_bytes(f16, 20, 11, gpu::TensorType::F16).width() == 0);  // taille fausse
}

TEST_CASE("Verdict : gardé par clé, remplacé, perdu quand le modèle change", "[app][kernel_verdict]") {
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
  // Un essai des noyaux de SPAN rejoue le verdict ; ceux de l'interpolation non.
  KernelVerdictKey winograd = key;
  winograd.trials = gpu::kDisableSharp1Winograd;
  CHECK(verdict_key_text(winograd) != verdict_key_text(key));
  KernelVerdictKey motion = key;
  motion.trials = gpu::kTrialPoseField | gpu::kTrialPackedWarp | gpu::kTrialGmfssFeatureReuse |
                  gpu::kTrialGmfssDirectSplats;
  CHECK(verdict_key_text(motion) == verdict_key_text(key));
  // Un autre pilote, une autre carte ou un autre module rejouent le verdict.
  KernelVerdictKey driver = key;
  driver.driver = "580.2";
  KernelVerdictKey card = key;
  card.card = "RTX 5070";
  KernelVerdictKey library = key;
  library.module = dir / "autre_module.so";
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
  // Le module mis à jour sur place (même nom, autre taille) rejoue le verdict, comme le modèle (C1-15).
  std::ofstream(module, std::ios::app) << " 1.1";
  CHECK_FALSE(cached_verdict(file, key));
  REQUIRE(keep_verdict(file, key, {.passed = true, .psnr_db = 48.0}));
  REQUIRE(cached_verdict(file, key));
  std::ofstream(model, std::ios::app) << " remplacé";
  CHECK_FALSE(cached_verdict(file, key));
  std::filesystem::remove_all(dir);
}

}  // namespace
}  // namespace kirari::app::play
