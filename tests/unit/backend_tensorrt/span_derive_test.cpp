// La dérivation native du paquet « .span8 » (Backend::derive_span_fp8, docs/span-fp8-cutlass.md) sur de
// vraies images d'anime. Deux corpus, passés à CMake et jamais copiés dans le dépôt : un positif
// préqualifié ([.span_derive], KIRARI_SPAN_DERIVE_IMAGES ou KIRARI_SPAN_DERIVE_VIDEO) et un négatif
// ([.span_derive_reject], KIRARI_SPAN_DERIVE_REJECT_IMAGES) dont les centiles doivent refuser le FP8.
// Tous deux demandent le SPAN d'origine (KIRARI_SPAN_FP8_MODEL) ; sans ces données ils se SKIP.
//
//   cmake -DKIRARI_SPAN_FP8_MODEL=.../2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx
//         -DKIRARI_SPAN_DERIVE_IMAGES=a/s5.ppm,a/s9.ppm,b/s14.ppm ...
//   kirari-gpu kirari_backend_tensorrt_tests "[.span_derive]"
//
// Douze découpes (huit calibrent, quatre sont mises de côté). Le positif passe toute la porte, puis le
// réseau FP8 doit gagner au moins 25 % sur le moteur TensorRT FP16 du même modèle, en trois tours.
// Le négatif passe les seuils globaux mais échoue aux centiles ; il n'entre pas dans le banc comparatif.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <span>
#include <sstream>
#include <stop_token>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "backend_fixture.h"
#include "gpu/span_fp8/derive.h"
#include "gpu/span_fp8/hard_cases.h"
#include "gpu/span_fp8/onnx_weights.h"
#include "gpu/span_fp8/package.h"
#include "media/stills.h"
#include "prepare/sha256.h"

namespace kirari::test {
namespace {

namespace fs = std::filesystem;

struct Ppm {
  int width = 0;
  int height = 0;
  std::vector<std::uint8_t> rgb;  // entrelacé
};

std::optional<Ppm> read_ppm(const fs::path& path) {
  std::ifstream file(path, std::ios::binary);
  std::string magic;
  int maxval = 0;
  Ppm image;
  file >> magic >> image.width >> image.height >> maxval;
  if (!file || magic != "P6" || maxval != 255) return std::nullopt;
  file.get();
  image.rgb.resize(static_cast<std::size_t>(3 * image.width * image.height));
  file.read(reinterpret_cast<char*>(image.rgb.data()), static_cast<std::streamsize>(image.rgb.size()));
  if (!file) return std::nullopt;
  return image;
}

// Une découpe w×h en plans R, G, B.
gpu::SpanStill crop(const Ppm& image, int x0, int y0, int width, int height) {
  gpu::SpanStill still{.width = width, .height = height};
  const auto plane = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
  still.rgb.resize(3 * plane);
  for (int y = 0; y < height; ++y)
    for (int x = 0; x < width; ++x)
      for (int c = 0; c < 3; ++c)
        still.rgb[static_cast<std::size_t>(c) * plane + static_cast<std::size_t>(y * width + x)] =
            image.rgb[static_cast<std::size_t>(((y0 + y) * image.width + (x0 + x)) * 3 + c)];
  return still;
}

std::vector<std::string> split(const std::string& list) {
  std::vector<std::string> out;
  std::istringstream in(list);
  for (std::string item; std::getline(in, item, ',');)
    if (!item.empty()) out.push_back(item);
  return out;
}

gpu::ShapeSet fixed(int h, int w) {
  const gpu::Shape shape{.dims = {1, 3, h, w}};
  return {.min = shape, .opt = shape, .max = shape};
}

double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

// Millisecondes par passage d'un moteur : 20 passages de chauffe, puis 100 chronométrés.
double per_run_ms(gpu::Backend& backend, gpu::Engine& engine, const gpu::Tensor& in, const gpu::Tensor& out) {
  const std::array inputs{in};
  std::array outputs{out};
  for (int i = 0; i < 20; ++i) REQUIRE(backend.enqueue(engine, inputs, outputs));
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  const double begin = now_ms();
  for (int i = 0; i < 100; ++i) REQUIRE(backend.enqueue(engine, inputs, outputs));
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  return (now_ms() - begin) / 100.0;
}

std::vector<gpu::SpanStill> ppm_stills(const std::vector<std::string>& paths) {
  constexpr int kWidth = 1920, kHeight = 1088;
  constexpr std::array<std::array<int, 2>, 5> kOffsets{{{320, 176}, {0, 0}, {640, 352}, {320, 0}, {0, 352}}};
  std::vector<Ppm> images;
  for (const std::string& path : paths) {
    auto image = read_ppm(path);
    REQUIRE(image.has_value());
    REQUIRE(image->width >= kWidth);
    REQUIRE(image->height >= kHeight);
    images.push_back(std::move(*image));
  }
  std::vector<gpu::SpanStill> stills;
  for (std::size_t k = 0; k < 12; ++k) {
    const Ppm& image = images[k % images.size()];
    const auto& at = kOffsets[(k / images.size() + k) % kOffsets.size()];
    const int x0 = std::min(at[0], image.width - kWidth), y0 = std::min(at[1], image.height - kHeight);
    stills.push_back(crop(image, x0, y0, kWidth, kHeight));
  }
  return stills;
}

std::vector<gpu::SpanStill> video_stills(const fs::path& video) {
  // Même sélection, réduction sans effet et découpe centrale que le positif [.span_prepare].
  const media::StillsSpec spec{
      .max_width = gpu::span_fp8::kCropMaxWidth, .max_height = gpu::span_fp8::kCropMaxHeight, .reduce = {}};
  auto taken = media::extract_stills(video, spec, std::stop_token{});
  INFO((taken ? std::string() : taken.error().detail));
  REQUIRE(taken);
  std::vector<gpu::SpanStill> stills;
  for (media::Still& still : *taken)
    stills.push_back({.width = still.width, .height = still.height, .rgb = std::move(still.rgb)});
  return stills;
}

enum class Corpus { Positive, DarkRejected };

void check_derive(const fs::path& model, std::vector<gpu::SpanStill> stills, Corpus corpus) {
  Loaded loaded;
  REQUIRE(loaded.backend != nullptr);
  if (!loaded.backend->capabilities().span_fp8_cutlass) SKIP("appareil sans les noyaux FP8 CUTLASS (sm 8.9)");
  REQUIRE(stills.size() == 12);
  const int width = stills.front().width, height = stills.front().height;
  gpu::SpanFp8Request request;
  auto weights = gpu::span_fp8::package_from_onnx_file(model);
  REQUIRE(weights);
  request.package = gpu::span_fp8::serialize(*weights);
  prepare::Sha256 calibration_sha;
  for (std::size_t k = 0; k < stills.size(); ++k) {
    if (k % 3 != 2) calibration_sha.update(std::as_bytes(std::span(stills[k].rgb)));
    (k % 3 == 2 ? request.validation : request.calibration).push_back(std::move(stills[k]));
  }
  WARN("calibration " << width << 'x' << height << ", SHA-256 " << calibration_sha.hex());
  REQUIRE(request.calibration.size() == 8);
  REQUIRE(request.validation.size() == 4);
  for (gpu::span_fp8::HardCase& hard : gpu::span_fp8::hard_cases(width, height))  // porte durcie (3.7a)
    request.hard.push_back(
        gpu::SpanStill{.width = hard.width, .height = hard.height, .rgb = std::move(hard.rgb)});

  gpu::Progress progress;
  const double begin = now_ms();
  auto derived = loaded.backend->derive_span_fp8(request, progress);
  const double derive_ms = now_ms() - begin;
  INFO((derived ? std::string() : derived.error().detail));
  REQUIRE(derived);
  REQUIRE(derived->scores.size() == request.validation.size());
  REQUIRE(derived->hard_scores.size() == request.hard.size());
  const auto scores_of = [](const std::vector<gpu::SpanFp8ImageScore>& from, const char* group) {
    std::vector<gpu::span_fp8::ImageScore> out;
    for (const gpu::SpanFp8ImageScore& score : from) {
      out.push_back({.psnr_db = score.psnr_db,
                     .ssim = score.ssim,
                     .error_p999 = score.error_p999,
                     .dark_error_p999 = score.dark_error_p999});
      WARN(group << ' ' << out.size() << " : PSNR " << score.psnr_db << " dB, SSIM " << score.ssim
                 << ", p99,9 " << 255.0 * score.error_p999 << "/255, sombres "
                 << 255.0 * score.dark_error_p999 << "/255");
    }
    return out;
  };
  const auto validation = scores_of(derived->scores, "validation");
  const auto hard = scores_of(derived->hard_scores, "cas durs");
  const gpu::span_fp8::Verdict quality = gpu::span_fp8::judge_hardened(validation, hard);
  gpu::span_fp8::Verdict verdict = quality;
  gpu::span_fp8::judge_peaks(verdict, derived->validation_peaks, derived->scales, weights->blocks.size());
  WARN("dérivation en " << derive_ms << " ms ; PSNR moyen " << verdict.psnr_mean_db << " dB, pire "
                        << verdict.psnr_worst_db << " dB, pire SSIM " << verdict.ssim_worst << " ; p99,9 "
                        << 255.0 * verdict.error_p999_worst << "/255, sombres "
                        << 255.0 * verdict.dark_error_p999_worst << "/255 ; tenseurs écrêtés "
                        << verdict.clipped_tensors << " ; référence " << derived->reference);
  CHECK(derived->reference == "cutlass-fp16");
  CHECK(verdict.psnr_mean_db >= 42.0);
  if (corpus == Corpus::DarkRejected) {
    // Ce corpus n'est pas un échec technique quelconque : les deux centiles réels suffisent à le refuser.
    CHECK(gpu::span_fp8::judge(validation).passed);
    CHECK(verdict.error_p999_worst > gpu::span_fp8::kMaxErrorP999);
    CHECK(verdict.dark_error_p999_worst > gpu::span_fp8::kMaxDarkErrorP999);
    CHECK_FALSE(quality.passed);  // même sans l'écrêtage, les centiles décident
    CHECK_FALSE(verdict.passed);
  } else {
    CHECK(verdict.passed);
  }
  WARN("cas durs : pire PSNR " << verdict.hard_psnr_worst_db << " dB");

  // Critère de l'étape 3.7a : le même paquet aux échelles divisées par 4 (saturation en FP8) échoue à la
  // porte.
  {
    gpu::span_fp8::Package quartered = *weights;
    quartered.scales = derived->scales;
    for (float& scale : quartered.scales) scale /= 4.0F;
    gpu::SpanFp8Request check = request;
    check.package = gpu::span_fp8::serialize(quartered);
    check.validate_only = true;
    gpu::Progress check_progress;
    auto judged = loaded.backend->derive_span_fp8(check, check_progress);
    INFO((judged ? std::string() : judged.error().detail));
    REQUIRE(judged);
    REQUIRE(judged->scores.size() == request.validation.size());
    REQUIRE(judged->hard_scores.size() == request.hard.size());
    const auto validation4 = scores_of(judged->scores, "validation / 4");
    const auto hard4 = scores_of(judged->hard_scores, "cas durs / 4");
    gpu::span_fp8::Verdict bad = gpu::span_fp8::judge_hardened(validation4, hard4);
    CHECK_FALSE(bad.passed);  // l'ancienne porte qualité seule doit toujours refuser
    gpu::span_fp8::judge_peaks(bad, judged->validation_peaks, judged->scales, weights->blocks.size());
    WARN("échelles / 4 : PSNR moyen " << bad.psnr_mean_db << " dB, cas durs " << bad.hard_psnr_worst_db
                                      << " dB ; tenseurs écrêtés " << bad.clipped_tensors);
    CHECK_FALSE(bad.passed);
    CHECK(bad.clipped_tensors > 0);
    CHECK(bad.psnr_mean_db < verdict.psnr_mean_db);
  }

  // Un refus de la porte ne qualifie ni paquet ni gain. Le chemin de recherche sait charger un paquet
  // brut sans reçu ; son chargement ne prouverait pas que ce corpus est admissible à la lecture stable.
  if (corpus == Corpus::DarkRejected || !verdict.passed) return;

  // Le temps : le paquet dérivé, chargé comme le banc de recherche, contre le moteur TensorRT FP16.
  const fs::path dir = fs::temp_directory_path() / "kirari-span-derive-backend-test";
  fs::remove_all(dir);
  fs::create_directories(dir);
  gpu::span_fp8::Package package = *weights;
  package.scales = derived->scales;
  const fs::path file = dir / "derive.span8";
  {
    const std::vector<std::byte> bytes = gpu::span_fp8::serialize(package);
    std::ofstream out(file, std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  }
  gpu::Progress build_progress;
  auto artifact = loaded.backend->build(gpu::ModelSpec{.id = "derive", .onnx_path = file, .sha256 = "0"},
                                        fixed(height, width), build_progress);
  REQUIRE(artifact);
  auto fp8 = loaded.backend->load(*artifact);
  REQUIRE(fp8);
  const auto sha = prepare::sha256_file(model);
  REQUIRE(sha);
  auto reference =
      loaded.backend->build(gpu::ModelSpec{.id = model.stem().string(), .onnx_path = model, .sha256 = *sha},
                            fixed(height, width), build_progress);
  REQUIRE(reference);
  auto fp16 = loaded.backend->load(*reference);
  REQUIRE(fp16);
  const gpu::Shape in_shape{.dims = {1, 3, height, width}}, out_shape{.dims = {1, 3, 2 * height, 2 * width}};
  auto input = loaded.backend->alloc_tensor(gpu::TensorType::F16, in_shape);
  auto out16 = loaded.backend->alloc_tensor(gpu::TensorType::F16, out_shape);
  auto out8 = loaded.backend->alloc_tensor(gpu::TensorType::F16, out_shape);
  REQUIRE(input);
  REQUIRE(out16);
  REQUIRE(out8);
  REQUIRE(cudaMemset(reinterpret_cast<void*>((*input)->tensor().handle), 0x2C,
                     static_cast<std::size_t>(3 * height * width) * 2) == cudaSuccess);
  std::vector<double> ms16, ms8;
  for (int round = 0; round < 3; ++round) {  // ABAB : un PC qui chauffe ne favorise personne
    ms16.push_back(per_run_ms(*loaded.backend, **fp16, (*input)->tensor(), (*out16)->tensor()));
    ms8.push_back(per_run_ms(*loaded.backend, **fp8, (*input)->tensor(), (*out8)->tensor()));
  }
  std::ranges::sort(ms16);
  std::ranges::sort(ms8);
  const double m16 = ms16[1], m8 = ms8[1];
  WARN("TensorRT FP16 " << m16 << " ms, noyaux FP8 " << m8 << " ms (" << 100.0 * (m8 / m16 - 1.0) << " %)");
  CHECK(m8 <= 0.75 * m16);
  fs::remove_all(dir);
}

}  // namespace

TEST_CASE("Backend TensorRT : la dérivation native du SPAN FP8 sur un corpus positif, contre TensorRT FP16",
          "[.span_derive][backend_tensorrt][cuda][span]") {
  if (!has_cuda()) SKIP("pas de GPU NVIDIA");
  const fs::path model(KIRARI_SPAN_FP8_MODEL), video(KIRARI_SPAN_DERIVE_VIDEO);
  const auto paths = split(KIRARI_SPAN_DERIVE_IMAGES);
  if (!fs::is_regular_file(model) || (paths.empty() && !fs::is_regular_file(video)))
    SKIP("KIRARI_SPAN_FP8_MODEL et KIRARI_SPAN_DERIVE_IMAGES ou KIRARI_SPAN_DERIVE_VIDEO (CMake)");
  check_derive(model, paths.empty() ? video_stills(video) : ppm_stills(paths), Corpus::Positive);
}

TEST_CASE("Backend TensorRT : les centiles du corpus sombre refusent la dérivation native du SPAN FP8",
          "[.span_derive_reject][backend_tensorrt][cuda][span]") {
  if (!has_cuda()) SKIP("pas de GPU NVIDIA");
  const fs::path model(KIRARI_SPAN_FP8_MODEL);
  const auto paths = split(KIRARI_SPAN_DERIVE_REJECT_IMAGES);
  if (!fs::is_regular_file(model) || paths.empty())
    SKIP("KIRARI_SPAN_FP8_MODEL, KIRARI_SPAN_DERIVE_REJECT_IMAGES (CMake)");
  check_derive(model, ppm_stills(paths), Corpus::DarkRejected);
}

}  // namespace kirari::test
