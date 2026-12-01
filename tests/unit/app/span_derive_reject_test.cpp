// Rejeu des images sombres de Nia : la dérivation du vrai backend rend les scores ; la porte du lecteur
// refuse la variante et ne laisse aucun paquet à charger. Aucun seuil n'est changé.
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "app/play/engines/span_derive.h"
#include "french_ui.h"
#include "prepare/sha256.h"
#include "span_derive_rig.h"

namespace kirari::app::play {

namespace fs = std::filesystem;

TEST_CASE("la vraie porte FP8 refuse le corpus sombre de Nia et ne laisse aucun paquet utilisable",
          "[.span_prepare_reject][app][span_derive]") {
  FrenchUi french;
  const fs::path backend_path(KIRARI_BACKEND_TENSORRT), model(KIRARI_SPAN_FP8_MODEL),
      image_path(KIRARI_SPAN_DERIVE_REJECT_IMAGE);
  if (!fs::is_regular_file(backend_path) || !fs::is_regular_file(model) || image_path.empty())
    SKIP("KIRARI_SPAN_FP8_MODEL, KIRARI_SPAN_DERIVE_REJECT_IMAGE (CMake) et le backend TensorRT");
  REQUIRE(fs::is_regular_file(image_path));
  const fs::path candidates[] = {backend_path};
  auto library = BackendLibrary::open(candidates);
  INFO((library ? std::string() : library.error().detail));
  REQUIRE(library);
  const span_test::Folder folder;
  const gpu::BackendInit init{.cache_dir = folder.root / "engines"};
  fs::create_directories(init.cache_dir);
  auto backend = BackendLibrary::create(*library, init);
  REQUIRE(backend);
  const gpu::BackendCaps caps = (*backend)->capabilities();
  if (!caps.span_fp8_cutlass) SKIP("appareil sans les noyaux FP8 CUTLASS (sm 8.9)");

  // Exactement les 12 découpes du cas [.span_derive] sur le PPM sombre seul. Le partage 8/4, les cas durs,
  // la porte (dont les maxima d'activation) et l'écriture sont celles du lecteur.
  std::ifstream image(image_path, std::ios::binary);
  std::string magic;
  int width = 0, height = 0, maxval = 0;
  image >> magic >> width >> height >> maxval;
  REQUIRE(image.good());
  REQUIRE(magic == "P6");
  REQUIRE(maxval == 255);
  REQUIRE(width == 2560);
  REQUIRE(height == 1440);
  image.get();
  std::vector<std::uint8_t> pixels(static_cast<std::size_t>(3 * width * height));
  image.read(reinterpret_cast<char*>(pixels.data()), static_cast<std::streamsize>(pixels.size()));
  REQUIRE(image.good());

  constexpr int kWidth = 1920, kHeight = 1088;
  constexpr std::array<std::array<int, 2>, 5> kOffsets{{{320, 176}, {0, 0}, {640, 352}, {320, 0}, {0, 352}}};
  constexpr auto kPlane = static_cast<std::size_t>(kWidth * kHeight);
  std::vector<media::Still> stills;
  for (std::size_t k = 0; k < 12; ++k) {
    const auto& at = kOffsets[(k + k) % kOffsets.size()];
    media::Still still{.width = kWidth, .height = kHeight};
    still.rgb.resize(3 * kPlane);
    for (int y = 0; y < kHeight; ++y)
      for (int x = 0; x < kWidth; ++x)
        for (int c = 0; c < 3; ++c)
          still.rgb[static_cast<std::size_t>(c) * kPlane + static_cast<std::size_t>(y * kWidth + x)] =
              pixels[static_cast<std::size_t>(((at[1] + y) * width + at[0] + x) * 3 + c)];
    stills.push_back(std::move(still));
  }
  // Le seul but ici est le refus de qualité ; le banc positif mesure aussi le gain face à TensorRT.
  const SpanDerivePlan plan{.model = model, .models_dir = folder.models()};
  const SpanDeriver deriver = [&](const gpu::SpanFp8Request& request, gpu::Progress& progress) {
    return (*backend)->derive_span_fp8(request, progress);
  };
  SpanDeriveProgress progress;
  const auto report =
      derive_span_fp8(plan, span_test::source_of(std::move(stills)), deriver, progress, std::stop_token{});
  INFO((report ? report->text : report.error().detail));
  REQUIRE(report);
  WARN(report->text);
  CHECK(report->derivation.reference == "cutlass-fp16");
  CHECK(report->calibration_images == 8);
  CHECK(report->validation_images == 4);
  CHECK(report->verdict.dark_error_p999_worst > gpu::span_fp8::kMaxDarkErrorP999);
  CHECK_FALSE(report->passed);
  CHECK(report->package.empty());
  CHECK(progress.get().first == 1.0F);
  const auto sha = prepare::sha256_file(model);
  REQUIRE(sha);
  const auto package = span_variant_path(SpanVariantKind::Fp8Cutlass, model, folder.models(), *sha);
  CHECK_FALSE(fs::exists(package));
  REQUIRE(fs::is_regular_file(report->receipt));
  const auto sizes = read_receipt_sizes(report->receipt);
  REQUIRE(sizes);
  CHECK(sizes->validated.empty());
  CHECK(sizes->refused == std::vector<std::string>{"1920x1088"});
  const SpanFp8Context here{.gpu_arch = caps.gpu_arch,
                            .kernels_version = caps.span_fp8_kernels,
                            .width = kWidth,
                            .height = kHeight};
  const auto found = find_span_variant(SpanVariantKind::Fp8Cutlass, model, folder.models(), &here);
  INFO(found.note);
  CHECK_FALSE(found.variant);
  CHECK_FALSE(found.stale);
}

}  // namespace kirari::app::play
