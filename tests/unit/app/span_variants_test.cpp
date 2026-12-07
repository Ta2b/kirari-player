// Les variantes d'un SPAN : natives (« -fp16c2- », « -fp32n2- ») et INT8 (« -int8- », sous Vulkan) ; leurs
// noms, l'ordre des crans, les crans offerts. Les variantes FP8 (« -fp8c- », « -fp8- ») et le FP32 de
// TensorRT (« -fp32- ») ne se lisent plus.
#include "app/play/engines/span_variants.h"

#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "core/utf8_path.h"
#include "onnx/sha256.h"

namespace kirari::app::play {
namespace {

TEST_CASE("SPAN : le nom d'une variante native rend son modèle d'origine", "[app][span_variants]") {
  SpanVariantKind kind = SpanVariantKind::Fp32Native;
  CHECK(span_variant_source("2x_AnimeJaNai_HD_V3.1_Sharp1_Performance-fp16c2-0123456789abcdef.span8",
                            &kind) == "2x_AnimeJaNai_HD_V3.1_Sharp1_Performance.onnx");
  CHECK(kind == SpanVariantKind::Fp16Native);
  CHECK(span_variant_source("modele-fp32n2-0123456789abcdef.span8", &kind) == "modele.onnx");
  CHECK(kind == SpanVariantKind::Fp32Native);
  CHECK_FALSE(span_variant_source("modele-fp16c2-0123456789ABCDEF.span8"));  // écrit en minuscules
  CHECK_FALSE(span_variant_source("modele-fp16c2-0123456789abcde.span8"));
}

// Les paquets natifs d'un rangement d'avant (-fp16c-, -fp32n-) ne se relisent pas non plus.
TEST_CASE("SPAN : les variantes quantifiées d'avant ne se lisent plus", "[app][span_variants]") {
  for (const std::string_view old :
       {"modele-fp16c-0123456789abcdef.span8", "modele-fp32n-0123456789abcdef.span8",
        "modele-fp8c-0123456789abcdef.span8", "modele-fp8-0123456789abcdef.onnx",
        "modele-fp32-0123456789abcdef.onnx", "modele-int8-0123456789abcdef.span8"})
    CHECK_FALSE(span_variant_source(std::string(old)));
}

TEST_CASE("SPAN : l'ordre des variantes par cran, et les crans offerts", "[app][span_variants]") {
  using enum SpanVariantKind;
  CHECK(span_variant_order(PrecisionTier::Balanced, {.native16 = true}) == std::vector{Fp16Native});
  CHECK(span_variant_order(PrecisionTier::Quality, {.native16 = true}) ==
        std::vector{Fp32Native, Fp16Native});
  CHECK(span_variant_order(PrecisionTier::Quality, {}).empty());  // le SPAN livré
  // L'INT8 au cran Performance seulement, sous Vulkan (int8) ; Équilibre reste le FP16.
  CHECK(span_variant_order(PrecisionTier::Performance, {.int8 = true}) == std::vector{Int8});
  CHECK(span_variant_order(PrecisionTier::Balanced, {.int8 = true}).empty());
  CHECK(span_variant_order(PrecisionTier::Performance, {}).empty());
  CHECK(span_tiers("2x_AnimeJaNai_HD_V3.1_Sharp1_Balanced.onnx", {.native = true}).quality);
  CHECK_FALSE(span_tiers("2x_AnimeJaNai_HD_V3.1_Sharp1_Balanced.onnx").quality);
  CHECK_FALSE(span_tiers("1x_ArtCNN_C4F16.onnx", {.native = true}).quality);  // pas un SPAN d'AnimeJaNai
}

TEST_CASE("SPAN INT8 : trouvé à côté du SPAN ou dans « modeles », au SHA-256 du modèle",
          "[app][span_variants]") {
  const std::filesystem::path root = kirari::test::scratch_root() / "kirari-span-int8-test";
  std::filesystem::remove_all(root);
  const std::filesystem::path models = root / "models";
  const std::filesystem::path derived = root / "modeles";
  std::filesystem::create_directories(models);
  std::filesystem::create_directories(derived);
  const std::filesystem::path span = models / "2x_AnimeJaNai_HD_V3.1_Sharp1_Performance.onnx";
  std::ofstream(span, std::ios::binary) << "span";
  const TierEngine vulkan{.int8 = true, .int8_dir = derived};
  CHECK_FALSE(span_tiers(span, vulkan).performance);
  CHECK_FALSE(int8_variant(span, derived));

  // Un fichier d'un autre SPAN (autre SHA-256) : offert au menu, refusé au chargement.
  std::ofstream(derived / "2x_AnimeJaNai_HD_V3.1_Sharp1_Performance-int8-0000000000000000.onnx") << "x";
  CHECK(span_tiers(span, vulkan).performance);
  CHECK_FALSE(span_tiers(span, {.int8_dir = derived}).performance);  // pas sous Vulkan
  CHECK_FALSE(int8_variant(span, derived));

  // Le bon fichier, livré à côté du SPAN.
  const auto sha = kirari::onnx::sha256_file_known(span);
  REQUIRE(sha);
  const std::filesystem::path shipped = span_variant_path(SpanVariantKind::Int8, span, models, *sha);
  CHECK(shipped.extension() == ".onnx");
  std::ofstream(shipped) << "int8";
  const auto found = int8_variant(span, derived);
  REQUIRE(found);
  CHECK(found->kind == SpanVariantKind::Int8);
  CHECK(found->onnx == shipped);
  SpanVariantKind kind = SpanVariantKind::Fp16Native;
  CHECK(span_variant_source(kirari::core::to_utf8(shipped.filename()), &kind) ==
        "2x_AnimeJaNai_HD_V3.1_Sharp1_Performance.onnx");
  CHECK(kind == SpanVariantKind::Int8);
  CHECK(variant_text(SpanVariantKind::Int8) == "INT8");
  std::filesystem::remove_all(root);
}

TEST_CASE("ArtCNN natif : la variante FP16 native est la copie « .artcnn » de l'ONNX",
          "[app][span_variants]") {
  const std::filesystem::path root = kirari::test::scratch_root() / "kirari-artcnn-test";
  std::filesystem::remove_all(root);
  std::filesystem::create_directories(root);
  const std::filesystem::path artcnn = root / "2x_ArtCNN_C4F16_rgb_fp16.onnx";
  std::ofstream(artcnn, std::ios::binary) << "graphe ArtCNN";
  const std::filesystem::path dir = root / "modeles";
  const auto native = native_variant(SpanVariantKind::Fp16Native, artcnn, dir);
  REQUIRE(native);
  CHECK(native->kind == SpanVariantKind::Fp16Native);
  CHECK(native->onnx.extension() == ".artcnn");  // le backend la calcule par ses noyaux, sans trtexec
  CHECK(native->onnx.parent_path() == dir);
  {
    // Le flux se ferme avant remove_all : Windows refuse d'effacer un fichier ouvert.
    std::ifstream copy(native->onnx, std::ios::binary);
    CHECK(std::string(std::istreambuf_iterator<char>(copy), std::istreambuf_iterator<char>()) ==
          "graphe ArtCNN");
  }
  // Rien que le FP16 : les sommes y sont déjà en f32.
  CHECK_FALSE(native_variant(SpanVariantKind::Fp32Native, artcnn, dir));
  std::filesystem::remove_all(root);
}

}  // namespace
}  // namespace kirari::app::play
