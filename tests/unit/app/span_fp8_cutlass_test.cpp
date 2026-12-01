// La variante « -fp8c- » d'un SPAN (paquet « .span8 » des noyaux CUTLASS, tools/span/derive_span_fp8.py) :
// prise seulement avec un reçu de ce modèle et de ce fichier aux seuils de l'INT8, pas à ceux du FP8 par Q/DQ
// (sans GPU).
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/interfaces/catch_interfaces_capture.hpp>

#include "app/play/engines/span_int8.h"
#include "french_ui.h"
#include "prepare/sha256.h"

namespace kirari::app::play {
namespace {

namespace fs = std::filesystem;

struct Folder {
  Folder()
      : root(fs::temp_directory_path() /
             std::format("kirari-span-fp8c-test-{:x}",
                         std::hash<std::string>{}(Catch::getResultCapture().getCurrentTestName()))) {
    fs::remove_all(root);
    fs::create_directories(root / "modeles");
    span = root / "2x_AnimeJaNai_HD_V3.1_Balanced.onnx";
    write(span, "graphe fp16");
    sha = prepare::sha256_file(span).value();
    stem = "2x_AnimeJaNai_HD_V3.1_Balanced-fp8c-" + sha.substr(0, 16);
    write(package(), "paquet de poids");
  }
  ~Folder() {
    std::error_code ignored;
    fs::remove_all(root, ignored);
  }
  Folder(const Folder&) = delete;
  Folder& operator=(const Folder&) = delete;

  static void write(const fs::path& file, std::string_view text) {
    std::ofstream(file, std::ios::binary) << text;
  }
  fs::path dir() const { return root / "modeles"; }
  fs::path package() const { return dir() / (stem + ".span8"); }
  void receipt(double psnr_mean, double psnr_worst, double ssim,
               std::string_view format = "kirari-span-fp8c-v1", bool passed = true,
               double speedup = 1.30) const {
    write(
        dir() / (stem + ".toml"),
        std::format("format = \"{}\"\nsource_sha256 = \"{}\"\nmodel_sha256 = \"{}\"\npsnr_mean_db = {:.4f}\n"
                    "psnr_worst_db = {:.4f}\nssim_worst = {:.4f}\nspeedup = {:.4f}\npassed = {}\n",
                    format, sha, prepare::sha256_file(package()).value(), psnr_mean, psnr_worst, ssim,
                    speedup, passed ? "true" : "false"));
  }

  fs::path root;
  fs::path span;
  std::string sha;
  std::string stem;
};

}  // namespace

TEST_CASE("SPAN FP8 CUTLASS : le paquet d'un reçu qui passe les seuils de l'INT8", "[app][int8][fp8c]") {
  kirari::app::play::FrenchUi french;
  const Folder f;
  CHECK_FALSE(find_span_variant(SpanVariantKind::Fp8Cutlass, f.span, f.dir()).variant);  // sans reçu : rien
  f.receipt(52.0, 49.3, 0.9967);
  const SpanInt8Lookup found = find_span_variant(SpanVariantKind::Fp8Cutlass, f.span, f.dir());
  REQUIRE(found.variant);
  CHECK(found.variant->kind == SpanVariantKind::Fp8Cutlass);
  CHECK(found.variant->onnx.extension() ==
        ".span8");  // le chemin du paquet, que le backend construit sans trtexec
  CHECK(found.variant->onnx == f.package());
  CHECK(found.note.find("PSNR moyen 52.0 dB") != std::string::npos);
  CHECK(variant_text(SpanVariantKind::Fp8Cutlass) == "FP8 CUTLASS");
}

TEST_CASE("SPAN FP8 CUTLASS : un reçu v1 se lit encore, sans valoir reçu v2 (3.7b)", "[app][int8][fp8c]") {
  kirari::app::play::FrenchUi french;
  const Folder f;
  f.receipt(52.0, 49.3, 0.9967);
  const SpanFp8Context here{.gpu_arch = "sm_89", .kernels_version = 1, .width = 1280, .height = 720};
  const SpanInt8Lookup found = find_span_variant(SpanVariantKind::Fp8Cutlass, f.span, f.dir(), &here);
  REQUIRE(found.variant);
  CHECK_FALSE(found.variant->receipt_v2);  // l'Auto ne le prend pas
  CHECK(found.unvalidated_size.empty());
}

TEST_CASE("SPAN FP8 CUTLASS : un reçu d'avant le nouveau nom (ajp) se lit comme le sien",
          "[app][int8][fp8c]") {
  kirari::app::play::FrenchUi french;
  const Folder f;
  f.receipt(52.0, 49.3, 0.9967, "ajp-span-fp8c-v1");
  const SpanInt8Lookup v1 = find_span_variant(SpanVariantKind::Fp8Cutlass, f.span, f.dir());
  REQUIRE(v1.variant);
  CHECK_FALSE(v1.variant->receipt_v2);
  f.receipt(52.0, 49.3, 0.9967, "ajp-span-fp8c-v2");
  const SpanInt8Lookup v2 = find_span_variant(SpanVariantKind::Fp8Cutlass, f.span, f.dir());
  REQUIRE(v2.variant);
  CHECK(v2.variant->receipt_v2);
  f.receipt(52.0, 49.3, 0.9967, "ajp-span-fp8c-v9");
  CHECK_FALSE(find_span_variant(SpanVariantKind::Fp8Cutlass, f.span, f.dir()).variant);
}

TEST_CASE("SPAN FP8 CUTLASS : un reçu v1 sans gain mesuré est refusé, il échappait aux portes v2 (C46-17)",
          "[app][int8][fp8c]") {
  kirari::app::play::FrenchUi french;
  const Folder f;
  f.receipt(52.0, 49.3, 0.9967, "kirari-span-fp8c-v1", true, 0.0);  // dérivé sans --trtexec : speedup = 0
  const SpanInt8Lookup unmeasured = find_span_variant(SpanVariantKind::Fp8Cutlass, f.span, f.dir());
  CHECK_FALSE(unmeasured.variant);
  CHECK(unmeasured.note.find("gain sur le FP16 non mesuré") != std::string::npos);
  f.receipt(52.0, 49.3, 0.9967, "kirari-span-fp8c-v1", true, 1.01);
  CHECK_FALSE(find_span_variant(SpanVariantKind::Fp8Cutlass, f.span, f.dir()).variant);
  f.receipt(52.0, 49.3, 0.9967, "kirari-span-fp8c-v1", true, 1.40);
  CHECK(find_span_variant(SpanVariantKind::Fp8Cutlass, f.span, f.dir()).variant);
}

TEST_CASE("l'ordre des variantes de SPAN : la plus basse précision qui passe la porte (3.6)",
          "[app][int8][fp8c]") {
  using enum SpanVariantKind;
  const SpanVariantCaps ada{.cutlass = true, .fp8 = true, .int8 = true};
  CHECK(span_variant_order(PrecisionTier::Performance, ada, false) == std::vector{Fp8Cutlass, Fp8, Int8});
  // Un préréglage : sans le FP8 par Q/DQ et ses seuils lâches.
  CHECK(span_variant_order(PrecisionTier::Performance, ada, true) == std::vector{Fp8Cutlass, Int8});
  // L'Équilibre joue le FP16 livré, même avec un reçu INT8 sur le disque (A49-07).
  CHECK(span_variant_order(PrecisionTier::Balanced, ada, true).empty());
  CHECK(span_variant_order(PrecisionTier::Balanced, ada, false).empty());
  CHECK(span_variant_order(PrecisionTier::Quality, ada, true) == std::vector{Fp32});
  const SpanVariantCaps turing{.cutlass = false, .fp8 = false, .int8 = true};
  CHECK(span_variant_order(PrecisionTier::Performance, turing, true) == std::vector{Int8});
  CHECK(span_variant_order(PrecisionTier::Performance, SpanVariantCaps{}, true).empty());  // Vulkan : le FP16
}

TEST_CASE("SPAN natif : FP16 à l'Équilibre et en repli, sommes f32 à la Qualité", "[app][int8][fp8c]") {
  using enum SpanVariantKind;
  const SpanVariantCaps native{.cutlass = true, .native16 = true, .fp8 = true, .int8 = true};
  CHECK(span_variant_order(PrecisionTier::Balanced, native, true) == std::vector{Fp16Cutlass});
  CHECK(span_variant_order(PrecisionTier::Performance, native, true) ==
        std::vector{Fp8Cutlass, Int8, Fp16Cutlass});
  CHECK(span_variant_order(PrecisionTier::Quality, native, true) ==
        std::vector{Fp32Native, Fp32, Fp16Cutlass});
  // Les paquets se nomment comme les autres variantes, et leurs badges du cache retrouvent le modèle.
  SpanVariantKind kind = Int8;
  CHECK(span_int8_source("2x_AnimeJaNai_b5f48-fp16c-0123456789abcdef.span8", &kind) ==
        "2x_AnimeJaNai_b5f48.onnx");
  CHECK(kind == Fp16Cutlass);
  CHECK(span_int8_source("2x_AnimeJaNai_b5f48-fp32n-0123456789abcdef.span8", &kind) ==
        "2x_AnimeJaNai_b5f48.onnx");
  CHECK(kind == Fp32Native);
  CHECK(variant_text(Fp16Cutlass) == "FP16 native");
  CHECK(variant_text(Fp32Native) == "FP32 native");
}

TEST_CASE("SPAN natif : le cran Qualité offert aux SPAN d'AnimeJaNai, sans paquet", "[app][int8][fp8c]") {
  const Folder f;
  CHECK_FALSE(span_tiers(f.span, f.dir(), false, false, false).quality);
  CHECK(span_tiers(f.span, f.dir(), false, false, true).quality);
  CHECK_FALSE(span_tiers(f.span.parent_path() / "2x_ArtCNN_C4F32.onnx", f.dir(), false, false, true).quality);
}

TEST_CASE("SPAN FP8 CUTLASS : un score que le FP8 par Q/DQ accepterait ne suffit pas", "[app][int8][fp8c]") {
  kirari::app::play::FrenchUi french;
  const Folder f;
  f.receipt(35.0, 30.0, 0.95);  // au-dessus des seuils lâches du FP8 (30, 26, 0,93), sous ceux de l'INT8
  const SpanInt8Lookup found = find_span_variant(SpanVariantKind::Fp8Cutlass, f.span, f.dir());
  CHECK_FALSE(found.variant);
  CHECK(found.note.find("sous les garde-fous") != std::string::npos);
  f.receipt(52.0, 37.0, 0.9967);  // le pire PSNR sous 38 dB
  CHECK_FALSE(find_span_variant(SpanVariantKind::Fp8Cutlass, f.span, f.dir()).variant);
  f.receipt(52.0, 49.0, 0.980);  // le pire SSIM sous 0,985
  CHECK_FALSE(find_span_variant(SpanVariantKind::Fp8Cutlass, f.span, f.dir()).variant);
  f.receipt(52.0, 49.0, 0.9967, "kirari-span-fp8c-v1", false);  // passed = false
  CHECK_FALSE(find_span_variant(SpanVariantKind::Fp8Cutlass, f.span, f.dir()).variant);
}

TEST_CASE("SPAN FP8 CUTLASS : reçu d'un autre format, d'un autre modèle ou paquet modifié",
          "[app][int8][fp8c]") {
  kirari::app::play::FrenchUi french;
  const Folder f;
  f.receipt(52.0, 49.0, 0.9967, "kirari-span-fp8-v1");  // le format du FP8 par Q/DQ
  const SpanInt8Lookup wrong = find_span_variant(SpanVariantKind::Fp8Cutlass, f.span, f.dir());
  CHECK_FALSE(wrong.variant);
  CHECK(wrong.note.find("format inconnu") != std::string::npos);

  f.receipt(52.0, 49.0, 0.9967);
  REQUIRE(find_span_variant(SpanVariantKind::Fp8Cutlass, f.span, f.dir()).variant);
  Folder::write(f.span, "un autre graphe");  // le SPAN d'origine a changé : le reçu n'est plus le sien
  CHECK_FALSE(find_span_variant(SpanVariantKind::Fp8Cutlass, f.span, f.dir()).variant);

  const Folder g;
  g.receipt(52.0, 49.0, 0.9967);
  Folder::write(g.package(), "paquet retouché");
  const SpanInt8Lookup edited = find_span_variant(SpanVariantKind::Fp8Cutlass, g.span, g.dir());
  CHECK_FALSE(edited.variant);
  CHECK(edited.note.find("modifié depuis son reçu") != std::string::npos);
}

TEST_CASE("SPAN FP8 CUTLASS : un reçu vide ou illisible et un paquet tronqué se refont (A02-14)",
          "[app][int8][fp8c]") {
  kirari::app::play::FrenchUi french;
  const Folder f;
  Folder::write(f.dir() / (f.stem + ".toml"), "");  // coupure : le reçu est resté vide sous son nom
  const SpanInt8Lookup empty = find_span_variant(SpanVariantKind::Fp8Cutlass, f.span, f.dir());
  CHECK_FALSE(empty.variant);
  CHECK(empty.stale);
  CHECK(empty.note.find("reçu vide") != std::string::npos);

  Folder::write(f.dir() / (f.stem + ".toml"), "format = \"kirari-span");  // coupé au milieu d'une ligne
  const SpanInt8Lookup cut = find_span_variant(SpanVariantKind::Fp8Cutlass, f.span, f.dir());
  CHECK_FALSE(cut.variant);
  CHECK(cut.stale);

  f.receipt(52.0, 49.0, 0.9967);
  Folder::write(f.package(), "");  // le paquet est resté vide : son SHA n'est plus celui du reçu
  const SpanInt8Lookup truncated = find_span_variant(SpanVariantKind::Fp8Cutlass, f.span, f.dir());
  CHECK_FALSE(truncated.variant);
  CHECK(truncated.stale);

  f.receipt(52.0, 49.0, 0.9967, "kirari-span-fp8-v1");  // un vrai autre format reste un refus
  CHECK_FALSE(find_span_variant(SpanVariantKind::Fp8Cutlass, f.span, f.dir()).stale);
}

TEST_CASE("SPAN FP8 CUTLASS : le cran Performance demande le moteur qui sait le paquet",
          "[app][int8][fp8c]") {
  kirari::app::play::FrenchUi french;
  const Folder f;
  f.receipt(52.0, 49.0, 0.9967);
  CHECK(span_tiers(f.span, f.dir(), true, true).performance);
  CHECK_FALSE(span_tiers(f.span, f.dir(), true, false).performance);  // moteur FP8 sans les noyaux CUTLASS
  CHECK_FALSE(span_tiers(f.span, f.dir(), false, false).performance);
  CHECK_FALSE(span_tiers(f.span, f.dir(), true).performance);  // l'appel d'avant : la variante n'est pas lue
}

TEST_CASE("SPAN FP8 CUTLASS : le nom d'origine se lit dans celui du paquet", "[app][int8][fp8c]") {
  kirari::app::play::FrenchUi french;
  SpanVariantKind kind = SpanVariantKind::Int8;
  CHECK(span_int8_source("modele-fp8c-0123456789abcdef.span8", &kind) == "modele.onnx");
  CHECK(kind == SpanVariantKind::Fp8Cutlass);
  CHECK_FALSE(span_int8_source("modele-fp8c-0123456789abcdef.onnx"));  // un paquet n'est pas un ONNX
  CHECK_FALSE(span_int8_source("modele-fp8-0123456789abcdef.span8"));
  CHECK(span_int8_source("modele-fp8-0123456789abcdef.onnx", &kind) == "modele.onnx");
  CHECK(kind == SpanVariantKind::Fp8);
}

}  // namespace kirari::app::play
