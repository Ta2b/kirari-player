// A SPAN's variants: native ("-fp16c2-", "-fp32n2-"); their names, their order, the notches offered. The
// INT8 ("-int8-"), FP8 ("-fp8c-", "-fp8-") and TensorRT's FP32 ("-fp32-") variants are no longer read.
#include "app/play/engines/span_variants.h"

#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/ui/visible_error.h"

namespace kirari::app::play {
namespace {

TEST_CASE("SPAN: the name of a native variant renders its original model", "[app][span_variants]") {
  SpanVariantKind kind = SpanVariantKind::Fp32Native;
  CHECK(span_variant_source("2x_AnimeJaNai_HD_V3.1_Sharp1_Performance-fp16c2-0123456789abcdef.span8",
                            &kind) == "2x_AnimeJaNai_HD_V3.1_Sharp1_Performance.onnx");
  CHECK(kind == SpanVariantKind::Fp16Native);
  CHECK(span_variant_source("modele-fp32n2-0123456789abcdef.span8", &kind) == "modele.onnx");
  CHECK(kind == SpanVariantKind::Fp32Native);
  CHECK_FALSE(span_variant_source("modele-fp16c2-0123456789ABCDEF.span8"));  // written in lower case
  CHECK_FALSE(span_variant_source("modele-fp16c2-0123456789abcde.span8"));
}

// Native packages from an earlier layout (-fp16c-, -fp32n-) are not read back either.
TEST_CASE("SPAN: the old quantized variants no longer read", "[app][span_variants]") {
  for (const std::string_view old :
       {"modele-fp16c-0123456789abcdef.span8", "modele-fp32n-0123456789abcdef.span8",
        "modele-fp8c-0123456789abcdef.span8", "modele-fp8-0123456789abcdef.onnx",
        "modele-fp32-0123456789abcdef.onnx", "modele-int8-0123456789abcdef.span8"})
    CHECK_FALSE(span_variant_source(std::string(old)));
}

// Both losses are measured on a real picture (docs/engines.md): the f16 sums at Balance, 62.8 dB, the f32
// sums at Quality for 3.8 ms more per frame, with the f16 package if the f32 one is refused.
TEST_CASE("SPAN: the order of the native variants per level, and the offered levels",
          "[app][span_variants]") {
  using enum SpanVariantKind;
  constexpr SpanVariantCaps span{.native16 = true, .acc32 = true};
  constexpr SpanVariantCaps artcnn{.native16 = true};  // native ArtCNN: FP16 only
  CHECK(span_variant_order(PrecisionTier::Balanced, span) == std::vector{Fp16Native});
  CHECK(span_variant_order(PrecisionTier::Quality, span) == std::vector{Fp32Native, Fp16Native});
  CHECK(span_variant_order(PrecisionTier::Quality, artcnn) == std::vector{Fp16Native});
  CHECK(span_variant_order(PrecisionTier::Quality, {}).empty());  // the shipped SPAN
  CHECK(span_tiers("2x_AnimeJaNai_HD_V3.1_Sharp1_Balanced.onnx", {.native = true}).quality);
  CHECK_FALSE(span_tiers("2x_AnimeJaNai_HD_V3.1_Sharp1_Balanced.onnx").quality);
  CHECK_FALSE(span_tiers("1x_ArtCNN_C4F16.onnx", {.native = true}).quality);  // not an AnimeJaNai SPAN
}

// F08-01: the INT8 SPAN (Performance under Vulkan) is retired; its files are no longer read.
TEST_CASE("SPAN INT8: an \"-int8-\" file is no longer a variant", "[app][span_variants]") {
  CHECK_FALSE(span_variant_source("2x_AnimeJaNai_HD_V3.1_Sharp1_Performance-int8-0123456789abcdef.onnx"));
}

// F08-10: a replaced model leaves no package of its former SHA-256 behind.
TEST_CASE("SPAN: writing a native package removes those of a replaced model", "[app][span_variants]") {
  const std::filesystem::path root = kirari::test::scratch_root() / "kirari-span-purge-test";
  std::filesystem::remove_all(root);
  std::filesystem::create_directories(root);
  const std::filesystem::path artcnn = root / "2x_ArtCNN_C4F16_rgb_fp16.onnx";
  std::ofstream(artcnn, std::ios::binary) << "ArtCNN graph";
  const std::filesystem::path dir = root / "modeles";
  std::filesystem::create_directories(dir);
  const std::filesystem::path old = dir / "2x_ArtCNN_C4F16_rgb_fp16-fp16c2-0000000000000000.artcnn";
  const std::filesystem::path other = dir / "2x_ArtCNN_C4F32_rgb_fp16-fp16c2-0000000000000000.artcnn";
  std::ofstream(old) << "old";
  std::ofstream(other) << "another model";
  const auto native = native_variant(SpanVariantKind::Fp16Native, artcnn, dir);
  REQUIRE(native);
  CHECK(std::filesystem::exists(native->onnx));
  CHECK_FALSE(std::filesystem::exists(old));
  CHECK(std::filesystem::exists(other));
  std::filesystem::remove_all(root);
}

TEST_CASE("native ArtCNN: the native FP16 variant is the \".artcnn\" copy of the ONNX",
          "[app][span_variants]") {
  const std::filesystem::path root = kirari::test::scratch_root() / "kirari-artcnn-test";
  std::filesystem::remove_all(root);
  std::filesystem::create_directories(root);
  const std::filesystem::path artcnn = root / "2x_ArtCNN_C4F16_rgb_fp16.onnx";
  std::ofstream(artcnn, std::ios::binary) << "ArtCNN graph";
  const std::filesystem::path dir = root / "modeles";
  const auto native = native_variant(SpanVariantKind::Fp16Native, artcnn, dir);
  REQUIRE(native);
  CHECK(native->kind == SpanVariantKind::Fp16Native);
  CHECK(native->onnx.extension() == ".artcnn");  // the backend computes it with its kernels, without trtexec
  CHECK(native->onnx.parent_path() == dir);
  {
    // The stream closes before remove_all: Windows refuses to delete an open file.
    std::ifstream copy(native->onnx, std::ios::binary);
    CHECK(std::string(std::istreambuf_iterator<char>(copy), std::istreambuf_iterator<char>()) ==
          "ArtCNN graph");
  }
  // Copied halfway with its folder: copied again, instead of refused at each opening.
  std::filesystem::resize_file(native->onnx, 5);
  REQUIRE(native_variant(SpanVariantKind::Fp16Native, artcnn, dir));
  CHECK(std::filesystem::file_size(native->onnx) == std::filesystem::file_size(artcnn));
  // Nothing but FP16: sums are already in f32 there.
  CHECK_FALSE(native_variant(SpanVariantKind::Fp32Native, artcnn, dir));
  std::filesystem::remove_all(root);
}

// On a full or read-only disk the engine was handed the ONNX, which its native kernels never read, and the
// notice blamed the card.
TEST_CASE("SPAN: variants the disk refuses give the disk's reason, not the ONNX", "[app][span_variants]") {
  const kirari::test::ScratchDir root("span-disk");
  const std::filesystem::path artcnn = root / "2x_ArtCNN_C4F16_rgb_fp16.onnx";
  std::ofstream(artcnn, std::ios::binary) << "ArtCNN graph";
  std::ofstream(root / "modeles") << "a file where the folder should be";
  SpanVariantQueue blocked({SpanVariantKind::Fp16Native}, artcnn, root / "modeles");
  CHECK_FALSE(blocked.next());
  REQUIRE(blocked.refusal());
  CHECK(visible_error(*blocked.refusal()) == "a file could not be read or written");

  // Refused by the engine, the last one's reason; nothing to say when the engine reads the ONNX itself.
  SpanVariantQueue refused({SpanVariantKind::Fp16Native}, artcnn, root / "derived");
  const auto made = refused.next();
  REQUIRE(made);
  CHECK(std::filesystem::exists(made->onnx));
  CHECK_FALSE(refused.refusal());
  refused.refuse(Refusal{RefusalCode::GpuMemoryExhausted, "out of memory"});
  CHECK_FALSE(refused.next());
  REQUIRE(refused.refusal());
  CHECK(refused.refusal()->code == RefusalCode::GpuMemoryExhausted);

  SpanVariantQueue none({}, artcnn, root / "derived");
  CHECK_FALSE(none.next());
  CHECK_FALSE(none.refusal());
}

}  // namespace
}  // namespace kirari::app::play
