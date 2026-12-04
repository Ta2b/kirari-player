// Les variantes natives d'un SPAN (« -fp16c- », « -fp32n- ») : leurs noms, l'ordre des crans, les crans
// offerts. Les variantes quantifiées (FP8 « -fp8c- » et ses reçus, ONNX « -int8- », « -fp8- », « -fp32- » de
// TensorRT) ne se lisent plus.
#include "app/play/engines/span_variants.h"

#include <string>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>

namespace kirari::app::play {
namespace {

TEST_CASE("SPAN : le nom d'une variante native rend son modèle d'origine", "[app][span_variants]") {
  SpanVariantKind kind = SpanVariantKind::Fp32Native;
  CHECK(span_variant_source("2x_AnimeJaNai_HD_V3.1_Sharp1_Performance-fp16c-0123456789abcdef.span8", &kind) ==
        "2x_AnimeJaNai_HD_V3.1_Sharp1_Performance.onnx");
  CHECK(kind == SpanVariantKind::Fp16Native);
  CHECK(span_variant_source("modele-fp32n-0123456789abcdef.span8", &kind) == "modele.onnx");
  CHECK(kind == SpanVariantKind::Fp32Native);
  CHECK_FALSE(span_variant_source("modele-fp16c-0123456789ABCDEF.span8"));  // écrit en minuscules
  CHECK_FALSE(span_variant_source("modele-fp16c-0123456789abcde.span8"));
}

TEST_CASE("SPAN : les variantes quantifiées d'avant ne se lisent plus", "[app][span_variants]") {
  for (const std::string_view old :
       {"modele-fp8c-0123456789abcdef.span8", "modele-int8-0123456789abcdef.onnx",
        "modele-fp8-0123456789abcdef.onnx", "modele-fp32-0123456789abcdef.onnx"})
    CHECK_FALSE(span_variant_source(std::string(old)));
}

TEST_CASE("SPAN : l'ordre des variantes par cran, et les crans offerts", "[app][span_variants]") {
  using enum SpanVariantKind;
  CHECK(span_variant_order(PrecisionTier::Balanced, {.native16 = true}) == std::vector{Fp16Native});
  CHECK(span_variant_order(PrecisionTier::Quality, {.native16 = true}) ==
        std::vector{Fp32Native, Fp16Native});
  CHECK(span_variant_order(PrecisionTier::Quality, {}).empty());  // le SPAN livré
  CHECK(span_tiers("2x_AnimeJaNai_HD_V3.1_Sharp1_Balanced.onnx", true).quality);
  CHECK_FALSE(span_tiers("2x_AnimeJaNai_HD_V3.1_Sharp1_Balanced.onnx").quality);
  CHECK_FALSE(span_tiers("1x_ArtCNN_C4F16.onnx", true).quality);  // pas un SPAN d'AnimeJaNai
}

}  // namespace
}  // namespace kirari::app::play
