// Les tampons de TemporalFix fusionné (spec/tfix_fused.h, tfix_layout) : en plans, par pixel pour les noyaux
// natifs, et par pixel entrée par entrée pour celles qu'une Conv Vulkan lit en Nhwc16.
#include "kernels/spec/tfix_fused.h"

#include <cstddef>

#include <catch2/catch_test_macros.hpp>

namespace kirari::kernels {
namespace {

constexpr int kH = 544;  // un réseau en demi-taille de 1080p
constexpr int kW = 960;

// La place d'un tampon : de son début au suivant, alignement compris.
std::size_t span_of(std::size_t begin, std::size_t next) {
  return next - begin;
}

TEST_CASE("TemporalFix : une entrée rangée par pixel prend le pas de 16 ou 32 canaux",
          "[kernels][tfix_fused]") {
  constexpr TfixLayout planes = tfix_layout(kH, kW, true, false);
  constexpr TfixLayout native = tfix_layout(kH, kW, true, true);
  // X_1 seul par pixel : 26 → 32 canaux ; X_0 et X_2 restent en plans, l'entrée de la tête aussi.
  constexpr TfixLayout x1 = tfix_layout(kH, kW, true, false, 1U << 1);
  const auto plane = static_cast<std::size_t>(tfix_block_x(1, kH, kW).plane());
  CHECK(span_of(planes.x[1], planes.y[1]) == tfix_align(std::size_t{kTfixSupports} * kTfixX * plane));
  CHECK(span_of(x1.x[1], x1.y[1]) == tfix_align(std::size_t{kTfixSupports} * 32 * plane));
  CHECK(span_of(x1.x[0], x1.y[0]) == span_of(planes.x[0], planes.y[0]));
  CHECK(span_of(x1.x[2], x1.y[2]) == span_of(planes.x[2], planes.y[2]));
  CHECK(span_of(x1.conf_in, x1.mask_half) == span_of(planes.conf_in, planes.mask_half));

  // Toutes les entrées par pixel : les mêmes pas que les noyaux natifs, sorties en plans.
  constexpr unsigned all = 0b111U | kTfixHwcConf;
  constexpr TfixLayout hwc = tfix_layout(kH, kW, true, false, all);
  for (std::size_t b = 0; b < 3; ++b) {
    CHECK(span_of(hwc.x[b], hwc.y[b]) == span_of(native.x[b], native.y[b]));
  }
  CHECK(span_of(hwc.conf_in, hwc.mask_half) == span_of(native.conf_in, native.mask_half));
  CHECK(span_of(hwc.y[2], hwc.conf_in) == span_of(planes.y[2], planes.conf_in));
}

}  // namespace
}  // namespace kirari::kernels
