// The home screen's embedded logo (logo.h) decodes to RGBA at the source file's size.
#include "app/play/ui/logo.h"

#include <catch2/catch_test_macros.hpp>

namespace kirari::app::play {

TEST_CASE("le logo embarqué se décode en 256 × 256 RGBA", "[logo]") {
  const auto image = decode_png(kLogoPng);
  REQUIRE(image.has_value());
  CHECK(image->width == 256);
  CHECK(image->height == 256);
  CHECK(image->pixels.size() == 256U * 256U * 4U);
}

TEST_CASE("des octets qui ne sont pas un PNG ne donnent pas d'image", "[logo]") {
  CHECK_FALSE(decode_png("pas un png").has_value());
  CHECK_FALSE(decode_png({}).has_value());
}

}  // namespace kirari::app::play
