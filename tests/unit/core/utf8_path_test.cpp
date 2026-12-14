// Les chemins en UTF-8 (core/utf8_path.h) : ce que Windows lirait autrement dans sa page ANSI.
#include "core/utf8_path.h"

#include <string>

#include <catch2/catch_test_macros.hpp>

using namespace kirari::core;

TEST_CASE("to_utf8 et path_from_utf8 : aller-retour sans perte", "[core][utf8]") {
  const std::string text = "moteurs/日本 é/aji-v3-x.engine";
  const auto path = path_from_utf8(text);
  CHECK(to_utf8(path) == text);
  CHECK(to_utf8(path.filename()) == "aji-v3-x.engine");
  CHECK(path.u8string() == std::u8string(u8"moteurs/日本 é/aji-v3-x.engine"));
}
