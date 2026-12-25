// The embedded shaders (render/shaders.h): the bytes libplacebo reads, whatever the checkout.
#include "render/shaders.h"

#include <string_view>

#include <catch2/catch_test_macros.hpp>

namespace {

using namespace kirari::render;

TEST_CASE("the embedded shaders have no carriage return", "[render]") {
  // A Windows checkout turned the .hook files into CRLF: a mark stayed in the header, the hook's body
  // disappeared, and the LUT stack no longer compiled (rc.1 to rc.3).
  for (const std::string_view text : {shaders::grade_common, shaders::grade_table, shaders::grade_pass,
                                      shaders::emitters, shaders::sharpen}) {
    REQUIRE_FALSE(text.empty());
    CHECK(text.find('\r') == std::string_view::npos);
  }
}

TEST_CASE("the table's mark is the one grade_pass.cpp replaces", "[render]") {
  const std::string_view table = shaders::grade_table;
  const std::size_t at = table.find("//@KG_STACK@\n");
  REQUIRE(at != std::string_view::npos);
  CHECK(table.find("//@", at + 1) == std::string_view::npos);
}

}  // namespace
