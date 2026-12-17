// The embedded hooks (render/shaders.h): the bytes libplacebo reads, whatever the checkout.
#include "render/shaders.h"

#include <string_view>

#include <catch2/catch_test_macros.hpp>

namespace {

using namespace kirari::render;

TEST_CASE("les hooks embarqués n'ont aucun retour chariot", "[render]") {
  // A Windows checkout turned the .hook files into CRLF: the look's texture mark stayed in the header, the
  // hook's body disappeared, and the LUT stack no longer compiled (rc.1 to rc.3).
  for (const std::string_view text : {shaders::anime_hdr_params, shaders::anime_hdr_anime,
                                      shaders::anime_hdr_look, shaders::anime_hdr_black, shaders::sharpen}) {
    REQUIRE_FALSE(text.empty());
    CHECK(text.find('\r') == std::string_view::npos);
  }
}

TEST_CASE("les marques du look sont celles que grade.cpp remplace", "[render]") {
  // grade.cpp removes the whole texture line (mark and "\n"): a mark left in the header cuts the hook.
  const std::string_view look = shaders::anime_hdr_look;
  for (const std::string_view mark : {"//@LOOK_PARAMS@", "//@LOOK_BINDS@\n", "//@LOOK_CHAIN@"}) {
    const std::size_t at = look.find(mark);
    REQUIRE(at != std::string_view::npos);
    CHECK(look.find(mark, at + 1) == std::string_view::npos);
  }
}

}  // namespace
