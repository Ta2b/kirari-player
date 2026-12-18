// Text subtitles from an MP4 (mov_text) and from a WebVTT go to the subtitles module.
#include "app/play/player/bridges.h"

#include <array>
#include <cstddef>
#include <string_view>

#include <catch2/catch_test_macros.hpp>

namespace kirari::app::play {
namespace {

std::string_view text_of(std::span<const std::byte> bytes) {
  return {reinterpret_cast<const char*>(bytes.data()), bytes.size()};
}

TEST_CASE("mov_text : le texte derrière sa longueur, sans les boîtes de style", "[app][subs]") {
  // "Salut" (5 bytes), then a "styl" style box the module does not read.
  constexpr std::array kPacket{std::byte{0},   std::byte{5},   std::byte{'S'}, std::byte{'a'},
                               std::byte{'l'}, std::byte{'u'}, std::byte{'t'}, std::byte{0},
                               std::byte{0},   std::byte{0},   std::byte{10},  std::byte{'s'},
                               std::byte{'t'}, std::byte{'y'}, std::byte{'l'}};
  CHECK(text_of(mov_text_payload(kPacket)) == "Salut");
  // A length past the packet (cut packet): what remains; too short: nothing.
  constexpr std::array kCut{std::byte{0}, std::byte{9}, std::byte{'O'}, std::byte{'k'}};
  CHECK(text_of(mov_text_payload(kCut)) == "Ok");
  constexpr std::array kTiny{std::byte{0}};
  CHECK(mov_text_payload(kTiny).empty());
}

}  // namespace
}  // namespace kirari::app::play
