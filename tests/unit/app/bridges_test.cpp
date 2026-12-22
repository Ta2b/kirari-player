// Text subtitles from an MP4 (mov_text) and from a WebVTT track go to the subtitles module.
#include "app/play/player/bridges.h"

#include <array>
#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <variant>

#include <catch2/catch_test_macros.hpp>

extern "C" {
#include <libavcodec/avcodec.h>
}

#include "media/track.h"

namespace kirari::app::play {
namespace {

std::string_view text_of(std::span<const std::byte> bytes) {
  return {reinterpret_cast<const char*>(bytes.data()), bytes.size()};
}

TEST_CASE("mov_text: the text behind its length, without the style boxes", "[app][subs]") {
  // "Hello" (5 bytes), then a "styl" style box the module does not read.
  constexpr std::array kPacket{std::byte{0},   std::byte{5},   std::byte{'H'}, std::byte{'e'},
                               std::byte{'l'}, std::byte{'l'}, std::byte{'o'}, std::byte{0},
                               std::byte{0},   std::byte{0},   std::byte{10},  std::byte{'s'},
                               std::byte{'t'}, std::byte{'y'}, std::byte{'l'}};
  CHECK(text_of(mov_text_payload(kPacket)) == "Hello");
  // A length past the packet (cut packet): what remains; too short: nothing.
  constexpr std::array kCut{std::byte{0}, std::byte{9}, std::byte{'O'}, std::byte{'k'}};
  CHECK(text_of(mov_text_payload(kCut)) == "Ok");
  constexpr std::array kTiny{std::byte{0}};
  CHECK(mov_text_payload(kTiny).empty());
}

std::shared_ptr<const media::CodecParameters> no_extradata() {
  AVCodecParameters* raw = avcodec_parameters_alloc();
  REQUIRE(raw != nullptr);
  auto copy = media::CodecParameters::copy_of(*raw);
  avcodec_parameters_free(&raw);
  REQUIRE(copy);
  return *copy;
}

TEST_CASE("WebVTT: its track is read with its own markup, the other texts as SRT", "[app][subs]") {
  const auto markup_of = [](std::string_view codec) {
    const media::TrackInfo track{.index = 2,
                                 .kind = media::TrackKind::Subtitle,
                                 .codec = std::string(codec),
                                 .parameters = no_extradata()};
    const auto select = subtitle_track(track, 3);
    REQUIRE(select);
    REQUIRE(std::holds_alternative<subs::TextStream>(select->source));
    return std::get<subs::TextStream>(select->source).markup;
  };
  CHECK(markup_of("webvtt") == subs::TextMarkup::WebVtt);
  CHECK(markup_of("subrip") == subs::TextMarkup::Srt);
  CHECK(markup_of("mov_text") == subs::TextMarkup::Srt);
}

}  // namespace
}  // namespace kirari::app::play
