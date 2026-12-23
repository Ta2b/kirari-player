// Text subtitles from an MP4 (mov_text) and from a WebVTT track go to the subtitles module.
#include "app/play/player/bridges.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdlib>
#include <memory>
#include <string>
#include <string_view>
#include <variant>

#include <catch2/catch_test_macros.hpp>

extern "C" {
#include <libavcodec/avcodec.h>
}

#include "app/play/session/audio_read.h"
#include "clip_writer.h"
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

// Refused here, the track is not in the menu and the missing sound is told; its decoder would only refuse it
// once the video plays.
TEST_CASE("audio_codec_info: a codec without an allowed decoder is refused", "[app][audio]") {
  const auto info_of = [](AVCodecID codec) {
    AVCodecParameters* raw = avcodec_parameters_alloc();
    REQUIRE(raw != nullptr);
    raw->codec_type = AVMEDIA_TYPE_AUDIO;
    raw->codec_id = codec;
    raw->sample_rate = 48'000;
    auto copy = media::CodecParameters::copy_of(*raw);
    avcodec_parameters_free(&raw);
    REQUIRE(copy);
    return audio_codec_info(
        media::TrackInfo{.index = 1, .kind = media::TrackKind::Audio, .parameters = *copy});
  };
  CHECK(info_of(AV_CODEC_ID_FLAC));
  CHECK(info_of(AV_CODEC_ID_TTA));
  CHECK(info_of(AV_CODEC_ID_WAVPACK));
  const auto cook = info_of(AV_CODEC_ID_COOK);  // RealAudio, that FFmpeg could decode
  REQUIRE_FALSE(cook);
  CHECK(cook.error().code == RefusalCode::AudioCodecUnavailable);
}

// An MKV whose only sound track comes out of this encoder, read by the player's own decoder: a 440 Hz tone.
void check_tone_of(const std::string& encoder) {
  const auto file = media::test::write_clip(media::test::ClipSpec{
      .name = "app-sound-" + encoder + ".mkv", .frames = 75, .audio = {{.encoder = encoder}}});
  REQUIRE(file);
  auto opened = open_audio(*file, {});
  REQUIRE(opened);
  CHECK(opened->track.codec == encoder);
  const auto mono = decode_span(opened->demuxer, opened->track, 0, 1'000'000, {});
  REQUIRE(mono);
  REQUIRE(mono->size() == 8'000);
  CHECK(std::ranges::max(*mono) > 0.25F);
  int rises = 0;
  for (std::size_t k = 1; k < mono->size(); ++k) rises += (*mono)[k - 1] < 0.0F && (*mono)[k] >= 0.0F ? 1 : 0;
  CHECK(std::abs(rises - 440) <= 2);
}

TEST_CASE("An MKV with a TTA track is heard", "[app][audio]") {
  check_tone_of("tta");
}

TEST_CASE("An MKV with a WavPack track is heard", "[app][audio]") {
  check_tone_of("wavpack");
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
