#include "media/telecine.h"

#include <array>
#include <cstdint>
#include <tuple>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "clips.h"
#include "media/demuxer.h"

using kirari::media::TelecineMeter;

namespace {

constexpr int kWidth = 96;
constexpr int kHeight = 64;

// The film at time t: patterns that advance 5 pixels per step, with relief on each line.
int film(int x, int y, int t) {
  return 20 + ((x + 5 * t) * 11 + y * 3) % 200;
}

struct Image {
  std::vector<std::uint8_t> bytes;
  int sample_bytes;
  int bits;
};

// One field of each parity taken at time `top_time` and `bottom_time`; noise: a noise of ±noise levels
// specific to each image (seed), like the one an MPEG-2 encoder leaves on a repeated field.
Image interlaced(int top_time, int bottom_time, int bits, int noise = 0, int seed = 0) {
  Image image{.bytes = {}, .sample_bytes = bits > 8 ? 2 : 1, .bits = bits};
  image.bytes.resize(static_cast<std::size_t>(kWidth * kHeight * image.sample_bytes));
  for (int y = 0; y < kHeight; ++y) {
    for (int x = 0; x < kWidth; ++x) {
      // Unsigned: the product overflows, which is intended for a hash (and defined for unsigned).
      const unsigned hash = (static_cast<unsigned>(x) * 73856093U) ^ (static_cast<unsigned>(y) * 19349663U) ^
                            (static_cast<unsigned>(seed) * 83492791U);
      const int grain = noise > 0 ? static_cast<int>(hash % static_cast<unsigned>(2 * noise + 1)) - noise : 0;
      const int value = (film(x, y, y % 2 == 0 ? top_time : bottom_time) + grain) << (bits - 8);
      const auto at = static_cast<std::size_t>((y * kWidth + x) * image.sample_bytes);
      image.bytes[at] = static_cast<std::uint8_t>(value & 0xFF);
      if (image.sample_bytes == 2) image.bytes[at + 1] = static_cast<std::uint8_t>(value >> 8);
    }
  }
  return image;
}

void push(TelecineMeter& meter, const Image& image) {
  meter.push(image.bytes.data(), static_cast<std::ptrdiff_t>(kWidth * image.sample_bytes), kWidth, kHeight,
             image.sample_bytes, image.bits);
}

// 2:3: film images A B C D give (A A) (B B) (B C) (C D) (D D).
void telecined(TelecineMeter& meter, int cycles, int bits, int noise = 0) {
  constexpr std::array<std::array<int, 2>, 5> kPattern{{{0, 0}, {1, 1}, {1, 2}, {2, 3}, {3, 3}}};
  int seed = 0;
  for (int cycle = 0; cycle < cycles; ++cycle)
    for (const auto& [top, bottom] : kPattern)
      push(meter, interlaced(4 * cycle + top, 4 * cycle + bottom, bits, noise, ++seed));
}

}  // namespace

TEST_CASE("TelecineMeter: a 2:3 is recognized", "[media][telecine]") {
  TelecineMeter meter;
  telecined(meter, 20, 8);
  CHECK(meter.verdict() == TelecineMeter::Verdict::Telecine);
  CHECK(meter.repeats() >= meter.moving() / 3);
}

TEST_CASE("TelecineMeter: a 10-bit 2:3 too", "[media][telecine]") {
  TelecineMeter meter;
  telecined(meter, 20, 10);
  CHECK(meter.verdict() == TelecineMeter::Verdict::Telecine);
}

// After a real MPEG-2 encoder, a repeated field differs by 1 to 6 levels from its copy: the earlier absolute
// threshold (0.6) gave Native, and IVTC was off.
TEST_CASE("TelecineMeter: a 2:3 noisy as after MPEG-2 is recognized", "[media][telecine]") {
  for (const int noise : {2, 4, 6}) {
    CAPTURE(noise);
    TelecineMeter meter;
    telecined(meter, 20, 8, noise);
    CHECK(meter.verdict() == TelecineMeter::Verdict::Telecine);
  }
}

TEST_CASE("TelecineMeter: a noisy true 30i stays native", "[media][telecine]") {
  TelecineMeter meter;
  for (int frame = 0; frame < 100; ++frame)
    push(meter, interlaced(2 * frame, 2 * frame + 1, 8, 4, frame + 1));
  CHECK(meter.verdict() == TelecineMeter::Verdict::Native);
}

// Real 30i, two fields from two instants, which both move from one image to the next.
TEST_CASE("TelecineMeter: a true 30i is not telecine", "[media][telecine]") {
  TelecineMeter meter;
  for (int frame = 0; frame < 100; ++frame) push(meter, interlaced(2 * frame, 2 * frame + 1, 8));
  CHECK(meter.verdict() == TelecineMeter::Verdict::Native);
  CHECK(meter.repeats() == 0);
}

TEST_CASE("TelecineMeter: a still frame does not conclude", "[media][telecine]") {
  TelecineMeter meter;
  for (int frame = 0; frame < 100; ++frame) push(meter, interlaced(0, 0, 8));
  CHECK(meter.verdict() == TelecineMeter::Verdict::Unknown);
}

TEST_CASE("TelecineMeter: too few frames do not conclude", "[media][telecine]") {
  TelecineMeter meter;
  telecined(meter, 3, 8);
  CHECK(meter.verdict() == TelecineMeter::Verdict::Unknown);
}

// The measurement on a file: too short to conclude, it changes nothing, and reading starts again from the
// beginning.
TEST_CASE("measure_telecine: a short clip does not conclude and returns the demuxer to the start",
          "[media][telecine]") {
  auto opened =
      kirari::media::Demuxer::open(kirari::media::test::require_clip(kirari::media::test::seek_clip()));
  REQUIRE(opened.has_value());
  const kirari::media::TrackInfo video = *opened->track(0);
  CHECK_FALSE(kirari::media::measure_telecine(*opened, video).has_value());
  auto first = opened->read();
  REQUIRE(first.has_value());
  REQUIRE(first->has_value());
  CHECK((*first)->pts_us == 0);
}

TEST_CASE("measure_interlace: a stream without an index starts again from its first frame",
          "[media][telecine]") {
  auto opened = kirari::media::Demuxer::open(
      kirari::media::test::require_clip({.name = "interlaced.ts",
                                         .container = "mpegts",
                                         .codec = kirari::media::test::VideoCodec::Mpeg4,
                                         .frames = 48,
                                         .gop = 12,
                                         .b_frames = 2}));
  REQUIRE(opened.has_value());
  const kirari::media::TrackInfo video = *opened->track(0);
  std::ignore = kirari::media::measure_interlace(*opened, video);
  auto first = opened->read();
  REQUIRE(first.has_value());
  REQUIRE(first->has_value());
  CHECK((*first)->keyframe);
  CHECK((*first)->pts_us == 0);
}

// The measurement opens its decoder under the allowlist, like VideoDecoder::open. An interlaced track with a
// codec outside the list (rawvideo) does not open it: nothing is read or removed from the demuxer, whose
// audio remains.
TEST_CASE("measure_interlace: a decoder outside the allow list does not open", "[media][telecine]") {
  const kirari::media::test::ClipSpec spec{.name = "rawvideo-entrelace.mkv",
                                           .field_order = AV_FIELD_TT,
                                           .audio = {{.language = "jpn", .is_default = true}},
                                           .encoder = "rawvideo"};
  auto opened = kirari::media::Demuxer::open(kirari::media::test::require_clip(spec));
  REQUIRE(opened.has_value());
  const kirari::media::TrackInfo* video = nullptr;
  for (int index = 0; const kirari::media::TrackInfo* track = opened->track(index); ++index)
    if (track->kind == kirari::media::TrackKind::Video) video = track;
  REQUIRE(video != nullptr);
  REQUIRE(video->interlaced);
  const kirari::media::InterlaceMeasure measured = kirari::media::measure_interlace(*opened, *video);
  CHECK_FALSE(measured.telecine.has_value());
  CHECK_FALSE(measured.aligned.has_value());
  bool audio = false;
  for (int read = 0; read < 64 && !audio; ++read) {
    auto packet = opened->read();
    REQUIRE(packet.has_value());
    if (!*packet) break;
    audio = (*packet)->track != video->index;
  }
  CHECK(audio);
}

TEST_CASE("Demuxer: set_inverse_telecine corrects the assumed frame rate", "[media][telecine]") {
  auto opened =
      kirari::media::Demuxer::open(kirari::media::test::require_clip(kirari::media::test::seek_clip()));
  REQUIRE(opened.has_value());
  opened->set_inverse_telecine(0, true);
  CHECK(opened->track(0)->frame_rate.num == 24000);
  opened->set_inverse_telecine(0, false);
  CHECK(opened->track(0)->frame_rate.num == 30000);
  CHECK_FALSE(opened->track(0)->inverse_telecine);
}
