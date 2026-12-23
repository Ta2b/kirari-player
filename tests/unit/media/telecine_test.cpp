#include "media/telecine.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <spdlog/sinks/callback_sink.h>
#include <spdlog/sinks/null_sink.h>

#include "../../support/eventually.h"
#include "clips.h"
#include "core/log.h"
#include "media/demuxer.h"
#include "media/shot_probe.h"
#include "media/shot_timeline.h"
#include "media/video_decoder.h"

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
TEST_CASE("measure_interlace: a short clip does not conclude and returns the demuxer to the start",
          "[media][telecine]") {
  auto opened =
      kirari::media::Demuxer::open(kirari::media::test::require_clip(kirari::media::test::seek_clip()));
  REQUIRE(opened.has_value());
  const kirari::media::TrackInfo video = *opened->track(0);
  CHECK_FALSE(kirari::media::measure_interlace(*opened, video).telecine.has_value());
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
// The images a playback from from_us shows of an interlaced track, once its fields are measured: the instant
// each is shown at, the one that dates it among the shots, and its shot, told by its luma.
struct Seen {
  std::int64_t pts_us = 0;
  std::int64_t at_us = 0;
  int shot = 0;
};

std::vector<Seen> play(const std::filesystem::path& clip, const std::vector<int>& lumas,
                       std::int64_t from_us) {
  using namespace kirari::media;
  auto demuxer = Demuxer::open(clip);
  REQUIRE(demuxer.has_value());
  settle_fields(*demuxer, 0);
  auto decoder = VideoDecoder::open(*demuxer->track(0), {.attempts = {HwApi::Software}, .threads = 1});
  REQUIRE(decoder.has_value());
  // Only the film taken out of a telecine is shown at other instants than the file's.
  const bool telecined = demuxer->track(0)->telecined();
  REQUIRE(demuxer->seek(from_us, 0, SeekTarget::PreviousKeyframe).has_value());
  std::vector<Seen> seen;
  while (!decoder->drained()) {
    auto frame = decoder->receive();
    REQUIRE(frame.has_value());
    if (*frame) {
      REQUIRE(((*frame)->file_us != kirari::kNoPts) == telecined);
      const auto shot = measure_frame(**frame);
      REQUIRE(shot.has_value());
      const auto far = [&](int luma) {
        return std::abs(shot->mean * 219.0F + 16.0F - static_cast<float>(luma));
      };
      const auto nearest = std::ranges::min_element(lumas, {}, far);
      seen.push_back({.pts_us = (*frame)->pts_us,
                      .at_us = shot_us(**frame),
                      .shot = static_cast<int>(nearest - lumas.begin())});
      continue;
    }
    if (decoder->drained()) break;
    auto packet = demuxer->read();
    REQUIRE(packet.has_value());
    if (*packet)
      REQUIRE(decoder->send(**packet).has_value());
    else
      REQUIRE(decoder->send_end().has_value());
  }
  return seen;
}

// A video at 29.97 i/s, of five shots of 41 instants filmed.
kirari::media::test::ClipSpec interlaced_shots(const std::string& name, kirari::media::test::Fields fields,
                                               int frames) {
  return {.name = name,
          .width = 96,
          .height = 64,
          .frames = frames,
          .frame_rate = {30'000, 1'001},
          .gop = 3,  // keyframes at each of the five images of a cycle
          .shot_frames = 41,
          .shot_lumas = {40, 110, 180, 75, 145},
          .fields = fields};
}

// Playback finds the cuts the analysis saw, wherever it starts from: both take their own images out of the
// fields.
TEST_CASE("shots: the cuts of an interlaced video hold after a seek", "[media][telecine][shots]") {
  using kirari::media::test::Fields;
  kirari::media::test::ClipSpec spec;
  SECTION("a film at 23.976 in a 2:3 pulldown") {
    spec = interlaced_shots("telecined-shots.mkv", Fields::Telecined, 255);
  }
  // The inverse telecine then has several duplicates to choose from, and playback does not drop the same ones
  // as the analysis.
  SECTION("drawings held three images") {
    spec = interlaced_shots("telecined-held-shots.mkv", Fields::Telecined, 255);
    spec.drawing_instants = 3;
  }
  SECTION("filmed at 29.97 i/s") {
    spec = interlaced_shots("native-shots.mkv", Fields::Native, 100);
  }
  const std::filesystem::path clip = kirari::media::test::require_clip(spec);
  std::vector<std::vector<Seen>> played;
  for (std::int64_t from_us = 0; from_us <= 500'000; from_us += 100'000)
    played.push_back(play(clip, spec.shot_lumas, from_us));
  int cuts = 0;
  int missed = 0;
  int invented = 0;
  for (std::int64_t from_us = 0; from_us <= 500'000; from_us += 100'000) {
    CAPTURE(from_us);
    const auto shots = std::make_shared<kirari::media::ShotTimeline>();
    {
      const auto probe = kirari::media::ShotProbe::start(clip, shots, from_us, {.pace = 0.0});
      REQUIRE(kirari::test::eventually([&] { return probe->finished(); }, std::chrono::seconds(60)));
      REQUIRE_FALSE(probe->failure());
    }
    for (const std::vector<Seen>& seen : played) {
      for (std::size_t i = 1; i < seen.size(); ++i) {
        const auto before = shots->at(seen[i - 1].at_us);
        const auto after = shots->at(seen[i].at_us);
        if (!before || !after) continue;
        const bool cut = seen[i].shot != seen[i - 1].shot;
        const bool known = before->serial != after->serial;
        if (known && !after->cut_before) continue;  // where the pass that fills the start ends
        cuts += cut ? 1 : 0;
        missed += cut && !known ? 1 : 0;
        invented += known && !cut ? 1 : 0;
      }
    }
  }
  CHECK(cuts == 6 * 6 * 4);
  CHECK(missed == 0);
  CHECK(invented == 0);
}

// The flash limiter reads its gains with the same instants: whatever duplicates playback keeps of a drawing,
// they are dimmed.
TEST_CASE("shots: a telecined strobe is dimmed wherever playback starts", "[media][telecine][shots]") {
  using kirari::media::test::Fields;
  kirari::media::test::ClipSpec spec = interlaced_shots("telecined-strobe.mkv", Fields::Telecined, 150);
  spec.shot_frames = 3;  // eight changes of light per second
  spec.shot_lumas = {16, 235};
  spec.drawing_instants = 3;
  const std::filesystem::path clip = kirari::media::test::require_clip(spec);
  const auto shots = std::make_shared<kirari::media::ShotTimeline>();
  const auto probe = kirari::media::ShotProbe::start(clip, shots, 0, {.pace = 0.0});
  REQUIRE(kirari::test::eventually([&] { return probe->finished(); }, std::chrono::seconds(60)));
  REQUIRE_FALSE(probe->failure());
  const std::vector<kirari::media::FlashDim> dims = shots->dims();
  REQUIRE(dims.size() > 24);
  for (std::int64_t from_us = 0; from_us <= 500'000; from_us += 100'000) {
    CAPTURE(from_us);
    for (const Seen& image : play(clip, spec.shot_lumas, from_us)) {
      CAPTURE(image.at_us, image.pts_us);
      CHECK(shots->dim_at(image.at_us));
    }
  }
}

// fieldmatch reads 8 bits: what a deeper source loses is said, and only then.
TEST_CASE("telecine: a source reduced to 8 bits is written in the log", "[media][telecine]") {
  using kirari::media::test::Fields;
  const bool deep = GENERATE(false, true);
  CAPTURE(deep);
  kirari::media::test::ClipSpec spec =
      interlaced_shots(deep ? "telecined-ten-bits.mkv" : "telecined-eight-bits.mkv", Fields::Telecined, 60);
  if (deep) spec.pixel_format = AV_PIX_FMT_YUV420P10LE;
  const std::filesystem::path clip = kirari::media::test::require_clip(spec);
  std::vector<std::string> lines;
  kirari::install_log_sinks(
      {std::make_shared<spdlog::sinks::callback_sink_mt>([&](const spdlog::details::log_msg& msg) {
        lines.emplace_back(msg.payload.begin(), msg.payload.end());
      })},
      spdlog::level::info);
  const std::vector<Seen> seen = play(clip, spec.shot_lumas, 0);
  kirari::install_log_sinks({std::make_shared<spdlog::sinks::null_sink_mt>()}, spdlog::level::info);
  CHECK(seen.size() == 48);  // four fifths of the clip
  const auto said = std::ranges::count_if(
      lines, [](const std::string& line) { return line.contains("matched in 8 bits, yuv420p10le"); });
  CHECK(said == (deep ? 1 : 0));
}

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
