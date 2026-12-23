// The film of an NTSC DVD, played from the file to the images: soft telecine (fields repeated by a flag),
// hard telecine, true interlaced video, and files that go from one to the other. Each image of the film must
// come out once, whole, in order and at an even pace, from the start as after a seek.
#include "media/pulldown.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <initializer_list>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "clips.h"
#include "media/demuxer.h"
#include "media/telecine.h"
#include "media/video_decoder.h"

using namespace kirari::media;
using kirari::media::test::CodedPicture;
using kirari::media::test::kSquareSlot;
using kirari::media::test::kSquareSlots;
using kirari::media::test::VideoCodec;

namespace {

constexpr double kFieldUs = 1'001'000.0 / 60.0;
constexpr double kFilmUs = 2.5 * kFieldUs;
constexpr double kVideoUs = 2.0 * kFieldUs;

// The pictures of an NTSC stream, passage after passage. The square advances by one slot per film image, or
// per field of a true video.
class Reel {
 public:
  // Whole images, one in two with a repeated field.
  Reel& soft(int images) {
    for (int i = 0; i < images; ++i) {
      const bool repeat = repeat_next_;
      pictures_.push_back({.top = instant_,
                           .bottom = instant_,
                           .progressive = true,
                           .top_first = top_first_,
                           .repeat_first = repeat});
      if (repeat) top_first_ = !top_first_;
      repeat_next_ = !repeat_next_;
      ++instant_;
    }
    return *this;
  }
  // The same film, its fields coded two by two; `images` a multiple of four. flagged: the encoder says which
  // pictures hold a single film image.
  Reel& hard(int images, bool flagged = false) {
    std::vector<int> fields;
    for (int i = 0; i < images; ++i) fields.insert(fields.end(), i % 2 == 0 ? 2 : 3, instant_++);
    for (std::size_t f = 0; f + 1 < fields.size(); f += 2) pair(fields[f], fields[f + 1], flagged);
    return *this;
  }
  // Two instants per picture.
  Reel& video(int pictures) {
    for (int i = 0; i < pictures; ++i, instant_ += 2) pair(instant_, instant_ + 1, false);
    return *this;
  }
  const std::vector<CodedPicture>& pictures() const { return pictures_; }

 private:
  void pair(int first, int second, bool flagged) {
    pictures_.push_back({.top = top_first_ ? first : second,
                         .bottom = top_first_ ? second : first,
                         .progressive = flagged && first == second,
                         .top_first = top_first_});
  }

  std::vector<CodedPicture> pictures_;
  int instant_ = 0;
  bool top_first_ = true;
  bool repeat_next_ = true;
};

std::filesystem::path dvd(const std::string& name, const std::string& container, const Reel& reel,
                          int b_frames = 2) {
  return kirari::media::test::require_clip({.name = name,
                                            .container = container,
                                            .codec = VideoCodec::Mpeg2,
                                            .width = 320,
                                            .height = 96,
                                            .frame_rate = {30'000, 1'001},
                                            .gop = 12,
                                            .b_frames = b_frames,
                                            .pictures = reel.pictures()});
}

// An image shown: when, and where its square is on the lines of each field.
struct Shown {
  std::int64_t pts_us = 0;
  std::int64_t duration_us = 0;
  int top = 0;
  int bottom = 0;
};

int slot(const kirari::DecodedFrame& frame, int y) {
  const auto luma = frame.data->host_plane(0);
  for (int x = 0; x < frame.width; ++x)
    if (std::to_integer<int>(
            luma[static_cast<std::size_t>(y) * frame.data->host_stride(0) + static_cast<std::size_t>(x)]) >
        130)
      return (x + kSquareSlot / 2) / kSquareSlot;
  return -1;
}

// What playback shows from the start of the file, or from an exact seek to from_us; the rate of its track.
struct Playback {
  Rational rate;
  std::vector<Shown> images;
};

Playback play(const std::filesystem::path& clip, std::int64_t from_us = 0) {
  auto demuxer = Demuxer::open(clip);
  REQUIRE(demuxer.has_value());
  settle_fields(*demuxer, 0);
  Playback played{.rate = demuxer->track(0)->frame_rate, .images = {}};
  auto decoder = VideoDecoder::open(*demuxer->track(0), {.attempts = {HwApi::Software}, .threads = 1});
  REQUIRE(decoder.has_value());
  if (from_us > 0) {
    REQUIRE(demuxer->seek(from_us, 0, SeekTarget::PreviousKeyframe).has_value());
    decoder->skip_before(from_us);
  }
  while (!decoder->drained()) {
    auto frame = decoder->receive();
    REQUIRE(frame.has_value());
    if (*frame) {
      const kirari::DecodedFrame& image = **frame;
      if (played.images.empty() && image.pts_us + image.duration_us <= from_us) continue;
      decoder->skip_before(std::nullopt);
      played.images.push_back({.pts_us = image.pts_us,
                               .duration_us = image.duration_us,
                               .top = slot(image, 40),
                               .bottom = slot(image, 41)});
      continue;
    }
    if (decoder->drained()) break;
    auto packet = demuxer->read();
    REQUIRE(packet.has_value());
    REQUIRE((*packet ? decoder->send(**packet) : decoder->send_end()).has_value());
  }
  return played;
}

// How far apart two readings of the same film may show the same image: hard telecine only knows an image to a
// field or two, and starts counting where it is read from.
constexpr double kRestartUs = 1.6 * kFieldUs;

bool within(double value, double wanted, double margin) {
  return std::abs(value - wanted) <= margin;
}

double gap_us(const std::vector<Shown>& images, std::size_t i) {
  return static_cast<double>(images[i].pts_us - images[i - 1].pts_us);
}

// Images [first, last): whole, each one slot after the previous one, `pace_us` apart.
void check_even(const std::vector<Shown>& images, std::size_t first, std::size_t last, int slots,
                double pace_us, double margin_us = 1'100.0) {
  REQUIRE(images.size() >= last);
  for (std::size_t i = first; i < last; ++i) {
    CAPTURE(i, images[i].pts_us, images[i].top, images[i].bottom);
    CHECK(images[i].top == images[i].bottom);
    if (i == first) continue;
    CHECK((images[i].top - images[i - 1].top + kSquareSlots) % kSquareSlots == slots);
    CHECK(within(gap_us(images, i), pace_us, margin_us));
  }
}

// An exact seek of a clip that is film from end to end shows the images continuous playback shows from there:
// the same ones, none lost, none twice. The end of the file, short of a cycle, may repeat one.
void check_seeks(const std::filesystem::path& clip, const std::vector<Shown>& whole, double restart_us) {
  constexpr std::size_t kLastCycle = 5;
  for (std::int64_t target_us = 150'000; target_us < whole[whole.size() - 12].pts_us; target_us += 367'000) {
    CAPTURE(target_us);
    const std::vector<Shown> images = play(clip, target_us).images;
    REQUIRE(images.size() > kLastCycle);
    const Shown& first = images.front();
    CHECK(first.pts_us <= target_us);
    CHECK(first.pts_us + first.duration_us > target_us);
    const auto same = std::ranges::find_if(whole, [&](const Shown& image) {
      return image.top == first.top &&
             within(static_cast<double>(image.pts_us - first.pts_us), 0.0, restart_us);
    });
    REQUIRE(same != whole.end());
    const auto from = static_cast<std::size_t>(same - whole.begin());
    CHECK(whole.size() - from <= images.size());
    CHECK(images.size() <= whole.size() - from + 1);
    for (std::size_t i = 0; i + kLastCycle < images.size(); ++i) {
      CAPTURE(i, images[i].pts_us);
      CHECK(images[i].top == whole[from + i].top);
      CHECK(images[i].bottom == whole[from + i].bottom);
      CHECK(within(static_cast<double>(images[i].pts_us - whole[from + i].pts_us), 0.0, restart_us));
    }
  }
}

}  // namespace

TEST_CASE("soft telecine: the film frames come out evenly at 23.976", "[media][pulldown]") {
  const std::vector<std::pair<std::string, std::string>> files = {
      {"soft.vob", "vob"}, {"soft.ts", "mpegts"}, {"soft.mkv", "matroska"}};
  for (const auto& [name, container] : files) {
    CAPTURE(name);
    const std::filesystem::path clip = dvd(name, container, Reel().soft(96));
    const Playback played = play(clip);
    CHECK(played.rate == Rational{24'000, 1'001});
    REQUIRE(played.images.size() == 96);
    check_even(played.images, 0, 96, 1, kFilmUs);
    for (std::size_t i = 0; i + 1 < played.images.size(); ++i)
      CHECK(within(static_cast<double>(played.images[i].duration_us), kFilmUs, 1'100.0));
    check_seeks(clip, played.images, 1.0);  // the same instants wherever playback starts from
  }
}

TEST_CASE("a film between hard and soft telecine keeps every frame, played through or after a seek",
          "[media][pulldown]") {
  struct Case {
    std::string name;
    Reel reel;
    std::size_t images;
  };
  const Case c = GENERATE(
      Case{"hard-soft.vob", Reel().hard(120).soft(120), 240},
      Case{"soft-hard.vob", Reel().soft(121).hard(120), 241},
      Case{"soft-hard-soft.mkv", Reel().soft(81).hard(80).soft(80), 241},
      Case{"short-passages.vob", Reel().soft(81).hard(12).soft(9).hard(4).soft(31).hard(24).soft(50), 211});
  CAPTURE(c.name);
  const std::filesystem::path clip = dvd(c.name, c.name.ends_with("mkv") ? "matroska" : "vob", c.reel);
  const Playback played = play(clip);
  CHECK(played.rate == Rational{24'000, 1'001});
  REQUIRE(played.images.size() == c.images);
  check_even(played.images, 0, c.images - 5, 1, kFilmUs, 9'000.0);
  check_seeks(clip, played.images, kRestartUs);
}

TEST_CASE("true video inside a soft telecine loses no frame", "[media][pulldown]") {
  const Playback played = play(dvd("soft-video.vob", "vob", Reel().soft(121).video(120)));
  REQUIRE(played.images.size() == 121 + 120);
  check_even(played.images, 0, 121, 1, kFilmUs);
  check_even(played.images, 121, 241, 2, kVideoUs);
}

TEST_CASE("true video between two passages of film: each at its own rate", "[media][pulldown]") {
  const Playback played =
      play(dvd("film-video-film.vob", "vob", Reel().soft(121).hard(80).video(120).soft(60)));
  REQUIRE(played.images.size() >= 121 + 80 + 120 + 60);
  CHECK(played.images.size() <= 121 + 80 + 120 + 60 + 2);  // a cycle cut by the end of its passage
  check_even(played.images, 0, 121 + 75, 1, kFilmUs, 9'000.0);
  const std::size_t video = played.images.size() - 60 - 118;
  check_even(played.images, video, video + 115, 2, kVideoUs);
}

TEST_CASE("true interlaced video stays at 29.97, from end to end", "[media][pulldown]") {
  const Playback played = play(dvd("video.vob", "vob", Reel().video(120)));
  CHECK(played.rate == Rational{30'000, 1'001});
  REQUIRE(played.images.size() == 120);
  check_even(played.images, 0, 120, 2, kVideoUs);
}

// The encoder says which pictures of a hard telecine hold a single film image: the first one alone makes the
// container announce a progressive track.
TEST_CASE("hard telecine announced progressive is measured on its pictures", "[media][pulldown]") {
  const std::filesystem::path clip = dvd("hard-flagged.vob", "vob", Reel().hard(120, true));
  const Playback played = play(clip);
  CHECK(played.rate == Rational{24'000, 1'001});
  REQUIRE(played.images.size() >= 120);
  check_even(played.images, 2, 115, 1, kFilmUs);
}

// --- The clock alone ---

namespace {

// The instants PulldownClock gives `pictures`, each at its instant in microseconds, repeated field or not.
std::vector<std::int64_t> timed(const TrackInfo& track,
                                const std::vector<std::pair<std::int64_t, bool>>& pictures) {
  PulldownClock clock(track);
  std::vector<std::int64_t> shown;
  for (const auto& [at_us, repeats] : pictures) {
    FramePtr frame(av_frame_alloc());
    frame->best_effort_timestamp = at_us;
    frame->repeat_pict = repeats ? 1 : 0;
    clock.time(*frame);
    shown.push_back(frame->best_effort_timestamp);
  }
  return shown;
}

TrackInfo at_rate(Rational rate) {
  TrackInfo track;
  track.frame_rate = rate;
  return track;
}

}  // namespace

// The headers of thirty pictures in a row, as FFmpeg's parsers read them.
TEST_CASE("the picture headers of each codec tell soft telecine from video", "[media][pulldown]") {
  struct Header {
    bool two_fields;
    int extra_fields;
  };
  const auto read = [](std::initializer_list<Header> cycle) {
    PulldownFlags flags;
    for (int i = 0; i < 60; ++i) {
      const Header& header = std::data(cycle)[static_cast<std::size_t>(i) % cycle.size()];
      flags.add(header.two_fields, header.extra_fields);
    }
    return flags;
  };
  // MPEG-2: whole images, a field repeated one time in two.
  const PulldownFlags mpeg2 = read({{false, 2}, {false, 1}});
  CHECK(mpeg2.soft_telecine());
  CHECK_FALSE(mpeg2.has_interlaced());
  // H.264: the same film, its images said by the order of their fields.
  CHECK(read({{true, 2}, {true, 1}}).soft_telecine());
  // Video of two fields per picture, and whole images without a repeated field.
  const PulldownFlags video = read({{true, 1}});
  CHECK_FALSE(video.soft_telecine());
  CHECK(video.has_interlaced());
  CHECK_FALSE(read({{false, 1}}).soft_telecine());
}

TEST_CASE("PulldownClock: instants that follow the fields become even", "[media][pulldown]") {
  const std::vector<std::pair<std::int64_t, bool>> fields = {
      {0, true}, {50'050, false}, {83'417, true}, {133'467, false}};
  const std::vector<std::int64_t> even = {8'342, 50'050, 91'759, 133'467};
  CHECK(timed(at_rate({30'000, 1'001}), fields) == even);
}

TEST_CASE("PulldownClock: instants already even, and other rates, stay as they are", "[media][pulldown]") {
  const std::vector<std::pair<std::int64_t, bool>> film = {
      {0, true}, {41'708, false}, {83'417, true}, {125'125, false}};
  CHECK(timed(at_rate({24'000, 1'001}), film) == std::vector<std::int64_t>{0, 41'708, 83'417, 125'125});
  // 25 fps film on a PAL disc, a repeated field here and there.
  const std::vector<std::pair<std::int64_t, bool>> pal = {{0, true}, {60'000, false}, {100'000, true}};
  CHECK(timed(at_rate({25, 1}), pal) == std::vector<std::int64_t>{0, 60'000, 100'000});
}
