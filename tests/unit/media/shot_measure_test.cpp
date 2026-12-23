// The shot pre-analysis beyond cutting: the measurement of a decoded image (formats, matrices, ranges,
// transfers), the analysis's jump and pace decisions, the timeline that keeps a neighbor's uncovered part,
// the flash limiter on a PQ source, and the per-variant cache.
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <thread>
#include <utility>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

extern "C" {
#include <libavutil/frame.h>
#include <libavutil/pixdesc.h>
}

#include "../../support/eventually.h"
#include "../../support/machine_lag.h"
#include "../../support/scratch_dir.h"
#include "clips.h"
#include "kernels/ref/transfer.h"
#include "media/frame_data.h"
#include "media/shot_cache.h"
#include "media/shot_cutter.h"
#include "media/shot_probe.h"
#include "media/shot_probe_steps.h"
#include "media/shot_timeline.h"

using namespace kirari::media;
using Catch::Approx;

namespace {

// The Y'CbCr codes of an R'G'B' color (0 to 1) in a matrix and a range, at `bits` bits.
struct Codes {
  int y = 0, cb = 0, cr = 0;
};
Codes codes_of(std::array<double, 3> rgb, double kr, double kb, bool full, int bits) {
  const double y = (kr * rgb[0]) + ((1.0 - kr - kb) * rgb[1]) + (kb * rgb[2]);
  const double cb = (rgb[2] - y) / (2.0 * (1.0 - kb));
  const double cr = (rgb[0] - y) / (2.0 * (1.0 - kr));
  const double scale = std::ldexp(1.0, bits - 8);
  const double y_off = full ? 0.0 : 16.0;
  const double y_range = full ? 255.0 : 219.0;
  const double c_range = full ? 255.0 : 224.0;
  return {.y = static_cast<int>(std::lround((y_off + (y * y_range)) * scale)),
          .cb = static_cast<int>(std::lround((128.0 + (cb * c_range)) * scale)),
          .cr = static_cast<int>(std::lround((128.0 + (cr * c_range)) * scale))};
}

// A uniform 256 × 144 host image in planar format `format` (8 to 16 bits), or NV12.
FramePtr uniform(AVPixelFormat format, int bits, Codes c) {
  FramePtr f(av_frame_alloc());
  f->width = 256;
  f->height = 144;
  f->format = format;
  REQUIRE(av_frame_get_buffer(f.get(), 0) == 0);
  const AVPixFmtDescriptor* desc = av_pix_fmt_desc_get(format);
  const bool nv12 = format == AV_PIX_FMT_NV12;
  for (int plane = 0; plane < (nv12 ? 2 : 3); ++plane) {
    const int w = plane == 0 ? 256 : AV_CEIL_RSHIFT(256, desc->log2_chroma_w);
    const int h = plane == 0 ? 144 : AV_CEIL_RSHIFT(144, desc->log2_chroma_h);
    const int value = plane == 0 ? c.y : plane == 1 ? c.cb : c.cr;
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {
        std::uint8_t* row = f->data[plane] + (static_cast<std::ptrdiff_t>(y) * f->linesize[plane]);
        if (nv12 && plane == 1) {
          row[2 * x] = static_cast<std::uint8_t>(c.cb);
          row[(2 * x) + 1] = static_cast<std::uint8_t>(c.cr);
        } else if (bits > 8) {
          reinterpret_cast<std::uint16_t*>(row)[x] = static_cast<std::uint16_t>(value);
        } else {
          row[x] = static_cast<std::uint8_t>(value);
        }
      }
  }
  return f;
}

ShotFrame measured(AVPixelFormat format, int bits, Codes c, kirari::ColorInfo color, bool full_host = false) {
  auto decoded = to_decoded_frame(uniform(format, bits, c), 0, 40'000, {}, full_host);
  REQUIRE(decoded);
  decoded->color = color;
  auto frame = measure_frame(*decoded);
  REQUIRE(frame);
  return *frame;
}

}  // namespace

// The host measurement and the GPU kernel share a contract; each format the analysis reads (NV12, 4:2:0 8 and
// 10 bits, P016 from a 12-bit source, 4:4:4 16 bits) returns the same gray.
TEST_CASE("shots: each decoded format measures the same gray", "[media][shots]") {
  struct Case {
    AVPixelFormat format;
    int bits;
    bool full_host;
    kirari::PixelFormat expected;
  };
  const Case c = GENERATE(Case{AV_PIX_FMT_NV12, 8, false, kirari::PixelFormat::Nv12},
                          Case{AV_PIX_FMT_YUV420P, 8, false, kirari::PixelFormat::Yuv420p},
                          Case{AV_PIX_FMT_YUV420P10LE, 10, false, kirari::PixelFormat::Yuv420p10},
                          Case{AV_PIX_FMT_YUV420P12LE, 12, true, kirari::PixelFormat::P016},
                          Case{AV_PIX_FMT_YUV444P16LE, 16, true, kirari::PixelFormat::Yuv444p16});
  CAPTURE(av_get_pix_fmt_name(c.format));
  auto decoded =
      to_decoded_frame(uniform(c.format, c.bits, codes_of({0.5, 0.5, 0.5}, 0.2126, 0.0722, false, c.bits)), 0,
                       40'000, {}, c.full_host);
  REQUIRE(decoded);
  CHECK(decoded->format == c.expected);
  const ShotFrame f =
      measured(c.format, c.bits, codes_of({0.5, 0.5, 0.5}, 0.2126, 0.0722, false, c.bits), {}, c.full_host);
  CHECK(f.mean == Approx(0.5).margin(0.01));
  CHECK(f.chroma < 0.01F);
  // 0.5 in gamma 2.4 at a white of 203 cd/m².
  CHECK(f.light.apl_nits == Approx(203.0 * std::pow(0.5, 2.4)).epsilon(0.03));
}

// The source's matrix and range are followed: a pure red stays a pure red.
TEST_CASE("shots: the measurement follows the source's matrix and range", "[media][shots]") {
  struct Case {
    kirari::ColorMatrix matrix;
    double kr, kb;
    bool full;
  };
  const Case c = GENERATE(Case{kirari::ColorMatrix::Bt601, 0.299, 0.114, false},
                          Case{kirari::ColorMatrix::Bt709, 0.2126, 0.0722, false},
                          Case{kirari::ColorMatrix::Bt2020Ncl, 0.2627, 0.0593, false},
                          Case{kirari::ColorMatrix::Bt709, 0.2126, 0.0722, true});
  CAPTURE(static_cast<int>(c.matrix), c.full);
  const kirari::ColorInfo color{.matrix = c.matrix,
                                .range = c.full ? kirari::ColorRange::Full : kirari::ColorRange::Limited};
  const ShotFrame red =
      measured(AV_PIX_FMT_YUV420P10LE, 10, codes_of({1.0, 0.0, 0.0}, c.kr, c.kb, c.full, 10), color);
  CHECK(red.chroma == Approx(1.0).margin(0.02));  // max − min of the channels: 1 for a pure red
  CHECK(red.blue < 0.02F);
  const ShotFrame gray =
      measured(AV_PIX_FMT_YUV420P10LE, 10, codes_of({0.5, 0.5, 0.5}, c.kr, c.kb, c.full, 10), color);
  CHECK(gray.mean == Approx(0.5).margin(0.01));
}

// A PQ source is measured in ST 2084, not in gamma.
TEST_CASE("shots: a PQ source is measured in ST 2084", "[media][shots]") {
  const kirari::ColorInfo pq{.matrix = kirari::ColorMatrix::Bt2020Ncl, .transfer = kirari::Transfer::Pq};
  const ShotFrame f =
      measured(AV_PIX_FMT_YUV420P10LE, 10, codes_of({0.5, 0.5, 0.5}, 0.2627, 0.0593, false, 10), pq);
  CHECK(f.transfer == kirari::kernels::FrameTransfer::Pq);
  CHECK(f.light.apl_nits == Approx(kirari::kernels::ref::pq_eotf(0.5F)).epsilon(0.03));
}

// The flash limiter reads the zones of a PQ source through ST 2084. In gamma 2.4, a bright zone of PQ 0.58
// against the rest at 0.38 (201.7 and 26.0 true cd/m²) gave 134 and 48.6.
TEST_CASE("shots: the zones of a PQ source keep their real spread (C42-04)", "[media][shots]") {
  ShotFrame frame;
  frame.transfer = kirari::kernels::FrameTransfer::Pq;
  frame.grid.fill(0.38F);
  frame.grid.at(0) = frame.grid.at(1) = frame.grid.at(4) = frame.grid.at(5) = 0.58F;  // a bright quarter
  const float bright = kirari::kernels::ref::pq_eotf(0.58F);
  const float dark = kirari::kernels::ref::pq_eotf(0.38F);
  frame.screen_nits = (bright + (3.0F * dark)) / 4.0F;
  const auto zones = zone_nits_of(frame);
  CHECK(zones.at(0) == Approx(bright).epsilon(0.01));
  CHECK(zones.at(15) == Approx(dark).epsilon(0.01));
  // An SDR source takes IRIS's sRGB curve, like the pre-analysis cells (media/flash_cells.h).
  frame.transfer = kirari::kernels::FrameTransfer::Sdr;
  const auto sdr = zone_nits_of(frame);
  CHECK(
      sdr.at(0) / sdr.at(15) ==
      Approx(kirari::kernels::ref::srgb_eotf(0.58F) / kirari::kernels::ref::srgb_eotf(0.38F)).epsilon(0.01));
}

// A whole shot that only covers part of a known neighbor leaves it the rest.
TEST_CASE("shots: a whole shot does not make a hole in its neighbour (C42-03)", "[media][shots]") {
  ShotTimeline timeline;
  timeline.add(Shot{.start_us = 0, .end_us = 90'000'000});
  timeline.add(Shot{.start_us = 100'000'000, .end_us = 200'000'000, .cut_before = false});
  timeline.add(Shot{.start_us = 90'000'000, .end_us = 150'000'000});
  REQUIRE(timeline.at(170'000'000));
  CHECK(timeline.at(170'000'000)->start_us == 150'000'000);
  CHECK_FALSE(timeline.at(170'000'000)->cut_before);
  CHECK(timeline.end_us() == 200'000'000);
  CHECK(timeline.first_gap_us() == 200'000'000);
  // A whole shot in the middle of a longer neighbor: both ends remain.
  ShotTimeline middle;
  middle.add(Shot{.start_us = 0, .end_us = 100'000'000});
  middle.add(Shot{.start_us = 40'000'000, .end_us = 60'000'000});
  CHECK(middle.size() == 3);
  CHECK(middle.at(20'000'000)->end_us == 40'000'000);
  CHECK(middle.at(80'000'000)->start_us == 60'000'000);
  CHECK(middle.at(80'000'000)->serial != middle.at(20'000'000)->serial);
  CHECK(middle.first_gap_us() == 100'000'000);
}

// A flash sequence that grows longer does not change the shots' version, and the shots are shared as long as
// they do not change.
TEST_CASE("shots: flashes do not make the shots be copied again (C42-09)", "[media][shots]") {
  ShotTimeline timeline;
  timeline.add(Shot{.start_us = 0, .end_us = 1'000'000});
  const auto shots = timeline.shots_version();
  const auto all = timeline.version();
  const auto snapshot = timeline.shots_snapshot();
  timeline.add_flash({.from_us = 100'000, .until_us = 200'000});
  timeline.add_flash({.from_us = 100'000, .until_us = 300'000});
  CHECK(timeline.version() != all);
  CHECK(timeline.shots_version() == shots);
  CHECK(timeline.shots_snapshot() == snapshot);
  timeline.add(Shot{.start_us = 1'000'000, .end_us = 2'000'000});
  CHECK(timeline.shots_version() != shots);
  REQUIRE(timeline.shots_snapshot()->size() == 2);
  CHECK(snapshot->size() == 1);  // the old snapshot does not move under its reader
}

// A keyframe on a flash opens a known zone as one on a cut does: the images after it tell the two apart.
TEST_CASE("shots: a known zone is skipped once the jump at its entrance is judged", "[media][shots]") {
  constexpr std::int64_t kSkip = 5'000'000;
  constexpr std::int64_t kImage = 41'667;
  ShotTimeline timeline;
  timeline.add(Shot{.start_us = 10'000'000, .end_us = 60'000'000, .cut_before = false});
  KnownZones zones(kSkip);
  CHECK_FALSE(zones.skip_to(timeline, 9'900'000, std::nullopt));
  CHECK_FALSE(zones.skip_to(timeline, 10'000'000, 10'000'000));
  CHECK_FALSE(zones.skip_to(timeline, 10'000'000 + kImage, 10'000'000));
  // Judged; another jump after the entrance is in the known part.
  CHECK(zones.skip_to(timeline, 10'000'000 + (2 * kImage), 10'000'000 + (2 * kImage)) == 60'000'000);
  // The keyframe before the end of the zone brings the analysis back in it: not skipped again.
  CHECK_FALSE(zones.skip_to(timeline, 50'000'000, std::nullopt));
  zones.reset();
  CHECK(zones.skip_to(timeline, 50'000'000, std::nullopt) == 60'000'000);
  // Shorter than the skip: read again.
  zones.reset();
  CHECK_FALSE(zones.skip_to(timeline, 56'000'000, std::nullopt));
}

// Where the analysis starts again after a playback jump.
TEST_CASE("shots: the start of an analysis after a jump", "[media][shots]") {
  constexpr std::int64_t kSkip = 5'000'000;
  ShotTimeline timeline;
  timeline.add(Shot{.start_us = 0, .end_us = 60'000'000});
  timeline.add(Shot{.start_us = 60'000'000, .end_us = 120'000'000});
  // An unknown target: the analysis starts from it.
  CHECK(restart_for_seek(timeline, 200'000'000, 120'000'000, 120'000'000, 600'000'000, kSkip) == 200'000'000);
  // A known target ahead of the analysis: it starts from the end of the known zone.
  CHECK(restart_for_seek(timeline, 30'000'000, 10'000'000, 10'000'000, 600'000'000, kSkip) == 120'000'000);
  // A known target behind the analysis: it continues.
  CHECK_FALSE(restart_for_seek(timeline, 30'000'000, 125'000'000, 125'000'000, 600'000'000, kSkip));
  // Known up to the end of the file: nothing.
  CHECK_FALSE(restart_for_seek(timeline, 30'000'000, 10'000'000, 10'000'000, 120'200'000, kSkip));
  // Within skip_known_us of the known end: the analysis starts from the target.
  CHECK(restart_for_seek(timeline, 117'000'000, 10'000'000, 10'000'000, 600'000'000, kSkip) == 117'000'000);
  // A second known zone, further on, where the analysis is: a jump into the first one makes it come back to
  // fill the gap between the two, which playback will cross.
  timeline.add(Shot{.start_us = 200'000'000, .end_us = 260'000'000});
  CHECK(restart_for_seek(timeline, 30'000'000, 260'000'000, 260'000'000, 600'000'000, kSkip) == 120'000'000);
}

// The shot under the playhead is only added at its end: a target inside the running pass is measured already,
// a restart there would cut the shot at an arbitrary place (F29-01).
TEST_CASE("shots: a target inside the running pass does not restart it (F29-01)", "[media][shots]") {
  constexpr std::int64_t kSkip = 5'000'000;
  const ShotTimeline timeline;  // the running shot is not published yet
  CHECK_FALSE(restart_for_seek(timeline, 12'000'000, 10'000'000, 20'000'000, 600'000'000, kSkip));
  // Before the pass or beyond its frontier: from the target.
  CHECK(restart_for_seek(timeline, 5'000'000, 10'000'000, 20'000'000, 600'000'000, kSkip) == 5'000'000);
  CHECK(restart_for_seek(timeline, 30'000'000, 10'000'000, 20'000'000, 600'000'000, kSkip) == 30'000'000);
}

// A pass starts from the keyframe before its target: until it reaches it, its frontier is behind. Playback,
// which goes on or waits there, does not restart it.
TEST_CASE("shots: a pass on its way to its target is not restarted", "[media][shots]") {
  constexpr std::int64_t kSkip = 5'000'000;
  const ShotTimeline timeline;
  CHECK_FALSE(restart_for_seek(timeline, 19'000'000, 19'000'000, 3'000'000, 600'000'000, kSkip));  // paused
  CHECK_FALSE(restart_for_seek(timeline, 27'000'000, 19'000'000, 3'000'000, 600'000'000, kSkip));  // playing
  // Another jump: before the target, or far beyond it, where the pass would not help soon.
  CHECK(restart_for_seek(timeline, 18'000'000, 19'000'000, 3'000'000, 600'000'000, kSkip) == 18'000'000);
  CHECK(restart_for_seek(timeline, 300'000'000, 19'000'000, 3'000'000, 600'000'000, kSkip) == 300'000'000);
}

// The player asks for the frame of a pause again and again while no shot covers it (chain_shots.cpp).
TEST_CASE("shots: an analysis far behind its target gets there although it is asked again",
          "[media][shots]") {
  constexpr std::int64_t kPausedUs = 19'000'000;
  const std::filesystem::path clip = test::require_clip(test::ClipSpec{
      .name = "shots-one-keyframe.mkv",
      .width = 160,
      .height = 90,
      .frames = 20 * 24,
      .frame_rate = {24, 1},
      .gop = 20 * 24,
      .shot_frames = 20 * 24,
      .shot_lumas = {110},
  });
  const auto timeline = std::make_shared<ShotTimeline>();
  const auto probe = ShotProbe::start(clip, timeline, kPausedUs, ShotProbeOptions{.pace = 0.0});
  CHECK(kirari::test::eventually(
      [&] {
        probe->seek(kPausedUs);
        return probe->finished();
      },
      std::chrono::seconds(20)));
  CHECK_FALSE(probe->failure());
  CHECK(timeline->at(kPausedUs));
}

// At full speed up to the free lead, then at the requested pace; likewise behind playback.
TEST_CASE("shots: the pace of the analysis beyond its free lead (C42-01)", "[media][shots]") {
  ProbePace pace(4.0, 20'000'000);
  // Short lead: never a wait, even 100 s of video decoded in one second.
  CHECK(pace.delay_us(0, 0, 0) == 0);
  CHECK(pace.delay_us(10'000'000, 10'000'000, 100'000) == 0);
  // The last image under 20 s of lead sets the anchor; beyond, four times real time.
  CHECK(pace.delay_us(25'000'000, 19'999'999, 1'000'000) == 0);
  CHECK(pace.delay_us(29'000'000, 29'000'000, 1'000'000) == 1'000'000);  // 4 s of video: 1 s
  CHECK(pace.delay_us(29'000'000, 29'000'000, 1'600'000) == 400'000);
  CHECK(pace.delay_us(29'000'000, 29'000'000, 2'500'000) == 0);  // behind the pace: continue
  // A backward jump: the pace starts again from the new image.
  CHECK(pace.delay_us(5'000'000, 25'000'000, 3'000'000) == 0);
  // A gap filled far behind playback: at the pace too.
  ProbePace behind(4.0, 20'000'000);
  CHECK(behind.delay_us(0, -600'000'000, 0) == 0);
  CHECK(behind.delay_us(8'000'000, -592'000'000, 0) == 2'000'000);
  // Without a pace (0): never a wait.
  ProbePace free(0.0, 20'000'000);
  CHECK(free.delay_us(0, 100'000'000, 0) == 0);
  CHECK(free.delay_us(100'000'000, 100'000'000, 0) == 0);
}

// The analysis waits for playback at the end of its lead; the time spent there is not owed to it.
TEST_CASE("shots: a wait at the full lead does not free the pace afterwards", "[media][shots]") {
  constexpr std::int64_t kSecond = 1'000'000;
  constexpr std::int64_t kImage = kSecond / 24;
  constexpr std::int64_t kLead = 180 * kSecond;
  ProbePace pace(4.0, 20 * kSecond);
  std::int64_t wall = 0;   // of playback too, which started at 0
  std::int64_t media = 0;  // the last image measured, a decoding that costs nothing
  // Ten minutes: the lead fills up at the pace, then follows playback.
  while (wall < 600 * kSecond) {
    if (media - wall >= kLead) {
      wall += kImage;
      continue;
    }
    media += kImage;
    wall += pace.delay_us(media, media - wall, wall);
  }
  REQUIRE(media - wall >= kLead - kImage);
  // A jump of a minute and a half: half of the lead is left, to fill up again.
  constexpr std::int64_t kJump = 90 * kSecond;
  const std::int64_t jumped_at = wall;
  for (const std::int64_t target = media + kJump; media < target;) {
    media += kImage;
    wall += pace.delay_us(media, media - (wall + kJump), wall);
  }
  // At four times real time, but for the second it may owe.
  CHECK(wall - jumped_at >= (kJump / 4) - (2 * kSecond));
  CHECK(wall - jumped_at <= kJump / 4);
}

// Each variant (screen with another peak, faces) has its own file: one does not erase the other.
TEST_CASE("shots: the cache keeps one variant per file (C42-05)", "[media][shots]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-shot-variant-test";
  std::filesystem::remove_all(dir);
  const std::string key = "0123456789abcdef";
  const std::array<Shot, 1> first{Shot{.start_us = 0, .end_us = 1'000'000}};
  const std::array<Shot, 1> second{Shot{.start_us = 0, .end_us = 2'000'000}};
  REQUIRE(save_shot_cache(dir, key, first, true, kShotCacheKeep, {}, 680));
  REQUIRE(save_shot_cache(dir, key, second, true, kShotCacheKeep, {}, 1360));
  const auto a = load_shot_cache(dir, key, 680);
  const auto b = load_shot_cache(dir, key, 1360);
  REQUIRE(a);
  REQUIRE(b);
  CHECK(a->shots.at(0).end_us == 1'000'000);
  CHECK(b->shots.at(0).end_us == 2'000'000);
  CHECK_FALSE(load_shot_cache(dir, key, 0));
  std::filesystem::remove_all(dir);
}

// Destruction only waits for the end of the analysis; writing the cache (on_stop) finishes on its thread,
// handed to abandon, without holding up the window.
TEST_CASE("shots: closing does not wait for the cache write (C42-06)", "[media][shots]") {
  auto writing = std::make_shared<std::atomic<bool>>(false);
  std::jthread abandoned;
  std::function<bool()> abandoned_stopped;
  ShotProbeOptions options;
  options.on_stop = [writing](const ShotTimeline& /*timeline*/, bool /*complete*/) {
    writing->store(true);
    std::this_thread::sleep_for(std::chrono::milliseconds(1500));
  };
  options.abandon = [&](std::jthread thread, std::function<bool()> stopped) {
    abandoned = std::move(thread);
    abandoned_stopped = std::move(stopped);
  };
  options.stop_limit = std::chrono::milliseconds(5000);
  auto probe = ShotProbe::start("nonexistent.mkv", std::make_shared<ShotTimeline>(), 0, options);
  for (int i = 0; i < 400 && !writing->load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(5));
  REQUIRE(writing->load());
  const kirari::test::MachineLag lag;
  const auto before = std::chrono::steady_clock::now();
  probe.reset();
  CHECK(std::chrono::steady_clock::now() - before < std::chrono::milliseconds(700) + lag.total());
  REQUIRE(abandoned.joinable());
  abandoned.join();
  CHECK(abandoned_stopped());
}

// A known zone skipped a first time is still skipped when the analysis comes back to it while filling a gap
// lower down. Before, the guard of the first jump made it decode whole (its shots took new numbers).
TEST_CASE("shots: a known zone stays skipped on the second pass (C42-02)", "[media][shots]") {
  const std::filesystem::path clip = kirari::media::test::require_clip(kirari::media::test::shots_clip());
  const auto whole = std::make_shared<ShotTimeline>();
  {
    const auto probe = ShotProbe::start(clip, whole, 0, ShotProbeOptions{.pace = 0.0});
    for (int i = 0; i < 3000 && !probe->finished(); ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    REQUIRE(probe->finished());
    REQUIRE_FALSE(probe->failure());
  }
  // Known: [0; 6 s) and [18 s; end). The analysis starts from 18 s (a resume), jumps to the end, then fills
  // the gap from 6 to 18 s and finds the known zone again.
  const auto known = std::make_shared<ShotTimeline>();
  for (const Shot& shot : whole->shots())
    if (shot.start_us < 5'000'000 || shot.start_us > 17'000'000) known->add(shot);
  REQUIRE(known->first_gap_us() < 7'000'000);
  const std::uint64_t serial = known->at(50'000'000)->serial;
  const std::uint64_t first = known->at(20'000'000)->serial;
  const auto probe = ShotProbe::start(clip, known, 18'000'000, ShotProbeOptions{.pace = 0.0});
  for (int i = 0; i < 3000 && !probe->finished(); ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  REQUIRE(probe->finished());
  REQUIRE_FALSE(probe->failure());
  CHECK(known->first_gap_us() == known->end_us());
  CHECK(known->at(50'000'000)->serial == serial);
  CHECK(known->at(20'000'000)->serial == first);
}
