// The black bars encoded in the picture: those of one frame, then what the frames of a video have in common.
#include "media/black_bars.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <stop_token>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "media/bench_clip.h"

using namespace kirari::media;
using kirari::DecodedFrame;
using kirari::PixelFormat;
using kirari::ShownArea;

namespace {

class Luma final : public kirari::FrameData {
 public:
  Luma(std::vector<std::byte> samples, std::size_t stride) : samples_(std::move(samples)), stride_(stride) {}
  kirari::FrameMemory memory() const override { return kirari::FrameMemory::Host; }
  int plane_count() const override { return 1; }
  std::span<const std::byte> host_plane(int) const override { return samples_; }
  std::size_t host_stride(int) const override { return stride_; }
  std::uintptr_t native_plane(int) const override { return 0; }
  std::size_t native_pitch(int) const override { return 0; }
  std::uintptr_t ready_event() const override { return 0; }
  std::uint64_t ready_value() const override { return 0; }

 private:
  std::vector<std::byte> samples_;
  std::size_t stride_;
};

constexpr int kWidth = 640;
constexpr int kHeight = 360;

// A picture at `inside` between black bars at `black`, 8-bit luma codes; 10 bits: the same, times four.
DecodedFrame barred(const FrameBars& bars, int inside, int black = 16, bool ten_bits = false) {
  const std::size_t unit = ten_bits ? 2 : 1;
  std::vector<std::byte> samples(static_cast<std::size_t>(kWidth) * kHeight * unit);
  for (int y = 0; y < kHeight; ++y) {
    for (int x = 0; x < kWidth; ++x) {
      const bool picture =
          y >= bars.top && y < kHeight - bars.bottom && x >= bars.left && x < kWidth - bars.right;
      const int code = (picture ? inside : black) * (ten_bits ? 4 : 1);
      const std::size_t at = (static_cast<std::size_t>(y) * kWidth + static_cast<std::size_t>(x)) * unit;
      samples[at] = static_cast<std::byte>(code & 0xFF);
      if (ten_bits) samples[at + 1] = static_cast<std::byte>(code >> 8);
    }
  }
  DecodedFrame frame;
  frame.width = kWidth;
  frame.height = kHeight;
  frame.format = ten_bits ? PixelFormat::Yuv420p10 : PixelFormat::Yuv420p;
  frame.data = std::make_shared<Luma>(std::move(samples), kWidth * unit);
  return frame;
}

ShownArea area_of(const std::vector<FrameBars>& seen) {
  BarMeter meter;
  for (const FrameBars& bars : seen) meter.add(bars, 1920, 1080);
  return meter.area();
}

constexpr FrameBars kScope{.top = 140, .bottom = 140};

}  // namespace

TEST_CASE("The bars of a frame are read to the line, in 8 and 10 bits", "[media][bars]") {
  const FrameBars bars{.top = 47, .bottom = 46, .left = 3, .right = 0};
  CHECK(bars_of(barred(bars, 120)) == bars);
  CHECK(bars_of(barred(bars, 120, 16, true)) == bars);
  CHECK(bars_of(barred(bars, 120, 20)) == bars);  // the encoder's noise in the bars
  CHECK(bars_of(barred({}, 120)) == FrameBars{});
  CHECK_FALSE(bars_of(barred({}, 17)));  // a black frame says nothing
}

TEST_CASE("Bars that every scene shares are trimmed, with the line mixed with them", "[media][bars]") {
  // Two dark scenes hide the picture's edges, the others reach them.
  const ShownArea area = area_of({kScope,
                                  kScope,
                                  {.top = 400, .bottom = 300, .left = 200},
                                  kScope,
                                  kScope,
                                  {.top = 140, .bottom = 500}});
  CHECK(area.top == Catch::Approx(141.0 / 1080));
  CHECK(area.bottom == Catch::Approx(1.0 - 141.0 / 1080));
  CHECK(area.left == 0.0);
  CHECK(area.right == 1.0);
}

TEST_CASE("The trimmed picture falls on whole pixels, enlarged or not", "[media][bars]") {
  const ShownArea area = area_of(std::vector<FrameBars>(5, FrameBars{.top = 93, .bottom = 93}));
  CHECK(kirari::pixels_of(area, 1920, 1080) == std::array{0.0F, 94.0F, 1920.0F, 986.0F});
  CHECK(kirari::pixels_of(area, 3840, 2160) == std::array{0.0F, 188.0F, 3840.0F, 1972.0F});
  CHECK(kirari::pixels_of(area, 1366, 767)[1] == 67.0F);
  CHECK(kirari::pixels_of({}, 1280, 720) == std::array{0.0F, 0.0F, 1280.0F, 720.0F});
}

TEST_CASE("Without a clear answer the whole picture stays", "[media][bars]") {
  CHECK(area_of({}).whole());
  CHECK(area_of({kScope, kScope, kScope}).whole());                      // too few frames
  CHECK(area_of({kScope, kScope, kScope, kScope, kScope, {}}).whole());  // a passage without bars
  CHECK(area_of(std::vector<FrameBars>(5, FrameBars{.top = 140, .bottom = 40}))
            .whole());  // text burnt into a bar
  CHECK(area_of(std::vector<FrameBars>(8, FrameBars{.top = 6, .bottom = 6})).whole());  // too thin
  CHECK(area_of(std::vector<FrameBars>(8, FrameBars{.top = 300, .bottom = 300}))
            .whole());  // less than half would be left
  // Dark scenes only: their edges move from one to the other.
  CHECK(area_of({{.top = 100, .bottom = 100},
                 {.top = 190, .bottom = 240},
                 {.top = 260, .bottom = 330},
                 {.top = 150, .bottom = 200},
                 {.top = 310, .bottom = 220}})
            .whole());
  BarMeter resized;
  for (int i = 0; i < 8; ++i) resized.add(kScope, 1920, i < 4 ? 1080 : 1088);
  CHECK(resized.area().whole());
}

TEST_CASE("A video without bars is measured whole, a stop refuses", "[media][bars]") {
  const std::filesystem::path file = kirari::test::scratch_root() / "kirari-black-bars-test.mkv";
  std::filesystem::remove(file);
  REQUIRE(write_bench_clip(file, BenchClipSpec{.width = 640, .height = 360, .fps = 24, .seconds = 6}));
  const auto area = measure_black_bars(file);
  INFO((area ? std::string() : area.error().detail));
  REQUIRE(area);
  CHECK(area->whole());
  std::stop_source stopped;
  stopped.request_stop();
  CHECK_FALSE(measure_black_bars(file, stopped.get_token()));
  std::filesystem::remove(file);
}
