// The seek bar thumbnails: color and reduction of a decoded image, then reading a real video (written at run
// time) at several instants.
#include "media/keyframe_preview.h"

#include <chrono>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/eventually.h"
#include "../../support/scratch_dir.h"
#include "clips.h"
#include "media/bench_clip.h"
#include "media/shot_probe.h"
#include "media/shot_timeline.h"

using namespace kirari::media;
using kirari::ColorInfo;
using kirari::DecodedFrame;
using kirari::FrameData;
using kirari::FrameMemory;
using kirari::PixelFormat;
using kirari::RefusalCode;
using kirari::Transfer;

namespace {

class HostFrame final : public FrameData {
 public:
  HostFrame(std::vector<std::vector<std::byte>> planes, std::vector<std::size_t> strides)
      : planes_(std::move(planes)), strides_(std::move(strides)) {}
  FrameMemory memory() const override { return FrameMemory::Host; }
  int plane_count() const override { return static_cast<int>(planes_.size()); }
  std::span<const std::byte> host_plane(int plane) const override {
    return planes_[static_cast<std::size_t>(plane)];
  }
  std::size_t host_stride(int plane) const override { return strides_[static_cast<std::size_t>(plane)]; }
  std::uintptr_t native_plane(int) const override { return 0; }
  std::size_t native_pitch(int) const override { return 0; }
  std::uintptr_t ready_event() const override { return 0; }
  std::uint64_t ready_value() const override { return 0; }

 private:
  std::vector<std::vector<std::byte>> planes_;
  std::vector<std::size_t> strides_;
};

// A 1920x1080 Yuv420p image: the left half white (Y 235), the right black (Y 16), neutral chroma.
DecodedFrame halves(ColorInfo color = {}) {
  constexpr std::size_t w = 1920, h = 1080;
  std::vector<std::byte> y(w * h), u(w * h / 4, std::byte{128}), v(w * h / 4, std::byte{128});
  for (std::size_t row = 0; row < h; ++row)
    for (std::size_t col = 0; col < w; ++col)
      y[row * w + col] = static_cast<std::byte>(col < w / 2 ? 235 : 16);
  DecodedFrame frame;
  frame.width = static_cast<int>(w);
  frame.height = static_cast<int>(h);
  frame.format = PixelFormat::Yuv420p;
  frame.color = color;
  frame.pts_us = 42;
  frame.data = std::make_shared<HostFrame>(std::vector<std::vector<std::byte>>{y, u, v},
                                           std::vector<std::size_t>{w, w / 2, w / 2});
  return frame;
}

}  // namespace

TEST_CASE("a decoded frame becomes an RGBA thumbnail at the source's aspect ratio", "[media][preview]") {
  const auto preview = preview_of(halves(), 160);
  REQUIRE(preview);
  CHECK(preview->width == 160);
  CHECK(preview->height == 90);
  CHECK(preview->pts_us == 42);
  REQUIRE(preview->rgba.size() == 160U * 90U * 4U);
  const auto pixel = [&](int x, int y, int c) {
    return static_cast<int>(
        preview->rgba[(static_cast<std::size_t>(y) * 160U + static_cast<std::size_t>(x)) * 4U +
                      static_cast<std::size_t>(c)]);
  };
  CHECK(pixel(10, 45, 0) == 255);  // limited range: Y 235 is white
  CHECK(pixel(10, 45, 1) == 255);
  CHECK(pixel(150, 45, 2) == 0);    // Y 16 is black
  CHECK(pixel(150, 45, 3) == 255);  // full alpha
}

TEST_CASE("an HDR frame gives no thumbnail", "[media][preview]") {
  const auto preview = preview_of(halves(ColorInfo{.transfer = Transfer::Pq}), 160);
  REQUIRE_FALSE(preview);
  CHECK(preview.error().code == RefusalCode::FormatUnsupported);
}

TEST_CASE("the thumbnails of a real video follow the requested instant", "[media][preview]") {
  const std::filesystem::path file = kirari::test::scratch_root() / "kirari-preview-test.mkv";
  std::filesystem::remove(file);
  const auto written =
      write_bench_clip(file, BenchClipSpec{.width = 640, .height = 360, .fps = 24, .seconds = 12});
  INFO((written ? std::string() : written.error().detail));
  REQUIRE(written);
  {
    // The thumbnail reader closes before remove: Windows refuses to delete an open file.
    auto previews = KeyframePreview::open(file, 160);
    INFO((previews ? std::string() : previews.error().detail));
    REQUIRE(previews);
    std::int64_t last = -1;
    for (const std::int64_t target : {0LL, 4'000'000LL, 9'000'000LL}) {
      const auto preview = previews->at(target);
      INFO((preview ? std::string() : preview.error().detail));
      REQUIRE(preview);
      CHECK(preview->width == 160);
      CHECK(preview->height == 90);
      CHECK(preview->pts_us <= target);             // the preceding keyframe
      CHECK(preview->pts_us > target - 1'000'000);  // within one GOP (one second, bench_clip.cpp)
      CHECK(preview->pts_us >= last);
      last = preview->pts_us;
    }
  }
  std::filesystem::remove(file);
}

TEST_CASE("an anamorphic DVD gives a thumbnail at its displayed aspect ratio (F27-04)", "[media][preview]") {
  // 720x480 with 32:27 pixels: 16:9 on screen, as playback shows it, not 3:2.
  kirari::media::test::ClipSpec spec{.name = "anamorphic.mkv", .width = 720, .height = 480, .frames = 3};
  spec.sample_aspect = {32, 27};
  auto previews = KeyframePreview::open(kirari::media::test::require_clip(spec), 160);
  INFO((previews ? std::string() : previews.error().detail));
  REQUIRE(previews);
  const auto preview = previews->at(0);
  INFO((preview ? std::string() : preview.error().detail));
  REQUIRE(preview);
  CHECK(preview->width == 160);
  CHECK(preview->height == 90);
  // An unknown or absurd pixel shape counts as square.
  CHECK(preview_of(halves(), 160, 0.0)->height == 90);
  CHECK(preview_of(halves(), 160, 100.0)->height == 90);
}

TEST_CASE("the thumbnails and the shot analysis read the video track that is played",
          "[media][preview][shots]") {
  kirari::media::test::ClipSpec spec{.name = "second-video.mkv", .frames = 48};
  spec.extra_videos.emplace_back(32, 32);  // first in the file, but without the default flag
  spec.extra_videos_first = true;
  spec.shot_frames = 24;
  spec.shot_lumas = {40, 200};
  const std::filesystem::path clip = kirari::media::test::require_clip(spec);

  SECTION("thumbnails") {
    auto previews = KeyframePreview::open(clip, 160);
    INFO((previews ? std::string() : previews.error().detail));
    REQUIRE(previews);
    const auto preview = previews->at(0);
    INFO((preview ? std::string() : preview.error().detail));
    REQUIRE(preview);
    CHECK(preview->height == 48);  // the played track, not the 32x32 one
  }
  SECTION("shot analysis") {
    const auto shots = std::make_shared<ShotTimeline>();
    const auto probe = ShotProbe::start(clip, shots, 0, {.pace = 0.0});
    REQUIRE(kirari::test::eventually([&] { return probe->finished(); }, std::chrono::seconds(60)));
    CHECK_FALSE(probe->failure());
    const auto first = shots->at(0);
    const auto second = shots->at(1'500'000);
    REQUIRE((first && second));
    CHECK(first->serial != second->serial);
  }
}
