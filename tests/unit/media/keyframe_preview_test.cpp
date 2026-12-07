// Les vignettes de la barre de lecture : couleur et réduction d'une image décodée, puis lecture d'une vraie
// vidéo (écrite à l'exécution) à plusieurs instants.
#include "media/keyframe_preview.h"

#include <filesystem>
#include <memory>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "media/bench_clip.h"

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

// Une image Yuv420p 1920x1080 : la moitié gauche blanche (Y 235), la droite noire (Y 16), chroma neutre.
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

TEST_CASE("une image décodée devient une vignette RGBA au rapport de la source", "[media][preview]") {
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
  CHECK(pixel(10, 45, 0) == 255);  // plage limitée : Y 235 est le blanc
  CHECK(pixel(10, 45, 1) == 255);
  CHECK(pixel(150, 45, 2) == 0);    // Y 16 est le noir
  CHECK(pixel(150, 45, 3) == 255);  // alpha plein
}

TEST_CASE("une image HDR ne donne pas de vignette", "[media][preview]") {
  const auto preview = preview_of(halves(ColorInfo{.transfer = Transfer::Pq}), 160);
  REQUIRE_FALSE(preview);
  CHECK(preview.error().code == RefusalCode::FormatUnsupported);
}

TEST_CASE("les vignettes d'une vraie vidéo suivent l'instant demandé", "[media][preview]") {
  const std::filesystem::path file = kirari::test::scratch_root() / "kirari-preview-test.mkv";
  std::filesystem::remove(file);
  const auto written =
      write_bench_clip(file, BenchClipSpec{.width = 640, .height = 360, .fps = 24, .seconds = 12});
  INFO((written ? std::string() : written.error().detail));
  REQUIRE(written);
  {
    // Le lecteur de vignettes se ferme avant remove : Windows refuse d'effacer un fichier ouvert.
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
      CHECK(preview->pts_us <= target);             // l'image clé qui précède
      CHECK(preview->pts_us > target - 1'000'000);  // à moins d'un GOP (une seconde, bench_clip.cpp)
      CHECK(preview->pts_us >= last);
      last = preview->pts_us;
    }
  }
  std::filesystem::remove(file);
}
