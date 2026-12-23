// Anime4K without a GPU (render/anime4k.h): the mode chosen from the source, and the embedded shaders.
#include "render/anime4k.h"

#include <cstddef>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

namespace kirari::render {
namespace {

TEST_CASE("Anime4K: the mode follows the source and its reduction", "[render][anime4k]") {
  // Kept as is: A for a 1080p (often upscaled from a blurry 720p) and SD, B for a 720p.
  CHECK(anime4k_mode(1080, 0) == Anime4kMode::A);
  CHECK(anime4k_mode(1080, 1080) == Anime4kMode::A);
  CHECK(anime4k_mode(2160, 0) == Anime4kMode::A);
  CHECK(anime4k_mode(720, 720) == Anime4kMode::B);
  CHECK(anime4k_mode(720, 1080) == Anime4kMode::B);  // a higher working height downscales nothing
  CHECK(anime4k_mode(480, 0) == Anime4kMode::A);
  CHECK(anime4k_mode(576, 720) == Anime4kMode::A);
  // Downscaled: 1080p to 720p (1.5) in B, to 540p or 480p (2 and more) in C.
  CHECK(anime4k_mode(1080, 720) == Anime4kMode::B);
  CHECK(anime4k_mode(1080, 900) == Anime4kMode::B);
  CHECK(anime4k_mode(1080, 540) == Anime4kMode::C);
  CHECK(anime4k_mode(1080, 480) == Anime4kMode::C);
  CHECK(anime4k_mode(2160, 720) == Anime4kMode::C);
  CHECK(anime4k_mode(720, 480) == Anime4kMode::B);
  // Unknown: A.
  CHECK(anime4k_mode(0, 540) == Anime4kMode::A);
}

TEST_CASE("Anime4K: the embedded shaders are the upstream ones, in mpv's order", "[render][anime4k]") {
  for (const Anime4kSize size : {Anime4kSize::Fast, Anime4kSize::Quality}) {
    for (const Anime4kMode mode : {Anime4kMode::A, Anime4kMode::B, Anime4kMode::C}) {
      CAPTURE(name(size), name(mode));
      const std::string text = anime4k_text({.size = size, .mode = mode});
      CHECK(text.starts_with("// MIT License"));
      CHECK(text.find('\r') == std::string::npos);
      // Each pass once and in this order; the license of each file goes with it.
      const std::string net = "(" + std::string(name(size)) + ")";
      std::vector<std::string> passes{"//!DESC Anime4K-v4.0-De-Ring-Compute-Statistics"};
      if (mode == Anime4kMode::C) {
        passes.push_back("Upscale-Denoise-CNN-x2-" + net);
      } else {
        passes.push_back((mode == Anime4kMode::B ? "Restore-CNN-Soft-" : "Restore-CNN-") + net);
        passes.push_back("Upscale-CNN-x2-" + net);
      }
      passes.emplace_back("//!DESC Anime4K-v4.0-De-Ring-Clamp");
      std::size_t last = 0;
      for (const std::string& pass : passes) {
        CAPTURE(pass);
        const std::size_t at = text.find(pass);
        REQUIRE(at != std::string::npos);
        CHECK(at >= last);
        last = text.rfind(pass);
      }
      std::size_t licenses = 0;
      for (std::size_t at = text.find("// MIT License"); at != std::string::npos;
           at = text.find("// MIT License", at + 1))
        ++licenses;
      CHECK(licenses == passes.size() - 1);
      // The ceiling compares with a maximum measured on the encoded image: it stays on it.
      CHECK_FALSE(text.contains("//!HOOK PREKERNEL"));
    }
  }
}

TEST_CASE("Anime4K: its passes are recognized by their description", "[render][anime4k]") {
  CHECK(is_anime4k_pass("Anime4K-v3.2-Upscale-CNN-x2-(M)-Conv-4x3x3x8"));
  CHECK(is_anime4k_pass("(hook) Anime4K-v4.0-De-Ring-Clamp"));
  CHECK_FALSE(is_anime4k_pass("Kirari HDR - look (3D LUT)"));
  CHECK_FALSE(is_anime4k_pass(""));
}

}  // namespace
}  // namespace kirari::render
