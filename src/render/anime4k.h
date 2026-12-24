// Anime4K (third_party/anime4k, MIT): a ×2 upscale in mpv shaders, read by libplacebo like the grade hooks,
// without a network engine. It is the floor for small cards (iGPUs, cards without matrix units): it needs no
// Vulkan compute, only presentation rendering.
//
// The shaders go on MAIN, before the filter that stretches to the window, in the order of Anime4K's "Mode X"
// chain for mpv: highlight clamping (its measurement first, its ceiling last), restoration (A: Restore, B:
// Restore Soft; C: none), then a single ×2 (Upscale, or Upscale Denoise in C). mpv's second ×2
// (and its AutoDownscalePre) is not used: like SPAN, Anime4K doubles the working image, and libplacebo fits
// it to the window. The ×2 only runs if the window is at least 1.2 times larger than the image (its //!WHEN
// condition): on a smaller window, it would be downscaled right away.
#pragma once

#include <cstdint>
#include <expected>
#include <string>
#include <string_view>

#include <libplacebo/shaders/custom.h>

#include "core/types.h"

namespace kirari::render {

// The network size: M (Fast, Anime4K's "lower-end GPU" set) or VL (Quality, the "higher-end GPU" set). Each
// size step roughly doubles the time (S, M, L, VL: ×2 at each step, according to Anime4K).
enum class Anime4kSize : std::uint8_t { Fast, Quality };
// Anime4K's modes (md/GLSL_Instructions_Advanced.md): A for a blurry, resampled image (most 1080p anime, old
// SD); B for little blur and downscale artifacts (most 720p, a 1080p downscaled to 720p); C for an image
// without degradation (a 1080p downscaled to 480p).
enum class Anime4kMode : std::uint8_t { A, B, C };

struct Anime4kChoice {
  Anime4kSize size = Anime4kSize::Fast;
  Anime4kMode mode = Anime4kMode::A;
  friend bool operator==(const Anime4kChoice&, const Anime4kChoice&) = default;
};

std::string_view name(Anime4kMode mode);  // "A", "B", "C"
std::string_view name(Anime4kSize size);  // "M", "VL": the size of Anime4K's networks

// The mode that suits the working image: a source downscaled by at least 1.75 times (1080p to 540p or 480p)
// arrives sharp and clean, C; downscaled less (1080p to 720p), B. A source kept as is: B for a 720p (600 to
// 899 lines), A for a 1080p and above as for SD under 600 lines. Unknown heights (0): A.
Anime4kMode anime4k_mode(int source_height, int work_height);

// The shaders of a choice as a single mpv shader, in the order they run. Single, because the ceiling of the
// highlight clamping reads the texture its measurement saves, which libplacebo keeps within a shader.
std::string anime4k_text(Anime4kChoice choice);

class Anime4k {
 public:
  // VendorCallFailed: libplacebo refuses the shaders (the choice in the detail).
  static std::expected<Anime4k, Refusal> create(pl_gpu gpu, Anime4kChoice choice);

  Anime4k(Anime4k&& other) noexcept;
  Anime4k& operator=(Anime4k&& other) noexcept;
  Anime4k(const Anime4k&) = delete;
  Anime4k& operator=(const Anime4k&) = delete;
  ~Anime4k();

  Anime4kChoice choice() const { return choice_; }
  // The hook to put before the others (sharpening, grade).
  const pl_hook* hook() const { return hook_; }

 private:
  Anime4k(Anime4kChoice choice, const pl_hook* hook) : choice_(choice), hook_(hook) {}
  Anime4kChoice choice_;
  const pl_hook* hook_ = nullptr;
};

// Is the pass Anime4K's? Its descriptions all carry "Anime4K-": the GPU time of each frame is counted
// separately, like the grade's.
bool is_anime4k_pass(std::string_view description);

}  // namespace kirari::render
