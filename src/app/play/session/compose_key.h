// What the composed image depends on (graded video and subtitles): as long as the key does not change, the
// screen copies the already composed image instead of composing it again, then puts the OSD and the interface
// on top. The OSD is not part of it: it changes at each presentation and is drawn apart.
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>

#include "app/play/screen/final_scaler.h"
#include "core/fnv1a.h"
#include "core/ring.h"
#include "core/shown_area.h"
#include "media/flash_dimmer.h"
#include "subs/subtitle_frame.h"

namespace kirari::app::play {

struct ComposeKey {
  bool has_frame = false;  // false: black image
  std::uint32_t slot = 0;
  std::uint32_t generation = 0;
  std::uint32_t epoch = 0;
  std::uint64_t ready_value = 0;
  std::uint64_t subs_generation = 0;  // the atlas's; 0: no subtitle
  std::uint64_t subs_rects_hash = 0;
  int width = 0;
  int height = 0;
  std::array<float, 4> crop{};  // the image's place in the target
  int ui_bottom = 0;            // only counts with subtitles, which it raises
  // Increased by the screen at each change of what the grade applies (parameters, looks, KWin, source colour,
  // new scene).
  std::uint64_t grade_serial = 0;
  FinalScaler final_scaler = FinalScaler::Default;
  bool deband = false;
  int sharpness = 0;
  int anime4k = 0;  // 0: without Anime4K; otherwise its choice (anime4k_key, placebo_impl.h)
  double sar = 1.0;
  ShownArea area;    // the part of the frame shown
  int transfer = 0;  // the target's (pl_color_transfer, pl_color_primaries)
  int primaries = 0;
  float max_luma = 0.0F;
  double grain = 0.0;                    // the strength of the AV1 grain put back at display; 0: none
  std::optional<media::FlashDim> flash;  // the flash limiter's gain on this image
  friend bool operator==(const ComposeKey&, const ComposeKey&) = default;
};

// FNV-1a over the place and the colour of each rectangle.
inline std::uint64_t rects_hash(std::span<const subs::SubtitleRect> rects) {
  std::uint64_t h = core::kFnv1aBasis;
  const auto mix = [&h](std::int64_t v) { h = core::fnv1a(std::as_bytes(std::span(&v, 1)), h); };
  for (const subs::SubtitleRect& r : rects) {
    mix(r.src.x);
    mix(r.src.y);
    mix(r.src.width);
    mix(r.src.height);
    mix(r.dst_x);
    mix(r.dst_y);
    mix(static_cast<std::int64_t>(r.color.r) | static_cast<std::int64_t>(r.color.g) << 8 |
        static_cast<std::int64_t>(r.color.b) << 16 | static_cast<std::int64_t>(r.color.a) << 24);
  }
  return h;
}

// What the screen keeps from one presentation to the next, outside the request.
struct ComposeState {
  std::array<float, 4> crop{};
  std::uint64_t grade_serial = 0;
  FinalScaler final_scaler = FinalScaler::Default;
  bool deband = false;
  int sharpness = 0;
  int anime4k = 0;
  double sar = 1.0;
  ShownArea area;
  int transfer = 0;
  int primaries = 0;
  float max_luma = 0.0F;
  double grain = 0.0;
  std::optional<media::FlashDim> flash;
};

inline ComposeKey compose_key(const RingFrame* frame, const subs::SubtitleFrame* subtitles, int width,
                              int height, int ui_bottom, const ComposeState& state) {
  ComposeKey key;
  if (frame != nullptr) {
    key.has_frame = true;
    key.slot = frame->slot;
    key.generation = frame->generation;
    key.epoch = frame->epoch;
    key.ready_value = frame->ready_value;
  }
  // An empty atlas or one without rectangles draws nothing: like no subtitle.
  if (subtitles != nullptr && subtitles->atlas != nullptr && !subtitles->rects.empty()) {
    key.subs_generation = subtitles->atlas->generation;
    key.subs_rects_hash = rects_hash(subtitles->rects);
    key.ui_bottom = ui_bottom;
  }
  key.width = width;
  key.height = height;
  key.crop = state.crop;
  key.grade_serial = state.grade_serial;
  key.final_scaler = state.final_scaler;
  key.deband = state.deband;
  key.sharpness = state.sharpness;
  key.anime4k = state.anime4k;
  key.sar = state.sar;
  key.area = state.area;
  key.transfer = state.transfer;
  key.primaries = state.primaries;
  key.max_luma = state.max_luma;
  key.grain = state.grain;
  key.flash = state.flash;
  return key;
}

// The composition kept under `kept` still serves for `now`.
inline bool reusable(const std::optional<ComposeKey>& kept, const ComposeKey& now) {
  return kept.has_value() && *kept == now;
}

}  // namespace kirari::app::play
