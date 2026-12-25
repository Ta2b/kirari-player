// What subs hands to render: for an output pts, an R8 coverage atlas and the list of rectangles to sample
// from it. render draws them after the grade, at output resolution, in sRGB: the target white is the one
// libplacebo chooses for the screen (203 nits in HDR output by default). The product sets no level specific
// to subtitles.
//
// Drawing contract, in list order (libass's order):
//   for each pixel p of rect.src, coverage c = atlas[p] / 255,
//   opacity o = c × rect.color.a / 255,
//   output = output × (1 − o) + rect.color.rgb × o, at (dst_x, dst_y) + (p − src.origin).
// Colors are 8-bit sRGB values, straight alpha (not premultiplied), already converted like VSFilter when the
// request gives the video's matrix (RenderTarget::video_matrix, vsfilter_color.h).
//
// Upload: render keeps the atlas of its last image (its shared_ptr) and only re-uploads if the pointer or the
// generation changes. Unchanged content, even moved, comes back with the same atlas and new rectangles.
//
// Recycling: an atlas is shared read-only (shared_ptr). When the last reference drops, it goes back into the
// subs thread's mailbox, which reuses it. At most kMaxAtlasesInFlight atlases exist; subs keeps the last one
// for unchanged images, so render must not hold more than kMaxAtlasesInFlight − 1 at a time, or it will wait
// forever.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "core/types.h"

namespace kirari::subs {

// Live atlases at most, at subs and render combined: a moving sign needs one per frame of the player's ring
// (kMaxKeptSubtitles). Created on demand, 8 MiB each for a drawing that covers a 4K output.
inline constexpr std::size_t kMaxAtlasesInFlight = 20;
// Side of an atlas on any card, in pixels: the 2D size Vulkan guarantees. Two drawings that cover a 4K output
// exceed it.
inline constexpr int kGuaranteedAtlasSide = 4096;
// Side of an atlas on a card whose textures allow it: beyond, the memory of the atlases is the limit.
inline constexpr int kMaxAtlasSide = 8192;
// Rectangles at most in a subtitle image.
inline constexpr std::size_t kMaxRectsPerFrame = 16384;
// Render requests without an answer at most, per requester: this is also the bound of subs's mailbox for
// these requests, and the minimum of render's.
inline constexpr std::size_t kMaxPendingRequests = 8;

struct Rgba8 {
  std::uint8_t r = 0;
  std::uint8_t g = 0;
  std::uint8_t b = 0;
  std::uint8_t a = 0;  // opacity: 255 opaque
  friend bool operator==(const Rgba8&, const Rgba8&) = default;
};

struct AtlasBox {
  int x = 0;
  int y = 0;
  int width = 0;
  int height = 0;
  friend bool operator==(const AtlasBox&, const AtlasBox&) = default;
};

// A piece of subtitle: the src coverage of the atlas, placed at (dst_x, dst_y).
struct SubtitleRect {
  AtlasBox src;   // in the atlas
  int dst_x = 0;  // in the output image, in pixels; same size as src
  int dst_y = 0;
  Rgba8 color;
  friend bool operator==(const SubtitleRect&, const SubtitleRect&) = default;
};

// Packed R8 coverage, one row of width bytes after another.
struct SubtitleAtlas {
  std::uint64_t generation = 0;  // changes with each new content: render only re-uploads if it changes
  int width = 0;
  int height = 0;
  std::vector<std::uint8_t> pixels;  // width × height; outside the rectangles, everything is 0
};

struct SubtitleFrame {
  std::int64_t pts_us = 0;  // timestamp of the requested output image
  std::uint32_t epoch = 0;  // that of the request; render drops a past epoch
  int width = 0;            // output resolution at which the rectangles are placed
  int height = 0;
  float line_lift = 0.0F;  // the dialogue lift at which they are placed (RenderTarget::line_lift)
  std::shared_ptr<const SubtitleAtlas> atlas;  // nullptr: nothing to draw at this pts
  std::vector<SubtitleRect> rects;
  // The start of the previous line and of the next one, on pts_us's clock (delay included); nothing: no line
  // on that side among those the track received (ass_step_sub, like mpv's sub-seek).
  std::optional<std::int64_t> previous_line_us;
  std::optional<std::int64_t> next_line_us;
  // The track's next change after pts_us (start or end of a line), on the same clock: the player requests
  // this exact instant, so that a line appears and leaves on time whatever the image rate
  // (SubtitleTrack::change_us).
  std::optional<std::int64_t> next_change_us;
};

// What subs calls to deliver, from its thread; render implements it through its mailbox.
class SubtitleSink {
 public:
  virtual ~SubtitleSink() = default;
  // Exactly one answer per render request, in request order. render's bound must cover kMaxPendingRequests
  // answers: false is a contract violation, the answer is lost and logged.
  virtual bool try_push(SubtitleFrame&& frame) = 0;
  // Refusal without an answer of its own: unreadable track, packet out of range, font refused, or the cause
  // of an empty answer. To display as is.
  virtual void refused(const Refusal& refusal) = 0;
  // A line received after the last answer changes what it said, the image or the neighbouring lines. At most
  // once per answer; whoever asks for a new image at each frame can ignore it.
  virtual void outdated() {}
};

}  // namespace kirari::subs
