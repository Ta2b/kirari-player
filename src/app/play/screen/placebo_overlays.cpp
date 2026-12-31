// PlaceboScreen's layers: the R8 atlas of the subtitles and that of the OSD, uploaded only when they change,
// drawn in coloured monochrome (subs/subtitle_frame.h).
#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <utility>
#include <vector>

#include "app/play/screen/placebo_impl.h"
#include "app/play/ui/controls.h"

namespace kirari::app::play {
namespace {

// The atlas texture grows by steps of this many texels per axis.
constexpr int kAtlasStep = 256;

}  // namespace

Overlays::~Overlays() {
  pl_tex_destroy(gpu_, &subtitles_.tex);
  pl_tex_destroy(gpu_, &osd_.tex);
  pl_tex_destroy(gpu_, &tint_.tex);
}

std::expected<bool, Refusal> Overlays::add(Layer& layer, const subs::SubtitleFrame& frame, OutputSize out,
                                           int ui_bottom) {
  if (!frame.atlas || frame.rects.empty() || frame.width <= 0 || frame.height <= 0) return false;
  const subs::SubtitleAtlas& atlas = *frame.atlas;
  if (layer.atlas != &atlas || layer.generation != atlas.generation) {
    // The texture only grows, by steps of kAtlasStep: an animated track (karaoke, typesetting) makes a new
    // atlas of another size at each source frame, and recreating the image each time cost an allocation on
    // the thread that presents. Only the atlas's region is uploaded; the rest is cleared so that a stretched
    // rectangle on its edge does not filter in an older atlas.
    const auto grown = [most = static_cast<int>(gpu_->limits.max_tex_2d_dim)](int have, int want) {
      return std::max(have, std::min((want + kAtlasStep - 1) / kAtlasStep * kAtlasStep, most));
    };
    const bool fits =
        layer.tex != nullptr && layer.tex->params.w >= atlas.width && layer.tex->params.h >= atlas.height;
    if (!fits) {
      pl_tex_params params{};
      params.w = grown(layer.tex != nullptr ? layer.tex->params.w : 0, atlas.width);
      params.h = grown(layer.tex != nullptr ? layer.tex->params.h : 0, atlas.height);
      params.format = pl_find_named_fmt(gpu_, "r8");
      params.sampleable = true;
      params.host_writable = true;
      params.blit_dst = true;
      if (!pl_tex_recreate(gpu_, &layer.tex, &params)) {
        return std::unexpected(
            Refusal{RefusalCode::VendorCallFailed,
                    std::format("atlas {}x{}: pl_tex_recreate", atlas.width, atlas.height)});
      }
    }
    if (layer.tex->params.w > atlas.width || layer.tex->params.h > atlas.height)
      pl_tex_clear(gpu_, layer.tex, std::array<float, 4>{}.data());
    pl_tex_transfer_params upload{};
    upload.tex = layer.tex;
    upload.rc = pl_rect3d{.x0 = 0, .y0 = 0, .z0 = 0, .x1 = atlas.width, .y1 = atlas.height, .z1 = 1};
    upload.row_pitch = static_cast<std::size_t>(atlas.width);
    upload.ptr = const_cast<std::uint8_t*>(atlas.pixels.data());  // NOLINT: read only
    if (!pl_tex_upload(gpu_, &upload)) {
      return std::unexpected(Refusal{RefusalCode::VendorCallFailed, "atlas: pl_tex_upload"});
    }
    layer.atlas = &atlas;
    layer.generation = atlas.generation;
  }
  // The rectangles are placed for the requested size; a window resized since stretches them to the current
  // size.
  const float sx = static_cast<float>(out.width) / static_cast<float>(frame.width);
  const float sy = static_cast<float>(out.height) / static_cast<float>(frame.height);
  layer.parts.clear();
  for (const subs::SubtitleRect& rect : frame.rects) {
    pl_overlay_part part{};
    part.src = {static_cast<float>(rect.src.x), static_cast<float>(rect.src.y),
                static_cast<float>(rect.src.x + rect.src.width),
                static_cast<float>(rect.src.y + rect.src.height)};
    part.dst = {static_cast<float>(rect.dst_x) * sx, static_cast<float>(rect.dst_y) * sy,
                static_cast<float>(rect.dst_x + rect.src.width) * sx,
                static_cast<float>(rect.dst_y + rect.src.height) * sy};
    part.color[0] = static_cast<float>(rect.color.r) / 255.0F;
    part.color[1] = static_cast<float>(rect.color.g) / 255.0F;
    part.color[2] = static_cast<float>(rect.color.b) / 255.0F;
    part.color[3] = static_cast<float>(rect.color.a) / 255.0F;
    layer.parts.push_back(part);
  }
  // The bottom dialogues move up above the visible playback bar: libass places them so as soon as the request
  // carries the lift (frame.line_lift). Until that image arrives, the one rendered without the lift is
  // shifted here, panels in the lower half included.
  if (ui_bottom > 0 && frame.line_lift == 0.0F) {
    const float height = static_cast<float>(out.height);
    std::vector<std::pair<float, float>> spans;
    spans.reserve(layer.parts.size());
    for (const pl_overlay_part& part : layer.parts) spans.emplace_back(part.dst.y0, part.dst.y1);
    // Only the packet stuck to the bottom of the frame moves up: a panel tied to the background stays in
    // place.
    const std::vector<bool> lifted = bottom_cluster(spans, height);
    float bottom = 0.0F;
    for (std::size_t i = 0; i < spans.size(); ++i) {
      if (lifted[i]) bottom = std::max(bottom, spans[i].second);
    }
    const float lift = subtitle_lift(bottom, height, static_cast<float>(ui_bottom));
    for (std::size_t i = 0; i < layer.parts.size(); ++i) {
      if (lift > 0.0F && lifted[i]) {
        layer.parts[i].dst.y0 -= lift;
        layer.parts[i].dst.y1 -= lift;
      }
    }
  }
  pl_overlay& overlay = overlays_[static_cast<std::size_t>(count_++)];
  overlay = {};
  overlay.tex = layer.tex;
  overlay.mode = PL_OVERLAY_MONOCHROME;
  overlay.coords = PL_OVERLAY_COORDS_DST_FRAME;
  overlay.repr = pl_color_repr_rgb;
  overlay.color = pl_color_space_srgb;
  overlay.parts = layer.parts.data();
  overlay.num_parts = static_cast<int>(layer.parts.size());
  return true;
}

// Pair debugging: a veil over the whole target and a frame of four bands, from a full 1 × 1 texture that each
// part's colour tints (PL_OVERLAY_MONOCHROME).
std::expected<void, Refusal> Overlays::add_tint(const PairTint& tint, OutputSize out) {
  if (out.width <= 0 || out.height <= 0) return {};
  if (tint_.tex == nullptr) {
    pl_tex_params params{};
    params.w = 1;
    params.h = 1;
    params.format = pl_find_named_fmt(gpu_, "r8");
    params.sampleable = true;
    params.host_writable = true;
    const std::uint8_t full = 255;
    params.initial_data = &full;
    // pl_tex_create, not pl_tex_recreate: libplacebo refuses initial_data for recreate, and that refusal
    // would stop playback as soon as pair debugging is turned on.
    tint_.tex = pl_tex_create(gpu_, &params);
    if (tint_.tex == nullptr)
      return std::unexpected(Refusal{RefusalCode::VendorCallFailed, "pair tint: pl_tex_create"});
  }
  const auto w = static_cast<float>(out.width);
  const auto h = static_cast<float>(out.height);
  const float band = std::max(4.0F, std::round(std::min(w, h) * 0.012F));
  const auto part = [&](pl_rect2df dst, const std::array<float, 4>& color) {
    pl_overlay_part p{};
    p.src = {0.0F, 0.0F, 1.0F, 1.0F};
    p.dst = dst;
    std::copy(color.begin(), color.end(), p.color);
    tint_.parts.push_back(p);
  };
  tint_.parts.clear();
  part({0.0F, 0.0F, w, h}, tint.wash);
  part({0.0F, 0.0F, w, band}, tint.frame);
  part({0.0F, h - band, w, h}, tint.frame);
  part({0.0F, band, band, h - band}, tint.frame);
  part({w - band, band, w, h - band}, tint.frame);
  pl_overlay& overlay = overlays_[static_cast<std::size_t>(count_++)];
  overlay = {};
  overlay.tex = tint_.tex;
  overlay.mode = PL_OVERLAY_MONOCHROME;
  overlay.coords = PL_OVERLAY_COORDS_DST_FRAME;
  overlay.repr = pl_color_repr_rgb;
  overlay.color = pl_color_space_srgb;
  overlay.parts = tint_.parts.data();
  overlay.num_parts = static_cast<int>(tint_.parts.size());
  return {};
}

std::expected<Overlays::Built, Refusal> Overlays::build(const subs::SubtitleFrame* subtitles,
                                                        const std::span<const OsdLine>* osd, OsdText& text,
                                                        OutputSize out, int ui_bottom, int ui_top,
                                                        float ui_scale, const std::optional<PairTint>& tint) {
  count_ = 0;
  if (subtitles != nullptr) {
    if (auto added = add(subtitles_, *subtitles, out, ui_bottom); !added)
      return std::unexpected(std::move(added.error()));
  }
  const auto subtitle_count = static_cast<std::size_t>(count_);
  if (osd != nullptr) {
    auto frame = text.render(*osd, out, ui_scale);
    if (!frame) return std::unexpected(std::move(frame.error()));
    if (*frame != nullptr) {
      if (auto added = add(osd_, **frame, out); !added) return std::unexpected(std::move(added.error()));
      for (pl_overlay_part& part : osd_.parts) {  // under the interface's title
        part.dst.y0 += static_cast<float>(ui_top);
        part.dst.y1 += static_cast<float>(ui_top);
      }
    }
  }
  if (tint) {  // under the OSD: the text stays readable
    if (auto added = add_tint(*tint, out); !added) return std::unexpected(std::move(added.error()));
    if (count_ > static_cast<int>(subtitle_count) + 1)
      std::rotate(overlays_.begin() + static_cast<std::ptrdiff_t>(subtitle_count),
                  overlays_.begin() + count_ - 1, overlays_.begin() + count_);
  }
  const std::span<const pl_overlay> all(overlays_.data(), static_cast<std::size_t>(count_));
  return Built{.all = all, .subtitles = all.first(subtitle_count), .osd = all.subspan(subtitle_count)};
}

}  // namespace kirari::app::play
