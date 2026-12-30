// libass renderer (subtitle_renderer.h): target configuration, reduced render when the atlas overflows, quiet
// screen without calling libass until the next event, R8 atlas and rectangles.
#include "subs/subtitle_renderer.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <format>
#include <limits>
#include <span>

#include <ass/ass.h>

#include "core/utf8_path.h"
#include "subs/atlas_packer.h"
#include "subs/sign_glide.h"
#include "subs/timebase.h"

namespace kirari::subs {
namespace {

// --- Generation, validation and color ---

// The counter is shared by all renders of the process: the screen keeps the last uploaded pair (atlas
// address, generation), and a counter specific to each render, restarting at 1, could fall back on the same
// pair with other content (address of a freed atlas reused by the next reserve).
std::uint64_t next_atlas_generation() {
  static std::atomic<std::uint64_t> counter{0};
  return ++counter;
}

bool side_in_range(int side) {
  return 1 <= side && side <= kMaxTargetSide;
}

std::expected<void, Refusal> validate(const RenderRequest& request) {
  const RenderTarget& t = request.target;
  const bool video_known = t.video_width != 0 || t.video_height != 0;
  if (!side_in_range(t.width) || !side_in_range(t.height) ||
      (video_known && (!side_in_range(t.video_width) || !side_in_range(t.video_height)))) {
    return refuse(RefusalCode::FieldOutOfRange, std::format("subtitles: output {}×{}, video {}×{}", t.width,
                                                            t.height, t.video_width, t.video_height));
  }
  if (!(t.font_scale >= kMinFontScale && t.font_scale <= kMaxFontScale)) {
    return refuse(RefusalCode::FieldOutOfRange, std::format("subtitles: font scale {}", t.font_scale));
  }
  if (!(t.line_lift >= 0.0F && t.line_lift <= kMaxLineLift)) {
    return refuse(RefusalCode::FieldOutOfRange, std::format("subtitles: dialogue lift {}", t.line_lift));
  }
  if (!(t.line_position >= kMinLinePosition && t.line_position <= kMaxLineLift)) {
    return refuse(RefusalCode::FieldOutOfRange,
                  std::format("subtitles: dialogue position {}", t.line_position));
  }
  // Under a tenth of a side, the margins would leave libass's range.
  if (!t.shown.valid() || t.shown.width() < 0.1 || t.shown.height() < 0.1) {
    return refuse(RefusalCode::FieldOutOfRange, "subtitles: part of the video shown");
  }
  if (t.atlas_side < 1 || t.atlas_side > kMaxAtlasSide) {
    return refuse(RefusalCode::FieldOutOfRange, std::format("subtitles: atlas side {}", t.atlas_side));
  }
  if (!timestamp_in_range(request.pts_us)) {
    return refuse(RefusalCode::FieldOutOfRange, std::format("subtitles: pts {} µs", request.pts_us));
  }
  if (!timestamp_in_range(request.delay_us)) {
    return refuse(RefusalCode::FieldOutOfRange, std::format("subtitles: offset {} µs", request.delay_us));
  }
  return {};
}

// libass color 0xRRGGBBTT, TT the transparency, as straight opacity.
Rgba8 color_of(std::uint32_t rgbt) {
  return {.r = static_cast<std::uint8_t>(rgbt >> 24),
          .g = static_cast<std::uint8_t>(rgbt >> 16),
          .b = static_cast<std::uint8_t>(rgbt >> 8),
          .a = static_cast<std::uint8_t>(255U - (rgbt & 0xFFU))};
}

// --- Video placement ---

// Rectangle of the video in the output, aspect kept, as pl_rect2df_aspect_copy places it.
struct VideoRect {
  int width = 0;
  int height = 0;
};
// The whole video on the output, by its margins: negative on a side where a part of it is left out.
struct VideoMargins {
  int left = 0;
  int top = 0;
  int right = 0;
  int bottom = 0;
};

double pixel_aspect(const RenderTarget& target) {
  // The sources' SAR is a ratio of two positive integers (AVRational).
  constexpr double largest = std::numeric_limits<int>::max();
  return target.sample_aspect >= 1.0 / largest && target.sample_aspect <= largest ? target.sample_aspect
                                                                                  : 1.0;
}

VideoRect fit(const RenderTarget& target) {
  // The video is displayed at its display width: storage × pixel shape.
  const double shown_width = target.video_width * pixel_aspect(target);
  const double scale = std::min(static_cast<double>(target.width) / shown_width,
                                static_cast<double>(target.height) / target.video_height);
  // Bounds never inverted: validate() already refuses a null output, fit() does not assume it.
  return {
      .width = std::clamp(static_cast<int>(std::lround(shown_width * scale)), 1, std::max(target.width, 1)),
      .height = std::clamp(static_cast<int>(std::lround(target.video_height * scale)), 1,
                           std::max(target.height, 1))};
}

VideoMargins margins_of(const RenderTarget& target) {
  if (target.video_width == 0) return {};
  if (target.shown.whole()) {
    const VideoRect rect = fit(target);
    const int left = (target.width - rect.width) / 2;
    const int top = (target.height - rect.height) / 2;
    return {.left = left,
            .top = top,
            .right = target.width - rect.width - left,
            .bottom = target.height - rect.height - top};
  }
  // What is shown fits the output, centered; the rest of the video spreads around it at the same scale.
  const double width = target.video_width * pixel_aspect(target);
  const double height = target.video_height;
  const double scale = std::min(target.width / (width * target.shown.width()),
                                target.height / (height * target.shown.height()));
  const double left =
      (target.width - width * target.shown.width() * scale) / 2.0 - target.shown.left * width * scale;
  const double top =
      (target.height - height * target.shown.height() * scale) / 2.0 - target.shown.top * height * scale;
  const auto pixels = [](double value) { return static_cast<int>(std::lround(value)); };
  return {.left = pixels(left),
          .top = pixels(top),
          .right = pixels(target.width - left - width * scale),
          .bottom = pixels(target.height - top - height * scale)};
}

// --- Copying into the atlas ---

std::size_t to_size(int value) {
  return static_cast<std::size_t>(value);
}

// A row of coverages. The last one is only guaranteed over w bytes.
std::span<const unsigned char> row_of(const ass_image& image, std::size_t row) {
  return {image.bitmap + (row * to_size(image.stride)), to_size(image.w)};
}

std::size_t atlas_offset(const SubtitleAtlas& atlas, int x, int y, std::size_t row) {
  return ((to_size(y) + row) * to_size(atlas.width)) + to_size(x);
}

// Copies the coverage of each image to its packed place.
void copy_pieces(std::span<const ass_image* const> pieces, const Packing& packing, SubtitleAtlas& atlas) {
  atlas.width = packing.width;
  atlas.height = packing.height;
  atlas.pixels.assign(to_size(packing.width) * to_size(packing.height), 0);
  for (std::size_t i = 0; i < pieces.size(); ++i) {
    const ass_image& image = *pieces[i];
    for (std::size_t row = 0; row < to_size(image.h); ++row) {
      const std::size_t target = atlas_offset(atlas, packing.positions[i].x, packing.positions[i].y, row);
      std::ranges::copy(row_of(image, row), atlas.pixels.begin() + static_cast<std::ptrdiff_t>(target));
    }
  }
}

}  // namespace

// --- Creation and fonts ---

void SubtitleRenderer::Free::operator()(ass_renderer* renderer) const {
  ass_renderer_done(renderer);
}

SubtitleRenderer::SubtitleRenderer(Handle renderer, ass_library* library, RendererOptions options)
    : renderer_(std::move(renderer)), library_(library), options_(std::move(options)) {}

std::expected<SubtitleRenderer::Handle, Refusal> SubtitleRenderer::make(ass_library* library,
                                                                        const RendererOptions& options) {
  if (options.render_threads < 0 || options.render_threads > kMaxRenderThreads) {
    return refuse(RefusalCode::FieldOutOfRange,
                  std::format("subtitles: {} render threads", options.render_threads));
  }
  Handle renderer(ass_renderer_init(library));
  if (renderer == nullptr) return refuse(RefusalCode::LibassFailed, "ass_renderer_init");

  const std::string default_font = core::to_utf8(options.default_font);
  const int provider =
      options.fonts == FontProvider::System ? ASS_FONTPROVIDER_AUTODETECT : ASS_FONTPROVIDER_NONE;
  ass_set_fonts(renderer.get(), default_font.empty() ? nullptr : default_font.c_str(),
                options.default_family.c_str(), provider, nullptr, 1);
  ass_set_render_thread_count(renderer.get(), options.render_threads);
  return renderer;
}

std::expected<SubtitleRenderer, Refusal> SubtitleRenderer::create(const AssLibrary& library,
                                                                  const RendererOptions& options) {
  auto renderer = make(library.get(), options);
  if (!renderer) return std::unexpected(std::move(renderer.error()));
  return SubtitleRenderer(std::move(*renderer), library.get(), options);
}

void SubtitleRenderer::fonts_changed() {
  stale_fonts_ = rendered_;
}

std::expected<void, Refusal> SubtitleRenderer::refresh_fonts() {
  auto fresh = make(library_, options_);
  if (!fresh) return std::unexpected(std::move(fresh.error()));
  forget();
  renderer_ = std::move(*fresh);
  rendered_ = false;
  stale_fonts_ = false;
  return {};
}

// --- Configuration and reduction ---

void SubtitleRenderer::configure(const SubtitleTrack& track, const RenderTarget& target, bool use_margins) {
  ass_set_frame_size(renderer_.get(), target.width, target.height);
  const bool video_known = target.video_width != 0;
  const int storage_height = video_known ? target.video_height : target.height;
  ass_set_storage_size(renderer_.get(), video_known ? target.video_width : target.width, storage_height);
  // The screen shows the video centered, at its aspect, with black bars if the window does not have its
  // shape: libass aligns the script on it. Without these margins, it spreads the script over the whole output
  // and deduces non-square pixels (output aspect / video aspect, 0.9 in 16:10 for 16:9): letters stretch and
  // \pos signs slide out of place.
  const VideoMargins margins = margins_of(target);
  ass_set_margins(renderer_.get(), margins.top, margins.bottom, margins.left, margins.right);
  // libass then places the lines without a position on the output, not on the video.
  ass_set_use_margins(renderer_.get(), use_margins || !target.shown.whole() ? 1 : 0);
  // The script is written for the video's storage, which the screen stretches by its pixel shape: libass
  // compensates so that letters keep their proportions (1 for a square pixel). A text track (SRT, the
  // use_margins tracks) is not written for the storage: its letters stay square.
  ass_set_pixel_aspect(renderer_.get(), use_margins ? 1.0 : pixel_aspect(target));
  ass_set_font_scale(renderer_.get(), static_cast<double>(target.font_scale));
  own_colors_.clear();
  if (track.kind() == TrackKind::Text) {
    style_text_track(*track.get(), target.style);
  } else {
    style_dialogue(*renderer_, *track.get(), target.style, storage_height);
    if (target.style.on_styled) own_colors_ = {target.style.text_color, target.style.outline_color};
  }
  target_ = target;
  use_margins_ = use_margins;
  in_sync_ = false;
}

void SubtitleRenderer::place_lines(const ass_track& track, const RenderTarget& target, bool use_margins,
                                   long long now_ms) {
  double position = static_cast<double>(target.line_position) * 100.0;
  if (target.line_lift > 0.0F) {
    position = std::max(position, static_cast<double>(target.line_lift) * 100.0);
  } else if (position < 0.0) {
    const double shown = target.video_width != 0 ? fit(target).height : target.height;
    position = -std::min(-position,
                         lowest_line_position(track, now_ms, shown,
                                              use_margins || !target.shown.whole() ? target.height : shown));
  }
  ass_set_line_position(renderer_.get(), position);
}

void SubtitleRenderer::forget() {
  release();
  target_.reset();
}

void SubtitleRenderer::release() {
  current_.reset();
  rects_.clear();
  in_sync_ = false;
  refused_ = false;
  quiet_until_ms_ = -1;  // another track: the earlier quiet says nothing about it
}

RenderTarget SubtitleRenderer::shrunk(RenderTarget target, int shrink) {
  target.width = std::max(target.width / shrink, 1);
  target.height = std::max(target.height / shrink, 1);
  return target;
}

bool SubtitleRenderer::fits_unshrunk(int atlas_side) const {
  std::vector<PackSize> sizes;
  sizes.reserve(pieces_.size());
  for (const ass_image* image : pieces_)
    sizes.push_back({.width = image->w * shrink_, .height = image->h * shrink_});
  return pieces_.size() <= kMaxRectsPerFrame && pack(sizes, atlas_side).has_value();
}

Rgba8 SubtitleRenderer::shown_color(const ass_image& image) const {
  const Rgba8 color = color_of(image.color);
  // The viewer chose it on this screen: VSFilter never had it to convert.
  if (std::ranges::find(own_colors_, image.color >> 8U) != own_colors_.end()) return color;
  return vsfilter_ ? vsfilter_bt601_on_bt709(color) : color;
}

// libass compares the addresses of the images: a box it draws anew at each render (BorderStyle 4) makes the
// same line new content, whose atlas would be built and sent to the card again at each frame.
bool SubtitleRenderer::same_content() const {
  if (!in_sync_ || current_ == nullptr || pieces_.size() != rects_.size()) return false;
  for (std::size_t i = 0; i < pieces_.size(); ++i) {
    const ass_image& image = *pieces_[i];
    if (image.w != rects_[i].src.width || image.h != rects_[i].src.height ||
        shown_color(image) != rects_[i].color)
      return false;
  }
  const std::span<const std::uint8_t> atlas(current_->pixels);
  for (std::size_t i = 0; i < pieces_.size(); ++i) {
    const ass_image& image = *pieces_[i];
    for (std::size_t row = 0; row < to_size(image.h); ++row) {
      const std::size_t kept = atlas_offset(*current_, rects_[i].src.x, rects_[i].src.y, row);
      if (!std::ranges::equal(row_of(image, row), atlas.subspan(kept, to_size(image.w)))) return false;
    }
  }
  return true;
}

int SubtitleRenderer::render_pieces(const SubtitleTrack& track, long long now_ms) {
  int change = 2;
  pieces_.clear();
  for (const ass_image* image = ass_render_frame(renderer_.get(), track.get(), now_ms, &change);
       image != nullptr; image = image->next) {
    if (image->w > 0 && image->h > 0) pieces_.push_back(image);  // libass: null size, nothing to draw
  }
  return change == 2 && same_content() ? 1 : change;
}

std::unexpected<Refusal> SubtitleRenderer::refuse_content(Refusal refusal) {
  in_sync_ = true;  // libass will compare the next image with this refused content
  refused_ = true;
  return std::unexpected(std::move(refusal));
}

// --- Rendering ---

std::expected<RenderOutcome, Refusal> SubtitleRenderer::render(const SubtitleTrack& track,
                                                               const RenderRequest& request,
                                                               AtlasPool& pool) {
  if (auto valid = validate(request); !valid) return std::unexpected(std::move(valid.error()));
  if (stale_fonts_) {
    if (auto refreshed = refresh_fonts(); !refreshed) return std::unexpected(std::move(refreshed.error()));
  }
  // Like mpv: a text track (SRT) may go down into the bottom black bar, an ASS track stays on the image,
  // where its authors placed it.
  const bool use_margins = track.kind() == TrackKind::Text;
  if (!target_ || shrunk(request.target, shrink_) != *target_) shrink_ = 1;  // new request
  std::optional<SignGlide> glide;  // until the image is rendered: the track keeps the script's lines
  if (request.between && track.kind() == TrackKind::Ass) {
    const Between& pair = *request.between;
    glide.emplace(*track.get(), to_ms(pair.from_us - request.delay_us), to_ms(pair.to_us - request.delay_us),
                  pair.at, to_ms(request.pts_us - request.delay_us));
    if (glide->moves()) quiet_until_ms_ = -1;
  }
  bool may_grow = true;  // new content retries full size, once per request
  while (true) {
    auto outcome = render_at(track, request, pool, use_margins, may_grow);
    if (outcome || outcome.error().code != RefusalCode::SubtitleAtlasFull || shrink_ >= kMaxShrink)
      return outcome;
    shrink_ *= 2;
    refused_ = false;
    may_grow = false;
  }
}

namespace {
// The image of a request, without content: placed for the rendered target.
SubtitleFrame placed(const RenderRequest& request, const RenderTarget& target) {
  return {.pts_us = request.pts_us,
          .epoch = request.epoch,
          .width = target.width,
          .height = target.height,
          .line_lift = target.line_lift};
}
}  // namespace

std::expected<RenderOutcome, Refusal> SubtitleRenderer::render_at(const SubtitleTrack& track,
                                                                  const RenderRequest& request,
                                                                  AtlasPool& pool, bool use_margins,
                                                                  bool may_grow) {
  const RenderTarget target = shrunk(request.target, shrink_);
  if (target_ != target || use_margins != use_margins_) configure(track, target, use_margins);
  if (const bool vsfilter = vsfilter_converts(track.script_matrix(), request.target.video_matrix);
      vsfilter != vsfilter_) {
    vsfilter_ = vsfilter;
    in_sync_ = false;  // same coverages, other colors
  }
  // Nothing on screen at the last render, and no event starts before the requested instant.
  const ass_track* events = track.get();
  const long long now_ms = to_ms(request.pts_us - request.delay_us);
  if (events->n_events == quiet_events_ && now_ms >= quiet_from_ms_ && now_ms < quiet_until_ms_ && in_sync_)
    return placed(request, target);
  quiet_until_ms_ = -1;
  rendered_ = true;
  ++libass_calls_;
  place_lines(*events, target, use_margins, now_ms);

  const int change = render_pieces(track, now_ms);
  // The rectangles are placed for the rendered size: the display stretches them to its own.
  SubtitleFrame frame = placed(request, target);
  if (pieces_.empty()) {
    clear_screen(request.target, use_margins, track, now_ms);
    return frame;
  }
  // New content rendered reduced (the heavy drawing over, the line remains) goes back to full size if its
  // pieces, enlarged, fit in the atlas.
  if (may_grow && change == 2 && shrink_ > 1 && fits_unshrunk(request.target.atlas_side)) {
    shrink_ = 1;
    return render_at(track, request, pool, use_margins, false);
  }
  const bool unchanged = in_sync_ && change < 2;
  if (unchanged && refused_) return frame;  // refused once, when it appeared
  if (!unchanged || current_ == nullptr || pieces_.size() != rects_.size()) {
    return build(std::move(frame), pool, request.target.atlas_side);
  }
  if (change == 1) {
    for (std::size_t i = 0; i < pieces_.size(); ++i) {
      rects_[i].dst_x = pieces_[i]->dst_x;
      rects_[i].dst_y = pieces_[i]->dst_y;
    }
  }
  frame.atlas = current_;
  frame.rects = rects_;
  return frame;
}

void SubtitleRenderer::clear_screen(const RenderTarget& full, bool use_margins, const SubtitleTrack& track,
                                    long long now_ms) {
  release();
  if (shrink_ != 1) {  // the heavy moment has passed: the next subtitle at full size
    shrink_ = 1;
    configure(track, full, use_margins);
  }
  in_sync_ = true;  // libass compares the next image with an empty list, and so do we
  // The quiet lasts until the start of the next event, if none is running (a still transparent fade is).
  long long next = std::numeric_limits<long long>::max();
  bool active = false;
  const ass_track& events = *track.get();
  for (int i = 0; i < events.n_events && !active; ++i) {
    const ASS_Event& e = events.events[i];
    if (e.Start <= now_ms && now_ms < e.Start + e.Duration) active = true;
    if (e.Start > now_ms) next = std::min(next, e.Start);
  }
  if (!active) {
    quiet_from_ms_ = now_ms;
    quiet_until_ms_ = next;
    quiet_events_ = events.n_events;
  }
}

// --- Building the atlas ---

std::expected<RenderOutcome, Refusal> SubtitleRenderer::build(SubtitleFrame frame, AtlasPool& pool,
                                                              int atlas_side) {
  release();  // the current atlas first: it may be the last free one
  if (pieces_.size() > kMaxRectsPerFrame) {
    return refuse_content({RefusalCode::SubtitleAtlasFull,
                           std::format("subtitles at {} µs: {} images", frame.pts_us, pieces_.size())});
  }
  std::vector<PackSize> sizes;
  sizes.reserve(pieces_.size());
  for (const ass_image* image : pieces_) sizes.push_back({.width = image->w, .height = image->h});
  auto packing = pack(sizes, atlas_side);
  if (!packing) {
    return refuse_content(
        {packing.error().code, std::format("subtitles at {} µs: {}", frame.pts_us, packing.error().detail)});
  }

  std::unique_ptr<SubtitleAtlas> atlas = pool.take();
  if (atlas == nullptr) return WaitForAtlas{};
  copy_pieces(pieces_, *packing, *atlas);
  atlas->generation = next_atlas_generation();

  rects_.clear();
  for (std::size_t i = 0; i < pieces_.size(); ++i) {
    const ass_image& image = *pieces_[i];
    rects_.push_back({.src = {.x = packing->positions[i].x,
                              .y = packing->positions[i].y,
                              .width = image.w,
                              .height = image.h},
                      .dst_x = image.dst_x,
                      .dst_y = image.dst_y,
                      .color = shown_color(image)});
  }
  current_ = pool.share(std::move(atlas));
  in_sync_ = true;
  frame.atlas = current_;
  frame.rects = rects_;
  return frame;
}

}  // namespace kirari::subs
