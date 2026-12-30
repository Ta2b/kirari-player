// libass renderer: ass_render_frame at an output image's timestamp, at output resolution, then the ASS_Image
// list into an R8 atlas. Unchanged content reuses the previous atlas, without a new upload.
#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "core/between.h"
#include "core/shown_area.h"
#include "core/types.h"
#include "subs/ass_library.h"
#include "subs/atlas_pool.h"
#include "subs/subtitle_frame.h"
#include "subs/subtitle_style.h"
#include "subs/subtitle_track.h"
#include "subs/vsfilter_color.h"

struct ass_renderer;
struct ass_image;
struct ass_library;

namespace kirari::subs {

// --- Renderer options ---

inline constexpr int kMaxTargetSide = 16384;
inline constexpr int kMaxRenderThreads = 64;

enum class FontProvider : std::uint8_t {
  System,  // fontconfig, CoreText or DirectWrite, depending on the system
  None,    // only the attached fonts and default_font
};

// A font shipped with the player, attached to the libass library before the renderer.
struct BundledFont {
  std::string_view name;            // file name, for libass's log
  std::span<const std::byte> data;  // lives as long as the program
};

// A font the ASS scripts ask for and the system does not have, replaced in their styles by a shipped font.
// Without this, fontconfig gives the desktop font (DejaVu Sans, Noto Sans): Trebuchet MS, the subtitle font
// of Crunchyroll and ADN, is missing from every Linux.
struct FontSubstitute {
  std::string family;       // as the styles name it, case-insensitive
  std::string replacement;  // an attached font (bundled)
  double scale_x = 1.0;     // widening of the replacement, to keep the line length
  // A font attached to the container whose file name starts with this prefix (case-insensitive) brings the
  // requested font: the track keeps it.
  std::string attachment_prefix;
};

struct RendererOptions {
  FontProvider fonts = FontProvider::System;
  std::string default_family = "sans-serif";
  std::filesystem::path default_font;       // optional: explicit fallback font
  int render_threads = 1;                   // libass threads: 1 none, 0 automatic, at most 64
  std::vector<BundledFont> bundled;         // attached at creation (SubsWorker::create)
  std::vector<FontSubstitute> substitutes;  // applied to each chosen ASS track (SubsWorker)
};

// --- Target and request ---

// Output resolution, storage size of the source video for the aspect and the blur scale
// (ass_set_storage_size), and video matrix for VSFilter colors (vsfilter_color.h).
struct RenderTarget {
  int width = 0;
  int height = 0;
  int video_width = 0;  // 0: unknown, the output serves as storage
  int video_height = 0;
  double sample_aspect = 1.0;  // pixel shape of the video (SAR): the screen stretches it at display
  // The part of the video on screen: signs stay on what they cover, and the dialogue the script puts in a
  // black bar left out comes back on the picture.
  ShownArea shown;
  std::optional<VideoMatrix> video_matrix;  // nullopt: unknown, script colors as is
  // Font scale (ass_set_font_scale, like mpv's sub-scale): kMinFontScale to kMaxFontScale.
  float font_scale = 1.0F;
  // Share of the height (0 to kMaxLineLift) by which bottom dialogue rises, to pass above the player's bar
  // (ass_set_line_position, like mpv's sub-pos): libass only moves events without an explicit position, each
  // one whole. A \pos or \move sign stays on its signboard.
  float line_lift = 0.0F;
  // Where the viewer wants the bottom dialogue, as a share of the height: above the script's place, or under
  // it when negative (kMinLinePosition to kMaxLineLift), never past the bottom of the picture (the signs
  // stay, as for line_lift). The higher of the two counts: a line already above the bar does not rise again
  // for it.
  float line_position = 0.0F;
  SubtitleStyle style;
  // Largest side of an atlas: what the textures of the card that draws it allow, kMaxAtlasSide at most.
  int atlas_side = kGuaranteedAtlasSide;
  friend bool operator==(const RenderTarget&, const RenderTarget&) = default;
};

inline constexpr float kMinFontScale = 0.25F;
inline constexpr float kMaxFontScale = 4.0F;
inline constexpr float kMaxLineLift = 0.5F;
inline constexpr float kMinLinePosition = -0.2F;

struct RenderRequest {
  std::int64_t pts_us = 0;
  std::uint32_t epoch = 0;
  // Subtitle delay: libass reads instant pts_us − delay_us; > 0, they come later.
  std::int64_t delay_us = 0;
  // An interpolated picture: the signs placed source by source follow it (sign_glide.h).
  std::optional<Between> between = std::nullopt;
  RenderTarget target;
};

// New content, and all atlases are in flight: call render() again after a return.
struct WaitForAtlas {};
using RenderOutcome = std::variant<SubtitleFrame, WaitForAtlas>;

// --- The renderer ---

class SubtitleRenderer {
 public:
  static std::expected<SubtitleRenderer, Refusal> create(const AssLibrary& library,
                                                         const RendererOptions& options);

  // Refused: target or timestamp out of range (FieldOutOfRange), content beyond the bounded atlas or
  // kMaxRectsPerFrame (SubtitleAtlasFull). Refused content is refused once: as long as libass renders it
  // unchanged or only moved, the following images are empty, without a new refusal.
  std::expected<RenderOutcome, Refusal> render(const SubtitleTrack& track, const RenderRequest& request,
                                               AtlasPool& pool);

  // On a track change, before its first render: the current atlas is released, and the style and the units of
  // the next track are given to libass again.
  void forget();

  // A font was just attached. libass caches each family already looked up, not found or replaced included: if
  // the renderer has already rendered, it is recreated before the next render.
  void fonts_changed();

  // Calls to libass since creation (a screen without events costs none).
  std::uint64_t libass_calls() const { return libass_calls_; }
  // The reduction factor of the current render (1: full size). The worker logs it.
  int shrink() const { return shrink_; }

 private:
  struct Free {
    void operator()(ass_renderer* renderer) const;
  };
  using Handle = std::unique_ptr<ass_renderer, Free>;
  static std::expected<Handle, Refusal> make(ass_library* library, const RendererOptions& options);
  SubtitleRenderer(Handle renderer, ass_library* library, RendererOptions options);
  std::expected<void, Refusal> refresh_fonts();
  void configure(const SubtitleTrack& track, const RenderTarget& target, bool use_margins);
  // The dialogue's place at now_ms: line_lift and line_position.
  void place_lines(const ass_track& track, const RenderTarget& target, bool use_margins, long long now_ms);
  // The last content is released: what libass renders next is new.
  void release();
  std::expected<RenderOutcome, Refusal> render_at(const SubtitleTrack& track, const RenderRequest& request,
                                                  AtlasPool& pool, bool use_margins, bool may_grow);
  // The pieces of the last reduced render, enlarged by shrink_, would fit in an atlas.
  bool fits_unshrunk(int atlas_side) const;
  // The color of a piece on screen, converted like VSFilter if the track asks for it, except the viewer's
  // own.
  Rgba8 shown_color(const ass_image& image) const;
  // The pieces are those of current_ and rects_, wherever they are on screen.
  bool same_content() const;
  // Renders into pieces_ and says what changed. 0: same images; 1: same coverages, moved; 2: new content.
  int render_pieces(const SubtitleTrack& track, long long now_ms);
  // Nothing on screen: back to full size (`full`) and a quiet window until the next event.
  void clear_screen(const RenderTarget& full, bool use_margins, const SubtitleTrack& track, long long now_ms);
  static RenderTarget shrunk(RenderTarget target, int shrink);
  static constexpr int kMaxShrink = 4;
  std::expected<RenderOutcome, Refusal> build(SubtitleFrame frame, AtlasPool& pool, int atlas_side);
  std::unexpected<Refusal> refuse_content(Refusal refusal);

  Handle renderer_;
  ass_library* library_;  // the library outlives the renderer
  RendererOptions options_;
  bool rendered_ = false;               // ass_render_frame called since the renderer's creation
  bool stale_fonts_ = false;            // to recreate before the next render
  std::optional<RenderTarget> target_;  // configured in libass: the request, reduced by shrink_
  // Render reduction (1, 2, 4): an instant that does not fit in the atlas (full-screen drawings in 4K) is
  // rendered smaller, then stretched at display, rather than dropped. Goes back to 1 when the screen empties,
  // the request changes or new content fits at full size.
  int shrink_ = 1;
  bool use_margins_ = false;              // ass_set_use_margins of the last configuration
  std::vector<const ass_image*> pieces_;  // visible images of the last ass_render_frame
  // Last content built. in_sync_: it matches the last ass_render_frame, whose next image libass compares.
  // refused_: this content was refused.
  std::shared_ptr<const SubtitleAtlas> current_;
  std::vector<SubtitleRect> rects_;
  bool in_sync_ = false;
  bool refused_ = false;
  std::vector<std::uint32_t> own_colors_;  // 0xRRGGBB, those of the viewer's style on a styled track
  bool vsfilter_ = false;                  // colors converted like VSFilter, for the current track and target
  // After an empty render, no event before quiet_until_ms_ (track of quiet_events_ events): the instants of
  // [quiet_from_ms_, quiet_until_ms_) are empty without calling libass.
  long long quiet_from_ms_ = 0;
  long long quiet_until_ms_ = -1;
  int quiet_events_ = -1;
  std::uint64_t libass_calls_ = 0;
};

}  // namespace kirari::subs
