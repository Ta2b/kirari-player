// OSD text rendered by libass, like the subtitles: a script with a single dialogue line, at the top left,
// rendered at the output size into an R8 atlas. The screen draws it through the same path as the subtitles.
//
// Temporary: the player's OSD will be ImGui, drawn by render (pl_dispatch_vertex).
#pragma once

#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "app/play/player/links.h"
#include "core/types.h"
#include "subs/ass_library.h"
#include "subs/atlas_pool.h"
#include "subs/subtitle_frame.h"
#include "subs/subtitle_renderer.h"
#include "subs/subtitle_track.h"

namespace kirari::app::play {

class OsdText {
 public:
  static std::expected<std::unique_ptr<OsdText>, Refusal> create();
  OsdText(const OsdText&) = delete;
  OsdText& operator=(const OsdText&) = delete;
  ~OsdText();

  // The image of the lines at the output size; only recomputed if the text or the size change. Empty: nothing
  // to draw.
  std::expected<const subs::SubtitleFrame*, Refusal> render(std::span<const std::string> lines,
                                                            OutputSize size);

 private:
  OsdText(subs::AssLibrary library, subs::SubtitleRenderer renderer);

  subs::AssLibrary library_;
  subs::SubtitleRenderer renderer_;
  std::unique_ptr<subs::AtlasPool> pool_;
  std::optional<subs::SubtitleTrack> track_;
  std::vector<std::string> lines_;
  OutputSize size_;
  subs::SubtitleFrame frame_;
  std::int64_t rendered_at_us_ = 0;  // when the displayed lines were rendered (monotonic clock)
};

// A text that changes at each frame (statistics) is only rendered again every 250 ms: the digits cannot be
// read faster, and each render costs libass and an atlas upload. A first text, a text that disappears or
// another size are rendered at once.
inline constexpr std::int64_t kOsdRefreshUs = 250'000;
bool osd_refresh_due(bool had_text, bool has_text, bool size_changed, std::int64_t since_render_us);

// The OSD's ASS script: a dialogue line of unlimited duration, at the top left, ASS special characters
// neutralised.
std::string osd_script(std::span<const std::string> lines, OutputSize size);

}  // namespace kirari::app::play
