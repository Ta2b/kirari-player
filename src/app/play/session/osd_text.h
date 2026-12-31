// OSD text rendered by libass, like the subtitles: a script with a single dialogue line, at the top left,
// rendered at the output size into an R8 atlas. The screen draws it through the same path as the subtitles.
#pragma once

#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "app/play/player/links.h"
#include "app/play/session/osd_line.h"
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

  // The image of the lines at the output size; only recomputed if the text, the size or the scale
  // change, at the pace of
  // the session (Session::refresh_osd). Empty: nothing to draw.
  std::expected<const subs::SubtitleFrame*, Refusal> render(std::span<const OsdLine> lines, OutputSize size,
                                                            float scale);

 private:
  OsdText(subs::AssLibrary library, subs::SubtitleRenderer renderer);

  subs::AssLibrary library_;
  subs::SubtitleRenderer renderer_;
  std::unique_ptr<subs::AtlasPool> pool_;
  std::optional<subs::SubtitleTrack> track_;
  std::vector<OsdLine> lines_;
  OutputSize size_;
  float scale_ = 1.0F;
  subs::SubtitleFrame frame_;
};

// The OSD's ASS script: a dialogue line of unlimited duration, at the top left, ASS special characters
// neutralised. The labels in bold, those of the sections underlined, the details indented, a gap of half a
// line before each section.
std::string osd_script(std::span<const OsdLine> lines, OutputSize size, float scale);
// The size of its text, in ASS units (ascent and descent): the interface's scale (ui_scale.h), held back in a
// window too low for every statistic.
int osd_font_size(int height, float scale);

}  // namespace kirari::app::play
