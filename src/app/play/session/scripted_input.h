// The --keys trial inputs: keys and mouse pushed into the SDL event queue, like the real keyboard and mouse;
// and "export", the export started without a click in the Export tab.
#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include <SDL3/SDL_video.h>

#include "app/play/export/export_job.h"
#include "media/track.h"

namespace kirari::app::play {

// "mouse=XxY" or "click=XxY": the point of the window, in fractions of its size.
std::optional<std::pair<float, float>> mouse_point(std::string_view text);
// A key ("space", "ctrl+2"), or the mouse moved ("mouse=XxY") or clicked ("click=XxY"), or a file dropped on
// the window ("drop=PATH"), or the window resized ("size=WxH", in window pixels); an unknown key is reported
// in the log and ignored.
void press(const std::string& name, SDL_Window* window);
// "export" or "export=FILE.mkv": the export of the current chain (running), in very high quality HEVC at the
// output size, to FILE or the name proposed next to the source (default_export_path); nothing for a key.
// "export-lossless[=FILE]": likewise, in lossless FFV1.
std::optional<ExportJob> scripted_export(std::string_view name, const PlaySettings& running,
                                         const media::TrackInfo& video, const std::filesystem::path& source);

}  // namespace kirari::app::play
