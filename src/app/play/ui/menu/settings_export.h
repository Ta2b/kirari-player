// The settings menu's Export tab: the export's chain (the Upscaling and Interpolation tabs, taken from the
// playback settings), the resolution, the codec, the quality and the file. "Export" pushes StartExport;
// export_run.h does the rest, playback closed, then playback resumes at the same place.
#pragma once

#include <array>
#include <chrono>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "app/play/export/export_job.h"
#include "app/play/session/input.h"
#include "app/play/settings/settings.h"
#include "app/play/ui/menu/settings_panel.h"

namespace kirari::app::play {

struct ExportDraft {
  ExportJob job;
  bool chain_set = false;         // job.chain taken from playback when the tab first opens
  PlaySettings taken;             // playback's chain when job.chain was last taken from it
  std::array<char, 4096> path{};  // the file, in UTF-8, being entered (long paths)
  bool path_edited = false;       // as long as it is not, the name follows the size and the frame rate
  std::string named_for;          // the size and the frame rate of the proposed name
  std::filesystem::path source;   // the video whose chain and name the tab took
  // What the file system said about the output file: read again when the path or the codec change, or once
  // per second, not at each frame of the panel.
  struct PathCheck {
    std::filesystem::path output;
    std::filesystem::path source;
    exporter::Codec codec = exporter::Codec::Lossless;
    std::string problem;
    bool exists = false;
    std::chrono::steady_clock::time_point at{};
    bool valid = false;
  } check;
  // The Export button lives in the panel's footer, always visible whatever the page's height: the tab
  // prepares the job, the footer starts it (export_button).
  struct Ready {
    ExportJob job;
    bool replace = false;  // the file exists: the button says so
    bool blocked = true;   // path or size refused
  };
  std::optional<Ready> ready;
};

// The "Experimental" badge at the top of the tab: the export is not finished yet.
void export_experimental_note();
// The footer's button, when the Export tab is open: nothing to draw before the tab has prepared the job.
void export_button(ExportDraft& draft, std::vector<Input>& actions);
// The export's chain follows playback's until it is changed in the tab: a setting applied to playback after
// a first look at the tab is exported too.
void follow_playback(ExportDraft& draft, const PlaySettings& running);
void export_tab(ExportDraft& draft, const PlaySettings& running, const SettingsChoices& choices);

}  // namespace kirari::app::play
