// The HDR switch of KDE Plasma 6, for the duration of playback (playback_hdr.h), through kscreen-doctor, the
// command KDE installs with its display settings: `--json` reads the outputs, `output.DP-2.hdr.enable`
// switches. HDR alone leaves the picture washed out (KDE bug 494157): the wide color gamut goes with it, as
// the box of the display settings does, and comes back off only if it was off before.
//
// KWin writes the state in its file: a screen left on by a crash is still on at the next login.
#pragma once

#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "app/play/screen/playback_hdr.h"

namespace kirari::app::play {

// HdrScreen::before for a screen whose wide color gamut was already on in SDR.
inline constexpr std::string_view kKwinWasWide = "wide";

// This connector's output in kscreen-doctor's JSON; `supported` when KDE gives it an "hdr" key, which it only
// writes for a screen that can do it. Nothing without the output. Pure.
std::optional<HdrScreen> kwin_hdr_screen(std::string_view json, std::string_view connector);

// kscreen-doctor's arguments that switch the screen; empty for a screen that is not KWin's. Pure.
std::vector<std::string> kwin_hdr_args(const HdrScreen& screen, bool on);

// kscreen-doctor with these arguments: its output, nothing if it does not run or fails.
using KscreenDoctor = std::function<std::optional<std::string>(const std::vector<std::string>& args)>;

// The switch through this command; empty (no function) without it.
HdrSystem kwin_hdr_system(const KscreenDoctor& doctor);
HdrSystem kwin_hdr_system();

}  // namespace kirari::app::play
