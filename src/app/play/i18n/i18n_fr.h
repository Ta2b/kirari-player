// The interface's French tables, one per area (i18n_fr_*.cpp); french_entries() (i18n.h) gathers them.
#pragma once

#include <span>

#include "app/play/i18n/i18n.h"

namespace kirari::app::play::i18n {

std::span<const Entry> french_player();    // playback bar, tracks, notifications
std::span<const Entry> french_settings();  // settings pages
std::span<const Entry> french_image();     // Video > Upscaling and Interpolation
std::span<const Entry> french_system();    // Export, engines, application, updates, configuration
std::span<const Entry> french_wizard();    // first-launch wizard, engines screen
std::span<const Entry> french_visible();   // Performance mode preparation, screen, engines, errors
std::span<const Entry> french_stats();     // on-screen statistics, export, home
std::span<const Entry> french_sound();     // Audio: output, delay, synchronization
std::span<const Entry> french_menu();      // the settings menu: tooltips, boxes, panel footer
std::span<const Entry> french_messages();  // default player, updates, benchmark, engine installation

}  // namespace kirari::app::play::i18n
