// The HDR switch of Windows, for the duration of playback (playback_hdr.h).
//
// API: DisplayConfigSetDeviceInfo with DISPLAYCONFIG_DEVICE_INFO_SET_HDR_STATE (16) since Windows 11 24H2,
// which separates HDR from advanced colour (ACM); otherwise
// DISPLAYCONFIG_DEVICE_INFO_SET_ADVANCED_COLOR_STATE (10), like Kodi (xbmc PR 26096).
#pragma once

#include "app/play/screen/playback_hdr.h"

namespace kirari::app::play {

// SET_HDR_STATE's refusal means "this Windows does not know it" (ERROR_INVALID_PARAMETER,
// ERROR_NOT_SUPPORTED): only then is the advanced colour toggle tried. Pure.
bool hdr_state_unknown(long refused);

#if defined(_WIN32)
HdrSystem windows_hdr_system();
#endif

}  // namespace kirari::app::play
