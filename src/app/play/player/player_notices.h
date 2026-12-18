// The notices shown on the video or on the home screen after a relaunch or a replaced engine.
#pragma once

#include <optional>
#include <string>

#include "app/play/i18n/i18n.h"
#include "app/play/player/options.h"
#include "app/play/player/relaunch_target.h"
#include "core/engines.h"
#include "core/types.h"

namespace kirari::app::play {

// The notice of a relaunch after a GPU loss comes from --relaunched=, which the relaunched player always
// receives, even without relaunch.txt (loss on the home screen or the engines screen, full disk): on the
// reopened video, otherwise on the home screen (added to problem).
i18n::Translated relaunch_notice(const PlayOptions& options, const std::optional<RelaunchTarget>& reopened,
                                 bool video_reopens, std::string& problem);

// The chosen engine replaced at opening; a driver too old is said as such.
i18n::Translated fallback_notice(std::optional<RefusalCode> passed_over, core::EngineId wanted,
                                 core::EngineId in_use);

}  // namespace kirari::app::play
