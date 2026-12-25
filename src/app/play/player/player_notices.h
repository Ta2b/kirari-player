// The notices shown on the video or on the home screen after a relaunch or a replaced engine, and the engine
// offered on a new card.
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>

#include "app/play/i18n/i18n.h"
#include "app/play/player/options.h"
#include "app/play/player/relaunch_target.h"
#include "app/play/ui/first_run.h"
#include "chain/plan/gpu_facts.h"
#include "core/engines.h"
#include "core/settings.h"
#include "core/types.h"

namespace kirari::app::play {

// The notice of a relaunch after a GPU loss comes from --relaunched=, which the relaunched player always
// receives, even without relaunch.txt (loss on the home screen or the engines screen, full disk): on the
// reopened video, otherwise on the home screen (added to problem).
i18n::Translated relaunch_notice(const PlayOptions& options, const std::optional<RelaunchTarget>& reopened,
                                 bool video_reopens, std::string& problem);

// The chosen engine replaced at opening; a driver too old is said as such. Empty when the rendering card is
// not one for it (offered_engines): nothing is missing.
i18n::Translated fallback_notice(std::optional<RefusalCode> passed_over, std::optional<core::EngineId> wanted,
                                 std::optional<core::EngineId> in_use, bool tensor_cores);

// CUDA is chosen and the machine has an RTX, but another card renders: stronger, the player preferred it, or
// the user picked it. Said once per rendering card (notices.toml), with where to change it.
i18n::Translated idle_rtx_notice(const std::filesystem::path& notices, const GpuFacts& gpu,
                                 std::span<const std::string> cards, const EnginesHere& here,
                                 const core::Settings& engines);

// CUDA offered on a card that arrived after the engine was chosen: the assistant only presents the engines at
// the first launch, and Vulkan would play for good without a word. Once per card (notices.toml), whatever the
// answer; the engine only changes from the Backend box. Empty for whoever had CUDA at hand and kept Vulkan.
i18n::Translated engine_offer(const std::filesystem::path& notices, const GpuFacts& gpu,
                              const EnginesHere& here, const core::Settings& engines);

// The playback waits for a read of the file that has lasted wait_us: said past two seconds, when the frames
// decoded ahead have run out. The cause is not known here: a disk or a network share that does not answer, a
// download without its index, a hole to cross.
std::optional<i18n::Translated> slow_file_notice(std::int64_t wait_us);

}  // namespace kirari::app::play
