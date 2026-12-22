// Probing a video before playing it: the video track the source will choose, read ahead (its size fixes the
// engine and the ring), off the window's thread and bounded.
#pragma once

#include <chrono>
#include <expected>
#include <filesystem>
#include <optional>

#include "app/play/player/pumped_task.h"
#include "core/types.h"
#include "media/track.h"

namespace kirari::app::play {

class PlaceboScreen;
class PlayerUi;

// A network share that no longer answers returns after this delay, with a reason.
inline constexpr auto kProbeLimit = std::chrono::seconds(20);

// On the calling thread: a missing file (kFileMissingKey) or a folder (kFolderKey), refused before the
// demuxer, whose error would not tell them apart.
std::expected<void, Refusal> check_video_path(const std::filesystem::path& file);

// On the calling thread: check_video_path, then the demuxer opened, the video track chosen, and the early
// refusals (Dolby Vision 5, audio only, a format the chain would refuse).
std::expected<media::TrackInfo, Refusal> probe_once(const std::filesystem::path& file);

// probe_once on a thread, bounded to kProbeLimit; window_open: the window is pumped and can close.
std::expected<media::TrackInfo, Refusal> probe_video(const std::filesystem::path& file, bool window_open);

// The probe of the file given at launch starts before the window opens, then is waited for once the window is
// open (finish_given_probe), pumped: a file on a NAS or a sleeping disk does not leave up to 20 s with
// nothing on screen. Nothing if the thread is refused: the probe then happens at the first video.
using GivenProbe = PumpedTask<media::TrackInfo>;
std::optional<GivenProbe> start_given_probe(const std::filesystem::path& file);
std::expected<media::TrackInfo, Refusal> finish_given_probe(GivenProbe& probe);

// Wait for the probe with the window open, then pass its track or its refusal to the home screen. False if
// the window was closed during the wait.
bool settle_given_probe(std::optional<GivenProbe>& probe, PlaceboScreen& screen, PlayerUi& ui,
                        const std::filesystem::path& file, std::optional<media::TrackInfo>& given,
                        std::optional<Refusal>& unreadable_why);

}  // namespace kirari::app::play
