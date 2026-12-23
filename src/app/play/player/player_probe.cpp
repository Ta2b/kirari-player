// Probing a video before playing it: the contract is in player_probe.h; here, the early refusals (audio only,
// Dolby Vision 5, a format the chain would refuse).
#include "app/play/player/player_probe.h"

#include <format>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

#include <SDL3/SDL_video.h>

#include "app/play/i18n/i18n.h"
#include "app/play/player/player_engines.h"
#include "app/play/player/source_return.h"
#include "app/play/screen/placebo_screen.h"
#include "app/play/ui/recent_list.h"
#include "app/play/ui/ui.h"
#include "app/play/ui/visible_error.h"
#include "core/log.h"
#include "core/utf8_path.h"
#include "media/demuxer.h"
#include "media/selection.h"
#include "media/signalled_color.h"
#include "media/telecine.h"

namespace kirari::app::play {

std::expected<void, Refusal> check_video_path(const std::filesystem::path& file) {
  std::error_code error;
  const std::filesystem::file_status status = std::filesystem::status(file, error);
  std::string_view key;
  if (status.type() == std::filesystem::file_type::not_found) key = kFileMissingKey;
  if (status.type() == std::filesystem::file_type::directory) key = kFolderKey;
  if (key.empty()) return {};  // anything else is for the demuxer to say
  return std::unexpected(Refusal{.code = RefusalCode::MediaUnreadable,
                                 .detail = std::format("{}: {}", core::to_utf8(file), key),
                                 .key = std::string(key)});
}

// The video track the source will choose, read ahead: its size fixes the engine and the ring.
std::expected<media::TrackInfo, Refusal> probe_once(const std::filesystem::path& file) {
  if (auto readable = check_video_path(file); !readable) return std::unexpected(std::move(readable.error()));
  auto demuxer = media::Demuxer::open(file, {.attachments = false});
  if (!demuxer) return std::unexpected(std::move(demuxer.error()));
  const media::TrackChoice choice = media::choose_tracks(demuxer->tracks(), {});
  if (!choice.video) {
    // An audio-only file is said as such, not as a damaged file.
    Refusal refusal{RefusalCode::TrackUnavailable, std::format("{}: no video track", core::to_utf8(file))};
    if (choice.audio) refusal.key = kAudioOnlyKey;
    return std::unexpected(std::move(refusal));
  }
  const media::TrackInfo& video = *demuxer->track(*choice.video);
  // Profile 5 has no HDR10 or SDR base layer (IPTPQc2); profiles 7 and 8 are read through their base layer,
  // without the dynamic metadata.
  if (video.dolby_vision_profile == 5) {
    Refusal refusal{RefusalCode::FormatUnsupported,
                    std::format("{}: Dolby Vision profile 5", core::to_utf8(file))};
    refusal.key = kDolbyVision5Key;
    return std::unexpected(std::move(refusal));
  }
  // A format or a colour the chain would refuse is said here, before building the chain.
  if (std::optional<Refusal> unreadable = media::unreadable_video(video)) {
    if (unreadable->code == RefusalCode::DecoderUnavailable) unreadable->key = kVideoCodecKey;
    unreadable->detail = std::format("{}: {}", core::to_utf8(file.filename()), unreadable->detail);
    return std::unexpected(std::move(*unreadable));
  }
  if (video.dolby_vision_profile > 0)
    log_channel("app")->info("Dolby Vision profile {}: read through its base layer, without RPU",
                             video.dolby_vision_profile);
  media::settle_color(*demuxer, *choice.video);   // the chain and the screen are built for this colour
  media::settle_fields(*demuxer, *choice.video);  // and the chain for this rate
  return video;
}

std::expected<media::TrackInfo, Refusal> probe_video(const std::filesystem::path& file, bool window_open) {
  return run_pumped_for<media::TrackInfo>("probe", kProbeLimit, window_open,
                                          [file] { return probe_once(file); });
}

std::optional<GivenProbe> start_given_probe(const std::filesystem::path& file, RelaunchedFor relaunched) {
  const std::chrono::seconds patience =
      relaunched == RelaunchedFor::None ? std::chrono::seconds{0} : kSourceReturnLimit;
  std::stop_source given_up;
  auto started =
      PumpedTask<media::TrackInfo>::start("probe", true, [file, patience, stop = given_up.get_token()] {
        return read_until_back(patience, stop, [&file] { return probe_once(file); });
      });
  if (!started) {
    log_channel("app")->warn("{}; probed at opening", started.error().detail);
    return std::nullopt;
  }
  return GivenProbe(std::move(*started), std::move(given_up));
}

std::expected<media::TrackInfo, Refusal> finish_given_probe(GivenProbe& probe) {
  return probe.task.wait(kProbeLimit, true, true);
}

// The probe of the given file, waited for with the window open. False: the window was closed during the wait.
// Read, the window's title names the file; unreadable, the reason goes to the home screen.
bool settle_given_probe(std::optional<GivenProbe>& probe, PlaceboScreen& screen, PlayerUi& ui,
                        const std::filesystem::path& file, std::optional<media::TrackInfo>& given,
                        std::optional<Refusal>& unreadable_why) {
  if (!probe) return true;
  show_loading(screen, ui, i18n::ui_tr("Loading"));
  auto video = finish_given_probe(*probe);
  probe.reset();
  if (!video && video.error().code == RefusalCode::Cancelled) return false;
  if (video) {
    given = std::move(*video);
    SDL_SetWindowTitle(screen.window(), std::format("Kirari Player — {}", recent_title(file)).c_str());
    ui.set_title(recent_title(file));
    return true;
  }
  // Launched from the file manager ("Open with"), without a terminal: a silent refusal would say nothing. The
  // home screen opens with the reason.
  log_channel("app")->warn("{}", video.error().detail);
  unreadable_why = std::move(video.error());
  return true;
}

}  // namespace kirari::app::play
