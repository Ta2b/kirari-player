// A single player per settings folder. The first launch holds the channel: a named pipe under Windows
// (FILE_FLAG_FIRST_PIPE_INSTANCE, taking it is atomic), a Unix socket elsewhere. A following launch passes it
// its video, waits for its acknowledgement and closes: the video opens in the window already there, as if
// dropped on it. Two players do not write play.toml, resume.tsv and the log at the same time, nor apply the
// same update.
//
// Protocol: one UTF-8 line per file, then an empty line; the first one answers "ok", or "closing" once it
// leaves its loop: the launch then waits for the channel and takes it (mark_instance_closing). A player that
// leaves to start again answers "ok" to the end: the player that comes back opens the file
// (keep_files_for_relaunch). A file answered "ok" just before the loop's end makes the player start again on
// it (start_again_on_left_video, relaunch_target.h).
#pragma once

#include <chrono>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace kirari::app::play {

// The source (SDL_DropEvent::source) of a file coming from another launch: the window comes to the front.
inline constexpr std::string_view kForwardedDrop = "kirari-instance";
// The source of a video that waited behind a screen that opens none (DeferredDrops), once given back.
inline constexpr std::string_view kWaitedDrop = "kirari-waited";

// A launch of the user's player: files, the options of everyday use (--fullscreen, --window, --mute, --start,
// --no-resume) and the diagnostic ones (--log-debug, --debug, --sdr, --software-gpu, --no-kernel-check),
// which a second launch drops when it hands its file to the window already open. Scripted runs (--keys,
// --snapshot, --seconds), trials, tools and any other option keep their own process, except the removed ones,
// which do nothing (retired_option). A relaunched player (--relaunched=) takes the place of the one it
// replaces.
bool shares_instance(std::span<const std::string_view> args);

// The channel's name for this settings folder: stable from one version to the next (FNV-1a of its path).
std::string instance_key(const std::filesystem::path& settings_dir);

class InstanceListener;

struct InstanceClaim {
  // True: another player received the files, this launch stops there.
  bool forwarded = false;
  // The channel held by this launch, which pushes the received files into SDL's queue; null if it could not
  // be taken (the player starts anyway, without a single instance).
  std::shared_ptr<InstanceListener> listener;
  // Why the channel could not be taken: the claim comes before the log file is open, the caller writes it
  // there. Empty for a launch that has the channel or handed its files over.
  std::string alone;
};

// Takes the channel or passes files to the player holding it. channel_dir holds the Unix socket (ignored
// under Windows). Throws nothing; a system failure lets the launch start alone. take_over: a relaunched
// player (--relaunched=) replaces the one still holding the channel: a closing frozen on the GPU relaunches
// before the old process dies. It never passes it its files (the old one will disappear with them); it waits
// for the channel to be released, at most kTakeOverWait, then starts alone. The old process is gone, or
// silent, within kOldPlayerWait: a player that answers after it was launched by the user in between, and
// holds the settings folder; the relaunched one stops there too (forwarded), its window brought to the front.
inline constexpr auto kTakeOverWait = std::chrono::seconds(10);
inline constexpr auto kOldPlayerWait = std::chrono::seconds(2);
InstanceClaim claim_instance(const std::filesystem::path& channel_dir, std::string_view key,
                             const std::vector<std::string>& files, bool take_over = false);

// The player leaves its loop for good (closing, relaunch): the channel this process holds, still open until
// the teardown ends (seconds, up to a minute when it is stuck), no longer acknowledges files nobody would
// read. A following launch waits for it to go, at most kTakeOverWait, then takes the channel or starts alone.
// Nothing if this process holds no channel.
void mark_instance_closing();
// The player leaves to start again (ask_relaunch, relaunch_target.h), or will once the installation it waits
// for is over (begin_update_trial, update_trial.h): the files of other launches are kept from here on, past
// mark_instance_closing too, for the relaunched player. A launch that took the channel instead would play
// beside it.
void keep_files_for_relaunch();
// The files received that no loop will open any more, the oldest first: the drops left in SDL's queue, from
// the window or another launch, then the kept ones, without the videos that follow another one opened with
// them (opened_together.h). Both are emptied; a file that comes after is answered "closing" again.
// after_closing: only those of another launch that came once the user had closed the window. The drops on it,
// the videos that waited (kWaitedDrop) and those opened while a video was loading came first: the user has
// seen them, and closes the player all the same.
std::vector<std::string> take_left_files(bool after_closing = false);

// Puts files back into SDL's queue, like a drag and drop coming from another launch (the window comes to the
// front). False if SDL refuses one. Also used to hand back to the next loop the videos received during a wait
// that does not open them (DeferredDrops). activation_token: the Wayland activation token of the forwarding
// launch, kept for take_forwarded_activation. source: kForwardedDrop or kWaitedDrop.
bool push_forwarded_files(const std::vector<std::string>& files, std::string_view activation_token = {},
                          std::string_view source = kForwardedDrop);

// The last activation token received, emptied; empty if there is none.
std::string take_forwarded_activation();

// The files of a message (lines up to the empty line), then its optional activation token
// ("activation=<token>" after the empty line); exposed for the tests.
std::vector<std::string> instance_message_files(std::string_view message);
std::string instance_message_token(std::string_view message);
std::string instance_message(const std::vector<std::string>& files, std::string_view activation_token = {});

}  // namespace kirari::app::play
