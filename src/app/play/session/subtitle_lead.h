// The container's subtitle track read ahead by a second demuxer.
//
// The source only delivers subtitles along with the video, from the keyframe of a seek: a line started before
// it would never arrive (up to 10 s lost with widely spaced keyframes), and a negative delay would read
// instants the source has not reached yet. SubtitleLead opens the file a second time, only keeps the chosen
// track in it and sends it to subs:
// - at each seek, from kSubtitlePrerollUs before the target up to kSubtitleLeadUs after it (plus |delay|),
//   then, second and at a restrained pace, from kSubtitleBackfillUs before the target up to the start of
//   this first range: the lines started well before the target and still on screen (scrolling credits, a
//   scene's sign). A range already read is not read again;
// - as long as the delay is negative, up to |delay| + kSubtitleLeadUs after the requested instant;
// - on request, up to the next line (Ctrl+right), kNextLineSearchUs further at most.
// The packets the source also delivers are duplicates the track sets aside (SubtitleTrack::add_packet). An
// external file does not need it: it is read in full.
#pragma once

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <thread>
#include <vector>

#include "subs/subs_messages.h"

namespace kirari::app::play {

inline constexpr std::int64_t kSubtitlePrerollUs = 10'000'000;    // read again before the target of a seek
inline constexpr std::int64_t kSubtitleBackfillUs = 120'000'000;  // read second, before the preroll
inline constexpr std::int64_t kSubtitleLeadUs = 1'000'000;        // read beyond the wanted instant
// Read at most to find the next line: longer than an opening without subtitles, not the end of a remux.
inline constexpr std::int64_t kNextLineSearchUs = 120'000'000;
inline constexpr std::chrono::milliseconds kSubtitleStopLimit{2000};

struct SubtitleLeadConfig {
  std::filesystem::path file;
  int reference = 0;          // the video track: its index places the file
  std::vector<int> mov_text;  // mov_text tracks, whose text follows a length
  std::shared_ptr<subs::SubsInbox> inbox;
};

class SubtitleLead {
 public:
  // The file opens in the thread, at the first need: opening playback does not wait.
  explicit SubtitleLead(SubtitleLeadConfig config);
  SubtitleLead(const SubtitleLead&) = delete;
  SubtitleLead& operator=(const SubtitleLead&) = delete;
  // Interrupts a read in progress, then waits for the thread at most kSubtitleStopLimit: beyond that, it is
  // left to its fate (abandon_thread), touching nothing but the state it shares.
  ~SubtitleLead();

  // From main. The container track whose packets are sent; nothing: none (external track).
  void select(std::optional<int> track);
  // A seek to target_us: reads the track again from kSubtitlePrerollUs before it.
  void seek(std::int64_t target_us);
  // A render request at pts_us, with the subtitle delay: a negative delay reads ahead.
  void follow(std::int64_t pts_us, std::int64_t delay_us);
  // Reads up to the first line that starts after the one shown at pts_us, with the subtitle delay.
  void find_next_line(std::int64_t pts_us, std::int64_t delay_us);

  // For the tests: packets sent to subs since the start.
  std::uint64_t sent() const;
  // For the tests: true when the thread has nothing left to read.
  bool idle() const;

 private:
  // The state the thread shares: it outlives the SubtitleLead when the thread is left to its fate (a read
  // stuck on a silent network share does not freeze the window at closing).
  struct Core;
  std::shared_ptr<Core> core_;
  std::jthread thread_;  // last: it goes when everything else exists
};

}  // namespace kirari::app::play
