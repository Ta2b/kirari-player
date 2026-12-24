// The shot pre-analysis: a second decoding of the file being played, video only, in the background and ahead
// of playback. Each image is measured on a reduced grid (media/shot_cutter.h), the video cut into shots, and
// the finished shots written into a ShotTimeline the grade reads.
//
// Decoding by NVDEC at reduced size (256 × 144, --probe-nvdec, the default; a decoder separate from
// playback's), or in software at full size when NVDEC does not take the format (10-bit H.264) or is missing.
// The analysis runs at full speed up to a few seconds ahead, then at a few times real time, and waits when it
// is far enough ahead. An export, which has no playhead, asks for the whole video at full speed (hurry).
#pragma once

#include <chrono>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "core/frame.h"
#include "core/types.h"
#include "media/demuxer.h"
#include "media/shot_cutter.h"
#include "media/shot_timeline.h"

namespace kirari::media {

// The measurements of an image decoded in host memory (Nv12, Yuv420p, P010, Yuv420p10; BT.601, BT.709 or
// BT.2020; SDR, PQ or HLG): the grid of kernels/spec/frame_stats.h, outside black bars, measured by
// kernels/ref/frame_stats.h. FormatUnsupported refusal for another format or outside host memory. luma: if
// given, the BT.709 luma of the grid points (kGridW × kGridH, encoded R'G'B', 0 to 1), for the shot's rhythm
// (media/shot_rhythm.h).
std::expected<ShotFrame, Refusal> measure_frame(const DecodedFrame& frame,
                                                std::vector<float>* luma = nullptr);

struct ShotProbeOptions {
  // Software decoding threads; 0: half the cores, 2 to 4 (background_decoder_threads). Reduced NVDEC only
  // takes one.
  int threads = 0;
  std::int64_t lead_us = 180'000'000;  // lead beyond which the analysis waits
  // The pace beyond pace_after_us of lead: pace times real time (0: full speed up to lead_us).
  double pace = 4.0;
  std::int64_t pace_after_us = 20'000'000;
  std::int64_t skip_known_us = 5'000'000;  // already analyzed zone longer than this: skipped
  // --probe-nvdec: the images decoded by NVDEC at this size (DecoderOptions::cuvid_resize); empty, or for a
  // track in fields: the software decoder at full size.
  std::string cuvid_resize;
  // On the analysis thread, before it: the part of the video already known (the cache). True if the video is
  // known whole: nothing is analyzed. Reading the cache thus leaves the window thread (a sleeping disk would
  // delay the opening there).
  std::function<bool(ShotTimeline&)> preload;
  // On the analysis thread, when it stops (stop requested, refusal): the part done, to keep in the cache.
  // complete: the video is analyzed whole, without refusal. Writing thus leaves the window thread.
  std::function<void(const ShotTimeline&, bool complete)> on_stop;
  // The thread of an analysis that does not stop within stop_limit at destruction (a read stuck on a silent
  // network share, which FFmpeg's interrupt flag does not reach) is handed to abandon; it only touches the
  // state it shares (the timeline included). stopped says whether it has finished. Destruction only waits for
  // the end of the analysis, not on_stop; a thread still in on_stop (writing the cache, with its fsync) is
  // likewise handed to abandon, without waiting. Empty: destruction waits for the thread.
  std::function<void(std::jthread thread, std::function<bool()> stopped)> abandon;
  std::chrono::milliseconds stop_limit{2000};
  // For the tests: the reads of the file as first opened that fail (Demuxer::fail_reads).
  ReadFault read_fault;
};
inline constexpr const char* kProbeCuvidSize = "256x144";

class ShotProbe {
 public:
  // Analyzes file from start_us into timeline, which the analysis shares.
  static std::unique_ptr<ShotProbe> start(std::filesystem::path file, std::shared_ptr<ShotTimeline> timeline,
                                          std::int64_t start_us, ShotProbeOptions options = {});

  ShotProbe(const ShotProbe&) = delete;
  ShotProbe& operator=(const ShotProbe&) = delete;
  ShotProbe(ShotProbe&&) = delete;
  ShotProbe& operator=(ShotProbe&&) = delete;
  // Requests the stop and waits for the end of the analysis: at most stop_limit if abandon is given
  // (ShotProbeOptions), without waiting for on_stop.
  ~ShotProbe();

  // The displayed instant: the analysis aligns its lead on it.
  void set_playhead(std::int64_t us);
  // For who reads the whole video at once (an export): neither lead nor pace, the analysis runs to its end at
  // full speed. Off: the playhead rules again.
  void hurry(bool on);
  // A playback jump: the analysis starts again from at_us, unless that place is already analyzed.
  void seek(std::int64_t at_us);
  // The analysis reached the end of the file, or stopped on a refusal (failure()): for good, unless it is
  // `recoverable`, a file that no longer answers or that refused a jump. The next jump then opens it again.
  bool finished() const;
  // Finished without a refusal. Not finished() then failure(): the analysis can be lost, or start again,
  // between the two.
  bool reached_end() const;
  std::optional<Refusal> failure() const;
  // The last measured image; -1 while the file does not answer.
  std::int64_t frontier_us() const;
  // The end of the file: the container's duration, then the end reached; 0 as long as neither is known.
  std::int64_t duration_us() const;

  struct State;  // the state the thread shares (shot_probe.cpp)

 private:
  explicit ShotProbe(std::shared_ptr<State> state);
  std::shared_ptr<State> state_;
  std::jthread thread_;
};

}  // namespace kirari::media
