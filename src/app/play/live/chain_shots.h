// Shot pre-analysis in playback (media/shot_probe.h): started when a video opens with the grade, it survives
// the chain's reopenings and the following videos; the grade (chain_hdr.cpp, grade_tick) reads in it the
// light of the upcoming frame's shot. A video analysed whole goes to the cache (media/shot_cache.h), only the
// video being played is analysed.
#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "app/play/settings/settings.h"
#include "core/ring.h"
#include "media/shot_probe.h"
#include "media/shot_timeline.h"
#include "media/track.h"
#include "render/grade_params.h"

namespace kirari::app::play {

struct Chain;
class LiveSettings;  // chain/run/live_settings.h

// --- The analysis of a video ---

// A video and its analysis. Replaced or destroyed on the way, its analysis stops and what it did goes to the
// cache, marked incomplete: the next opening of the video resumes it.
struct ShotJob {
  std::filesystem::path cache_dir;  // empty: no cache
  std::filesystem::path file;
  // What the analysis thread read from the cache before analysing: the video's fingerprint, and whether it
  // was there whole. Read by the window's thread once `read` is raised, and shared with the next analysis of
  // the video from then on only (start_probe).
  struct Cache {
    std::string key;
    std::atomic<bool> read{false};
    std::atomic<bool> complete{false};
    // Kept whole in the cache by keep_if_done: stopping the analysis no longer writes its part there.
    std::atomic<bool> kept{false};
  };
  std::shared_ptr<Cache> cache;
  // Shared with the analysis thread, which can outlive it.
  std::shared_ptr<media::ShotTimeline> timeline;
  std::unique_ptr<media::ShotProbe> probe;
  // The analysis's decoding path (media/shot_cache.h).
  std::uint32_t variant = 0;
  bool complete = false;  // known whole: read from the cache, or analysed to the end and kept

  ShotJob() = default;
  ShotJob(const ShotJob&) = delete;
  ShotJob& operator=(const ShotJob&) = delete;
  ShotJob(ShotJob&& other) noexcept = default;
  ShotJob& operator=(ShotJob&& other) noexcept;
  ~ShotJob();
  // Stops the analysis; its thread keeps what it did in the cache, if the video is not there whole
  // (ShotProbeOptions::on_stop), without holding up the window's thread.
  void retire() noexcept;
};

class LatestWriter;  // latest_writer.h

// What lives from one video to the next (the player): the cache and the video being played.
struct ShotWork {
  std::filesystem::path cache_dir;  // empty: no cache
  media::ShotProbeOptions probe;    // the analysis's settings (--probe-nvdec: cuvid_resize)
  bool shot_plan = false;  // --shot-plan: the shot-by-shot Auto reads the rhythm of the shots (shot_plan.h)
  ShotJob current;
  // The playback's write thread: the cache of complete shots is written there. Null: in place.
  LatestWriter* writer = nullptr;
};

struct GpuFacts;     // chain/plan/gpu_facts.h
struct PlayOptions;  // options.h
// What the player keeps from one video to the next, according to its options. A calibration run (--bench-out)
// does not use it: the pre-analysis's decoding bursts would distort the machine's measurement. gpu: the
// rendering card; NVDEC is only asked of an NVIDIA one.
ShotWork shot_work(std::filesystem::path cache_dir, const PlayOptions& options, const GpuFacts& gpu);

// What the opening knows of the output: an HDR source (PQ, HLG), an HDR output. And of the video: its fields,
// for the cache's variant (null: none).
struct ShotOutput {
  bool source_hdr = false;
  bool hdr_output = false;
  const media::TrackInfo* video = nullptr;
};
// Whether anything reads the shots at this output: the flash limiter, the interpolation (its cuts), the grade
// of an SDR source in SDR output, the shot-by-shot Auto (--shot-plan).
bool wants_shots(const PlaySettings& settings, const ShotOutput& output, bool shot_plan = false);
// When a chain opens: takes the video back from the cache, or starts the analysis (from the kept part); keeps
// it for the same file; nothing if neither the grade nor interpolation read its shots (the analysis in
// progress stops). The grade of an HDR source (PQ, HLG) without native HDR grade reads none; in HDR output,
// the grade only reads the dangerous flashes.
void open_shots(ShotWork& work, const std::filesystem::path& file, const PlaySettings& settings,
                std::int64_t start_us, const ShotOutput& output = {});
// The same, before preparing the engines: at the output the chain will take (system_hdr, except sdr; in HDR
// output, nothing without the flash limiter).
void open_shots_early(ShotWork& work, const std::filesystem::path& file, PlaySettings settings,
                      std::int64_t start_us, const media::TrackInfo& video, std::optional<double> peak_seen,
                      bool sdr);

// The cache: to call on each round, without effect most of the time.
void tend_shots(ShotWork& work);

// --- The whole video, for an export ---

// An export has no playhead: the analysis of the file, taken over from playback or from the cache, otherwise
// started, runs to its end at full speed. The next open_shots gives it back to a playhead.
void open_whole_shots(ShotWork& work, const std::filesystem::path& file, const media::TrackInfo& video);
// Nothing more to expect: known whole, or stopped on a refusal. Keeps the finished analysis in the cache.
bool shots_settled(ShotWork& work);
// The part of the video the running analysis has cut into shots, from 0 to 1; nothing if its duration is not
// known.
std::optional<float> shots_share(const ShotWork& work);
// The shots known of the file; null if none.
std::shared_ptr<const std::vector<media::Shot>> known_shots(const ShotWork& work,
                                                            const std::filesystem::path& file);
// The shots given to a chain: its cuts (cut_book.h) and, under --shot-plan, the choices of the shot-by-shot
// Auto (shot_plan.h).
void give_shots(LiveSettings& live, std::shared_ptr<const std::vector<media::Shot>> shots, bool shot_plan);

// --- The shot of the upcoming frame ---

// The shot of the frame following the last prepared one, if it is analysed: its light and its number (it
// changes at each cut). Also keeps the analysis in step with playback (advance, jumps). Only the light serves
// the grade, not the shot's gamma statistics.
struct ShotScene {
  render::SceneLight light;  // for the three-pass grade (render/grade_params.h)
  std::uint64_t serial = 0;
  bool fade = false;
  // A pre-analysis shot: its bounds, and whether it starts at a real cut. False at the point where an
  // analysis resumes (a jump, a resume): the shot before is the same real shot.
  std::int64_t start_us = 0;
  std::int64_t end_us = 0;
  bool cut_before = true;
  // A pre-analysis shot, with fixed values; false for a scene seen at ingestion, whose average moves at each
  // frame.
  bool planned = false;
};
// shot follows without a real cut the shot the grade was following, ended at previous_end_us (-1: none),
// within 0.1 s: the same real shot, cut at the point where an analysis resumes. The light glides instead of
// jumping.
inline bool continues_shot(const ShotScene& shot, std::int64_t previous_end_us) {
  constexpr std::int64_t kJoinUs = 100'000;
  const std::int64_t gap = shot.start_us - previous_end_us;
  return shot.planned && !shot.cut_before && previous_end_us >= 0 && gap <= kJoinUs && gap >= -kJoinUs;
}
// The number of a scene seen at ingestion: never that of a shot.
inline constexpr std::uint64_t kLiveSerialBit = std::uint64_t{1} << 62U;
// The instant of the frame that follows the last prepared one: its own plus the gap between the last two (the
// output frame rate, interpolation included). After a source, the gap between the last two sources: a cut
// leaves no intermediate frame, and one output frame later would still be in the shot that ends. In a shot,
// the next source gives the same one. By what the frames show (content_us): their vsyncs would put the first
// source of a shot before it.
struct ComingFrame {
  std::int64_t newest_us = kNoPts;
  std::int64_t step_us = 41'667;
  std::int64_t source_us = kNoPts;
  std::int64_t source_step_us = 41'667;
  void note(const RingFrame& newest);
  std::int64_t step_after(const RingFrame& newest) const;
  std::int64_t after(const RingFrame& newest) const;
  // The same among the shots (shot_us). At a cut, the frame that follows is the next source: its own instant
  // where the stage knew it, the film of a telecine coming unevenly out of the file.
  std::int64_t shot_after(const RingFrame& newest) const;
};
std::optional<ShotScene> next_shot(Chain& to, std::int64_t now_us);
// The scene of this same frame seen at ingestion alone (media/live_scenes.h), without the pre-analysis.
std::optional<ShotScene> next_live(Chain& to);
// The flash limiter's gains for the frame that shows pts_us (content_us), at_us among the shots (shot_us;
// render/flash_dim.h): those of the pre-analysis where it has passed, which dims before the first flash;
// otherwise those of ingestion, one or two flashes late. Nothing if the limiter is unticked.
std::optional<media::FlashDim> flash_dim_at(const Chain& to, std::int64_t pts_us, std::int64_t at_us);
// The choice behind flash_dim_at, between the pre-analysis's timeline (null: none for this video) at at_us
// and the ingestion's gains `live`.
std::optional<media::FlashDim> chosen_dim(const media::ShotTimeline* timeline, std::int64_t at_us,
                                          const std::optional<media::FlashDim>& live);
// Dangerous flashes around the upcoming frame (media/flash_guard.h): marked ahead by the pre-analysis,
// otherwise seen at ingestion. For the log: the dimming happens at display time (flash_dim.h).
bool next_flashing(Chain& to);
// The known shots passed to the planner of the screen's v2 grade, and to the cut book, when the timeline
// changes.
void feed_plan_shots(Chain& to);

}  // namespace kirari::app::play
