// Shot pre-analysis in playback: the contract is in chain_shots.h. Here, in addition: the cache variant, the
// part done kept at the stop, and keeping the analysis in step with playback.
#include "app/play/live/chain_shots.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <expected>
#include <memory>
#include <tuple>
#include <utility>
#include <vector>

#include "app/play/live/chain.h"
#include "app/play/player/latest_writer.h"
#include "app/play/player/options.h"
#include "app/play/player/pumped_task.h"
#include "chain/plan/gpu_facts.h"
#include "chain/plan/hdr_output.h"
#include "chain/run/live_settings.h"
#include "core/log.h"
#include "core/utf8_path.h"
#include "media/flash_dimmer.h"
#include "media/shot_cache.h"
#include "media/shot_timeline.h"

namespace kirari::app::play {

// --- Cache and starting the analysis ---

namespace {

constexpr std::int64_t kSeekBehindUs = 2'000'000;  // playback comes back behind the analysis: jump
constexpr std::int64_t kSeekAheadUs = 5'000'000;   // or goes far beyond it
constexpr std::int64_t kSeekEveryUs = 1'000'000;

// A failure to write the shot cache (read-only folder, full disk): said once per session, otherwise each
// video is analysed again at each opening without a line in the log.
void note_cache_failure(const std::filesystem::path& dir) {
  static std::atomic<bool> said{false};
  if (said.exchange(true)) return;
  log_channel("app")->warn("shots: the cache {} cannot be written, every video will be analysed again",
                           core::to_utf8(dir.filename()));
}

// The cache variant (media/shot_cache.h): the decoding path (bit 0, never NVDEC for a track it cannot
// reduce). Bits 1 to 27 carried the flash limiter's gain, formerly judged in the grade's light; it is 1 (100)
// since it judges the source, like IRIS. Bit 28: a picture without the edges its file hides; the caches
// measured with them are not taken up. Bit 29: the shots of a telecine, dated by the file
// (DecodedFrame::file_us); those dated by an even film are not taken up. Bit 30 marked the caches with face
// skin, now removed: they are no longer taken up. Bit 31 stays that of the caches without NVOF; the old
// caches with flow are not taken up.
std::uint32_t cache_variant(bool nvdec, const media::TrackInfo* video) {
  const bool reduced = nvdec && (video == nullptr || video->reducible());
  const bool cropped = video != nullptr && video->crop.any();
  const bool telecined = video != nullptr && video->telecined();
  return (reduced ? 1U : 0U) + (100U << 1U) + (cropped ? 1U << 28U : 0U) + (telecined ? 1U << 29U : 0U) +
         (1U << 31U);
}

// The analysis thread keeps the part done in the cache when it stops, unless the video is already there
// whole.
void keep_on_stop(const std::shared_ptr<ShotJob::Cache>& state, const std::filesystem::path& dir,
                  const std::string& name, std::uint32_t variant, const media::ShotTimeline& timeline,
                  bool complete) {
  if (dir.empty() || !state->read.load(std::memory_order_acquire)) return;
  if (state->complete.load(std::memory_order_acquire) || state->kept.load(std::memory_order_acquire)) return;
  if (timeline.size() == 0 || state->key.empty()) return;
  // A finished analysis may be kept by the window's thread at the same moment (keep_if_done): the first to
  // take kept writes it, the other nothing. A part is not taken: a later stop writes a longer one.
  if (complete && state->kept.exchange(true, std::memory_order_acq_rel)) return;
  try {
    if (media::save_shot_cache(dir, state->key, timeline.shots(), complete, media::kShotCacheKeep,
                               timeline.flashes(), variant, timeline.dims())) {
      log_channel("app")->info("shots of {} kept{}: {} shots", name, complete ? "" : " in part",
                               timeline.size());
    } else {
      note_cache_failure(dir);
    }
  } catch (...) {  // NOLINT(bugprone-empty-catch): the cache is a convenience, not an obligation
  }
}

// Analysing the video from from_us. Its thread first reads the cache: the whole timeline, without analysis,
// or the part already done, which the analysis completes.
void start_probe(const ShotWork& work, ShotJob& job, std::int64_t from_us) {
  // An analysis left to itself while it read the cache still writes there what it reads.
  if (!job.cache->read.load(std::memory_order_acquire)) job.cache = std::make_shared<ShotJob::Cache>();
  media::ShotProbeOptions options = work.probe;
  // An analysis stuck on a silent share does not freeze the window on closing.
  options.abandon = [](std::jthread thread, std::function<bool()> finished) {
    abandon_thread(std::move(thread), std::move(finished));
  };
  options.on_stop = [state = job.cache, dir = work.cache_dir, name = core::to_utf8(job.file.filename()),
                     variant = job.variant](const media::ShotTimeline& timeline, bool complete) {
    keep_on_stop(state, dir, name, variant, timeline, complete);
  };
  if (!work.cache_dir.empty() && !job.cache->read.load(std::memory_order_acquire)) {
    options.preload = [state = job.cache, dir = work.cache_dir, file = job.file,
                       variant = job.variant](media::ShotTimeline& timeline) {
      state->key = media::shot_cache_key(file);
      bool complete = false;
      if (auto cached = media::load_shot_cache(dir, state->key, variant)) {
        for (const media::Shot& shot : cached->shots) timeline.add(shot);
        for (const media::FlashSpan& span : cached->flashes) timeline.add_flash(span);
        timeline.add_dims(cached->dims);
        complete = cached->complete;
        if (complete)
          log_channel("app")->info("shots of {} read from the cache: {} shots",
                                   core::to_utf8(file.filename()), cached->shots.size());
      }
      state->complete.store(complete, std::memory_order_release);
      state->read.store(true, std::memory_order_release);
      return complete;
    };
  }
  job.probe = media::ShotProbe::start(job.file, job.timeline, from_us, std::move(options));
}

ShotJob new_job(const ShotWork& work, const std::filesystem::path& file, const media::TrackInfo* video) {
  ShotJob job;
  job.cache_dir = work.cache_dir;
  job.file = file;
  job.cache = std::make_shared<ShotJob::Cache>();
  job.variant = cache_variant(!work.probe.cuvid_resize.empty(), video);
  job.timeline = std::make_shared<media::ShotTimeline>();
  return job;
}

// Analysed to the end without a hole: to the cache.
void keep_if_done(const ShotWork& work, ShotJob& job) {
  if (job.complete || !job.probe || !job.probe->reached_end()) return;
  if (job.cache->complete.load(std::memory_order_acquire)) {  // read whole from the cache: nothing to write
    job.complete = true;
    return;
  }
  const media::ShotTimeline& timeline = *job.timeline;
  if (timeline.size() == 0 || timeline.first_gap_us() < timeline.end_us()) return;
  job.complete = true;
  if (work.cache_dir.empty() || !job.cache->read.load(std::memory_order_acquire)) return;
  const auto save = [dir = work.cache_dir, key = job.cache->key, name = core::to_utf8(job.file.filename()),
                     shots = timeline.shots(), flashes = timeline.flashes(), dims = timeline.dims(),
                     variant = job.variant]() -> std::expected<void, Refusal> {
    const auto log = log_channel("app");
    if (media::save_shot_cache(dir, key, shots, true, media::kShotCacheKeep, flashes, variant, dims))
      log->info("shots of {} kept: {} shots", name, shots.size());
    else
      note_cache_failure(dir);
    return {};
  };
  // Taken first by the analysis stopping (keep_on_stop): it writes, not this one.
  if (job.cache->kept.exchange(true, std::memory_order_acq_rel)) return;
  if (work.writer != nullptr) {
    work.writer->post("shots:" + job.cache->key, save);
  } else {
    std::ignore = save();
  }
}

}  // namespace

// --- The followed video ---

// The grade reads the shots, except on a source already in HDR, which it leaves as is (render::decide_grade):
// the pre-analysis would decode the whole file a second time for nothing. Interpolation reads them too: its
// cuts (cut_book.h). In HDR output, the grade clears per-shot exposure and scene-dependent headroom
// (render::steady_hdr); it only reads the dangerous flashes there. Without the limiter, the pre-analysis (a
// second software decode of the whole file) does not start: the series of deep blacks then stays at its
// average key. The shot-by-shot Auto (--shot-plan, shot_plan.h) reads them too.
bool wants_shots(const PlaySettings& settings, const ShotOutput& output, bool shot_plan) {
  // The flash limiter always reads the pre-analysis, whatever the source or the output
  // (docs/flash-limiter.md).
  const bool grade = settings.grade && !output.source_hdr && !output.hdr_output;
  return grade || settings.flash_guard || settings.rife_factor != 0 ||
         (shot_plan && settings.temporal_fix != TemporalFix::Off);
}

ShotJob& ShotJob::operator=(ShotJob&& other) noexcept {
  if (this == &other) return *this;
  retire();
  cache_dir = std::move(other.cache_dir);
  file = std::move(other.file);
  cache = std::move(other.cache);
  timeline = std::move(other.timeline);
  probe = std::move(other.probe);
  variant = other.variant;
  complete = other.complete;
  return *this;
}

ShotJob::~ShotJob() {
  retire();
}

void ShotJob::retire() noexcept {
  // The analysis thread stops (at most two seconds, then left to its fate) and keeps its part done in the
  // cache, on its side.
  probe.reset();
}

namespace {

// The analysis of this file from from_us: the one in progress jumps there, otherwise it starts.
void follow_file(ShotWork& work, const std::filesystem::path& file, std::int64_t from_us,
                 const media::TrackInfo* video) {
  if (work.current.file == file && work.current.timeline) {
    if (work.current.complete) return;
    if (!work.current.probe) {  // stopped when nothing read the shots any more: it resumes
      start_probe(work, work.current, from_us);
    } else {
      work.current.probe->seek(from_us);  // without effect on an analysis stopped for good
    }
    return;
  }
  work.current.retire();  // the other file's analysis stops, its part done goes to the cache
  work.current = new_job(work, file, video);
  start_probe(work, work.current, from_us);
}

}  // namespace

void open_shots(ShotWork& work, const std::filesystem::path& file, const PlaySettings& settings,
                std::int64_t start_us, const ShotOutput& output) {
  if (file.empty() || !wants_shots(settings, output, work.shot_plan)) {
    work.current.probe.reset();
    return;
  }
  follow_file(work, file, std::max<std::int64_t>(start_us, 0), output.video);
  if (work.current.probe) work.current.probe->hurry(false);  // after an export, a playhead again
}

ShotWork shot_work(std::filesystem::path cache_dir, const PlayOptions& options, const GpuFacts& gpu) {
  ShotWork work{.cache_dir = std::move(cache_dir)};
  // On another card, FFmpeg would log the missing NVIDIA library as an error at each video.
  const bool nvdec = gpu.vendor == GpuVendor::Nvidia && !gpu.mesa_nvk;
  if (options.probe_nvdec && nvdec) work.probe.cuvid_resize = media::kProbeCuvidSize;  // 8.8
  work.shot_plan = options.shot_plan;
  return work;
}

void tend_shots(ShotWork& work) {
  keep_if_done(work, work.current);
}

// --- The whole video, for an export ---

void open_whole_shots(ShotWork& work, const std::filesystem::path& file, const media::TrackInfo& video) {
  // An analysis in progress goes on from where it is: a jump would cut the shot it is reading in two.
  if (work.current.file != file || !work.current.probe) {
    follow_file(work, file, 0, &video);
  } else if (work.current.probe->failure()) {
    // Stopped on a refusal (a file that no longer answered): no jump comes from an export to start it again.
    work.current.probe.reset();
    follow_file(work, file, work.current.timeline->first_gap_us(), &video);
  }
  if (work.current.probe) work.current.probe->hurry(true);
}

bool shots_settled(ShotWork& work) {
  tend_shots(work);
  return work.current.complete || !work.current.probe || work.current.probe->finished();
}

std::optional<float> shots_share(const ShotWork& work) {
  const std::int64_t duration_us = work.current.probe ? work.current.probe->duration_us() : 0;
  if (duration_us <= 0) return std::nullopt;
  std::int64_t known_us = 0;
  for (const media::Shot& shot : *work.current.timeline->shots_snapshot())
    known_us += shot.end_us - shot.start_us;
  return std::clamp(static_cast<float>(known_us) / static_cast<float>(duration_us), 0.0F, 1.0F);
}

std::shared_ptr<const std::vector<media::Shot>> known_shots(const ShotWork& work,
                                                            const std::filesystem::path& file) {
  if (work.current.file != file || !work.current.timeline || work.current.timeline->size() == 0) return {};
  return work.current.timeline->shots_snapshot();
}

void give_shots(LiveSettings& live, std::shared_ptr<const std::vector<media::Shot>> shots, bool shot_plan) {
  if (shot_plan) live.shot_plan().set_shots(shots);
  live.cuts().set_shots(std::move(shots));
}

// --- The shot of the upcoming frame ---

namespace {

ShotScene scene_of(const media::ShotStats& s, std::uint64_t serial, bool fade) {
  return ShotScene{.light = {.apl_nits = s.apl_nits, .lit = s.lit}, .serial = serial, .fade = fade};
}

// Without an analysed shot: the scene the analysis at ingestion saw for this frame (media/live_scenes.h). Its
// numbers never cross those of the shots.
std::optional<ShotScene> live_scene(const Chain& to, std::int64_t pts_us) {
  const auto live = to.live.scenes().at(pts_us);
  if (!live) return std::nullopt;
  return scene_of(live->stats, kLiveSerialBit | live->serial, false);
}

std::optional<std::int64_t> next_pts(Chain& to) {
  const RingFrame* newest = to.session.newest_frame();
  if (newest == nullptr || newest->pts_us == kNoPts) return std::nullopt;
  return to.coming.after(*newest);
}

}  // namespace

void ComingFrame::note(const RingFrame& newest) {
  const std::int64_t at_us = content_us(newest);
  if (at_us == newest_us) return;
  if (newest_us != kNoPts && at_us > newest_us)
    step_us = std::clamp<std::int64_t>(at_us - newest_us, 4'000, 50'000);
  newest_us = at_us;
  if (newest.source_us == kNoPts) return;
  if (source_us != kNoPts && at_us > source_us)
    source_step_us = std::clamp<std::int64_t>(at_us - source_us, 4'000, 50'000);
  source_us = at_us;
}

std::int64_t ComingFrame::step_after(const RingFrame& newest) const {
  return newest.source_us != kNoPts ? source_step_us : step_us;
}

std::int64_t ComingFrame::after(const RingFrame& newest) const {
  return content_us(newest) + step_after(newest);
}

std::int64_t ComingFrame::shot_after(const RingFrame& newest) const {
  if (newest.next_file_us != kNoPts) return newest.next_file_us;
  return shot_us(newest) + step_after(newest);
}

std::optional<ShotScene> next_live(Chain& to) {
  const auto pts = next_pts(to);
  return pts ? live_scene(to, *pts) : std::nullopt;
}

bool next_flashing(Chain& to) {
  const auto pts = next_pts(to);
  if (!pts) return false;
  // The pre-analysis first: it saw the whole sequence and marks it from its first transition. The analysis at
  // ingestion stays the fallback, with the delay of what it has already shown.
  if (to.shots != nullptr && to.shots->current.timeline && to.shots->current.file == to.file &&
      to.shots->current.timeline->flashing(to.coming.shot_after(*to.session.newest_frame())))
    return true;
  const auto live = to.live.scenes().at(*pts);
  return live && live->flashing;
}

std::optional<media::FlashDim> chosen_dim(const media::ShotTimeline* timeline, std::int64_t at_us,
                                          const std::optional<media::FlashDim>& live) {
  if (timeline == nullptr) return live;
  // A closed shot whose gains are all returned: the pre-analysis alone, which dims before the first flash.
  if (timeline->at(at_us) && timeline->dims_settled(at_us)) return timeline->dim_at(at_us);
  // A shot still open (it only enters the timeline at its end, its gains as they come), or gains held back:
  // the lower of the two, so that the pre-analysis's lead and its red are not ignored.
  return media::darkest(timeline->dim_at(at_us), live);
}

std::optional<media::FlashDim> flash_dim_at(const Chain& to, std::int64_t pts_us, std::int64_t at_us) {
  if (!to.running.flash_guard) return std::nullopt;
  const bool followed =
      to.shots != nullptr && to.shots->current.timeline && to.shots->current.file == to.file;
  return chosen_dim(followed ? to.shots->current.timeline.get() : nullptr, at_us,
                    to.live.scenes().dim_at(pts_us));
}

void feed_plan_shots(Chain& to) {
  if (to.shots == nullptr || !to.shots->current.timeline || to.shots->current.file != to.file) return;
  const media::ShotTimeline& timeline = *to.shots->current.timeline;
  // The version, not the count: a whole shot that replaces a partial one does not change the count. That of
  // the shots alone: a sequence of flashes that grows longer copies nothing. The shots are shared with the
  // cut book, without a copy.
  const std::uint64_t version = timeline.shots_version();
  if (version == to.plan_shots_seen) return;
  to.plan_shots_seen = version;
  std::shared_ptr<const std::vector<media::Shot>> shots = timeline.shots_snapshot();
  to.anime_series_apl = series_apl_of(*shots);  // also for the deep blacks
  give_shots(to.live, std::move(shots), to.shot_plan);
}

namespace {

// Nothing read the shots at the opening, so this file has no analysis: the limiter ticked (or the grade
// turned on) during playback starts it here, as the opening would have.
void start_shots_late(Chain& to) {
  const ShotOutput output{
      .source_hdr = to.source_hdr, .hdr_output = to.screen.hdr_output(), .video = &to.video};
  if (to.shots == nullptr || to.shots->current.file == to.file ||
      !wants_shots(to.running, output, to.shot_plan))
    return;
  const std::int64_t position = to.session.view().position_us;
  open_shots(*to.shots, to.file, to.running, position == kNoPts ? 0 : position, output);
}

}  // namespace

std::optional<ShotScene> next_shot(Chain& to, std::int64_t now_us) {
  start_shots_late(to);
  if (to.shots == nullptr || !to.shots->current.timeline || to.shots->current.file != to.file) {
    const auto pts = next_pts(to);
    return pts ? live_scene(to, *pts) : std::nullopt;
  }
  ShotJob& job = to.shots->current;
  tend_shots(*to.shots);
  const media::ShotTimeline& timeline = *job.timeline;
  const ControlsView view = to.session.view();
  // The grade turned back on after the opening (the panel): the analysis stopped at the opening resumes here,
  // otherwise only what it had seen when it left would be known. Turned off in the panel without
  // interpolation reading the shots, it does not start again.
  const bool wanted = wants_shots(
      to.running, {.source_hdr = to.source_hdr, .hdr_output = to.screen.hdr_output()}, to.shot_plan);
  if (!job.probe && !job.complete && view.position_us != kNoPts && wanted)
    start_probe(*to.shots, job, std::max<std::int64_t>(view.position_us, 0));
  // Nothing reads the shots any more (output switched to HDR, limiter unticked): the analysis stops.
  if (job.probe && !wanted) job.probe.reset();
  media::ShotProbe* probe = job.probe.get();
  if (probe != nullptr && view.position_us != kNoPts) {
    probe->set_playhead(view.position_us);
    const std::int64_t frontier = probe->frontier_us();
    const bool away =
        view.position_us < frontier - kSeekBehindUs || view.position_us > frontier + kSeekAheadUs;
    if (away && !timeline.at(view.position_us) && now_us - to.shots_seek_us > kSeekEveryUs) {
      to.shots_seek_us = now_us;
      probe->seek(view.position_us);
    }
  }
  // The frame following the last prepared one: the one the GPU processes on the next round, and that the
  // screen's grade will receive after the last one (set_grade_after).
  const RingFrame* newest = to.session.newest_frame();
  if (newest == nullptr || newest->pts_us == kNoPts) return std::nullopt;
  to.coming.note(*newest);
  const auto shot = timeline.at(to.coming.shot_after(*newest));
  if (!shot) return live_scene(to, to.coming.after(*newest));
  ShotScene scene = scene_of(shot->stats, shot->serial, shot->fade);
  scene.planned = true;
  scene.start_us = shot->start_us;
  scene.end_us = shot->end_us;
  scene.cut_before = shot->cut_before;
  return scene;
}

// --- Opening before the engines ---

void open_shots_early(ShotWork& work, const std::filesystem::path& file, PlaySettings settings,
                      std::int64_t start_us, const media::TrackInfo& video, std::optional<double> peak_seen,
                      bool sdr) {
  const std::optional<ColorInfo> color = media::track_color(video);
  const bool source_hdr = color && (color->transfer == Transfer::Pq || color->transfer == Transfer::Hlg);
  const bool hdr_output = hdr_wanted(settings.hdr_mode, sdr, peak_seen);
  settings.hdr_native = hdr_output;
  open_shots(work, file, settings, start_us,
             ShotOutput{.source_hdr = source_hdr, .hdr_output = hdr_output, .video = &video});
}

}  // namespace kirari::app::play
