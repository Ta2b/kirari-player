// What the session shows outside the image: the OSD lines, the presentation request (subtitles, interface,
// pair tint) and the state of the playback bar.
#include <algorithm>
#include <array>
#include <format>
#include <string_view>

#include "app/play/i18n/i18n.h"
#include "app/play/session/overlay_hold.h"
#include "app/play/session/session.h"

namespace kirari::app::play {

namespace {

// Time per frame as bars (▁ to █), from the oldest to the most recent: the top is twice the median, a missed
// frame is visible at a glance.
std::string frame_graph(const Window& times) {
  constexpr std::size_t kBars = 48;
  constexpr std::array<std::string_view, 8> kLevels{"▁", "▂", "▃", "▄", "▅", "▆", "▇", "█"};
  const std::int64_t median = times.median();
  const std::size_t count = std::min(kBars, times.count());
  if (median <= 0 || count < 2) return {};
  std::string graph;
  for (std::size_t i = count; i-- > 0;) {
    const double ratio = static_cast<double>(times.back(i)) / static_cast<double>(2 * median);
    const auto level = static_cast<std::size_t>(std::clamp(ratio * 8.0, 0.0, 7.0));
    graph += kLevels[level];
  }
  return graph;
}

}  // namespace

// The two frame lines: interval, render, skipped frames; smoothness, misses, lag and lock.
void Session::frame_lines(std::vector<std::string>& lines) const {
  const std::uint64_t skipped = config_.extra != nullptr ? config_.extra->skipped() : 0;
  lines.push_back(i18n::tr_format(
      "frame {} (σ {}) · render {} · skipped {}{}", format_ms(stats_.frame_interval.median()),
      format_ms(static_cast<std::int64_t>(stats_.frame_interval.stddev())), format_ms(stats_.render.median()),
      stats_.dropped, skipped > 0 ? i18n::tr_format(" (+ {} before compute)", skipped) : std::string()));
  if (std::string graph = frame_graph(stats_.frame_interval); !graph.empty())
    lines.push_back(i18n::tr_format("frame times {}", graph));
  const std::int64_t period = pacing_period_us();
  std::string synced;
  if (speed_ != 1.0) {
    synced = i18n::tr_format(" · locked to the display {:+.3f} %", (speed_ - 1.0) * 100.0);
  }
  lines.push_back(i18n::tr_format(
      "smoothness {}{} fps · missed {}{} · p95 delay {}{}", format_fps(stats_.shown_fps),
      period > 0 && !(config_.extra != nullptr && config_.extra->uncapped())
          ? std::format(" / {}", format_fps(1e6 / static_cast<double>(period)))
          : std::string(),
      stats_.missing,
      stats_.uninterpolated > 0 ? i18n::tr_format(" (+ {} cuts and held drawings)", stats_.uninterpolated)
                                : std::string(),
      format_ms(stats_.lag.percentile(95)), synced));
}

// What the chain measures itself: interpolation, memory, GPU.
void Session::extra_lines(const StatsSettings& show, std::vector<std::string>& lines) const {
  if (show.all || show.rife) {
    if (auto rife = config_.extra->rife()) lines.push_back(std::move(*rife));
  }
  if (show.all || show.memory) {
    if (auto memory = config_.extra->memory()) lines.push_back(std::move(*memory));
    if (auto gpu = config_.extra->gpu()) lines.push_back(std::move(*gpu));
  }
}

std::vector<std::string> Session::osd_lines() const {
  const StatsSettings& show = show_stats_;
  std::vector<std::string> lines;
  // "Show FPS": the cadence shown alone, as in a game; the frame statistics already give it.
  if (show.fps && !show.all && !show.frames)
    lines.push_back(std::format("{} FPS", format_fps(stats_.shown_fps)));
  if (show.all || show.chain) lines.insert(lines.end(), config_.header.begin(), config_.header.end());
  if (show.all || show.tracks) lines.insert(lines.end(), config_.tracks.begin(), config_.tracks.end());
  if ((show.all || show.output) && !config_.output.empty()) lines.push_back(config_.output);
  if (show.all || show.frames) frame_lines(lines);
  if (config_.extra != nullptr) extra_lines(show, lines);
  if (show.all || show.position) {
    const std::int64_t position = current_ ? content_us(*current_) : kNoPts;
    lines.push_back(std::format("{} / {}{}", format_position(position), format_position(config_.duration_us),
                                paused_ ? i18n::tr(" · paused") : ""));
  }
  // Refusals (stage name, internal code, detail) are for the statistics and the log: overlaid on
  // the image, a transient refusal would stay there until the end of the episode.
  if (show.all) lines.insert(lines.end(), refusals_.begin(), refusals_.end());
  return lines;
}

// Pair debugging: the tint of the shown frame if its pair was judged held or cut.
std::optional<PairTint> Session::pair_tint_now() const {
  if (!show_stats_.pairs || config_.extra == nullptr || !current_ || current_->pts_us == kNoPts)
    return std::nullopt;
  const auto verdict = config_.extra->pair_verdict(*current_);
  if (!verdict) return std::nullopt;
  return pair_tint(*verdict);
}

// Fixed cadence, the VRR floor and a change of the interface or the OSD (overlay) present the image again as
// it is: the screen then keeps its composition so as to only redo a copy of it. When new frames come at the
// screen's pace (interpolation at its frequency), none is presented again and keeping the composition would
// cost a full-screen copy per frame, for nothing. It stays kept if the output cadence is unknown or slower,
// and for one second after any re-presentation (missed frame, interface): a re-presentation without it would
// redo the whole grade.
bool Session::repeats_expected(bool overlay) const {
  if (!overlay && !config_.steady_cadence && config_.vrr_floor_us <= 0) return false;
  if (repeated_lately(last_repeat_host_us_, last_tick_us_)) return true;
  const std::int64_t output = config_.extra != nullptr ? config_.extra->output_period_us() : 0;
  if (output <= 0) return true;
  const bool slower = config_.steady_cadence && slower_than_screen(output, display_period());
  const bool under_floor = config_.vrr_floor_us > 0 && output > config_.vrr_floor_us - kCadenceSlackUs;
  return slower || under_floor ||
         (overlay &&
          overlay_repeats(paused_, stats_.last_new_present_us, last_tick_us_, output, display_period()));
}

// This round's presentation: the current frame, its subtitles, the OSD and the interface.
ShowRequest Session::show_request(const UiFrame& ui, const subs::SubtitleFrame* subtitles) const {
  const bool shown = ui.draw != nullptr;
  return ShowRequest{.frame = current_ ? &*current_ : nullptr,
                     .subtitles = subtitles,
                     .osd = osd_,
                     .ui = ui.draw,
                     .ui_serial = shown ? ui.serial : 0,
                     .ui_bottom = shown ? ui.bottom : 0,
                     .ui_top = shown ? ui.top : 0,
                     .sample_aspect = shape_.shown(),
                     .area = area_,
                     .redraws_expected = repeats_expected(shown || !osd_.empty()),
                     .target_us = fresh_ ? target_host_us_ : 0,
                     .tint = pair_tint_now()};
}

ControlsView Session::view() const {
  std::int64_t position = kNoPts;
  if (pending_seek_us_) {
    position = *pending_seek_us_;
  } else if (current_) {
    position = content_us(*current_);
  }
  return ControlsView{.position_us = position,
                      .sought_us = sought_us_,
                      .duration_us = config_.duration_us,
                      .paused = paused_,
                      .fullscreen = screen_.fullscreen(),
                      .stats = show_stats_.all,
                      .chapters = config_.chapters,
                      .on_source = current_ && current_->t_num == 0};
}

}  // namespace kirari::app::play
