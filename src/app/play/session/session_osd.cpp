// What the session shows outside the image: the OSD lines, the presentation request (subtitles, interface,
// pair tint) and the state of the playback bar.
#include <algorithm>
#include <array>
#include <format>
#include <iterator>
#include <string_view>

#include "app/play/i18n/i18n.h"
#include "app/play/session/overlay_hold.h"
#include "app/play/session/session.h"

namespace kirari::app::play {

namespace {

// Time per frame as bars (▁ to █), from the oldest to the most recent: the top is twice the median, a missed
// frame is visible at a glance.
std::string frame_graph(const Window& times) {
  constexpr std::size_t kBars = 40;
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

// The file, where playback is in it and its chapter.
void Session::file_lines(const StatsSettings& show, std::vector<OsdLine>& lines) const {
  const bool named = show.all && !config_.file.empty();
  if (named) lines.push_back({.fields = {{i18n::tr("File"), config_.file}}});
  if (!show.all && !show.position) return;
  const std::int64_t position = current_ ? content_us(*current_) : kNoPts;
  OsdLine line{.fields = {{i18n::tr("Position"), std::format("{} / {}{}", format_position(position),
                                                             format_position(config_.duration_us),
                                                             paused_ ? i18n::tr(" · paused") : "")}},
               .detail = named};
  if (const auto chapter = position != kNoPts ? chapter_at(config_.chapters, position) : std::nullopt) {
    const std::string title = chapter_title(config_.chapters[*chapter]).str();
    const std::string rank = std::format("{}/{}", *chapter + 1, config_.chapters.size());
    line.fields.push_back({i18n::tr("Chapter"), title.empty() ? rank : std::format("{} ({})", title, rank)});
  }
  lines.push_back(std::move(line));
}

// The models and their sizes, then what the interpolation counts.
void Session::chain_lines(const StatsSettings& show, std::vector<OsdLine>& lines) const {
  if (show.all || show.chain)
    lines.insert(lines.end(), config_.chain.upscaling.begin(), config_.chain.upscaling.end());
  std::vector<OsdLine> counters;
  if (config_.extra != nullptr && (show.all || show.rife)) counters = config_.extra->rife();
  const bool engine = (show.all || show.chain) && !config_.chain.interpolation.empty();
  if (!engine && counters.empty()) return;
  lines.push_back({.fields = {{i18n::tr("Interpolation"), config_.chain.interpolation}}});
  std::ranges::move(counters, std::back_inserter(lines));
}

// The cadence, the missed and skipped frames, then the time per frame: median, spread, render and lag.
void Session::frame_lines(std::vector<OsdLine>& lines) const {
  const std::int64_t period = pacing_period_us();
  const bool targeted = period > 0 && !(config_.extra != nullptr && config_.extra->uncapped());
  const std::string target =
      targeted ? std::format(" / {}", format_fps(1e6 / static_cast<double>(period))) : std::string();
  const std::uint64_t skipped = config_.extra != nullptr ? config_.extra->skipped() : 0;
  lines.push_back(
      {.fields = {{i18n::tr("Frame rate"), i18n::tr_format("{}{} fps", format_fps(stats_.shown_fps), target)},
                  {i18n::tr("Missed"),
                   std::format("{}{}", stats_.missing,
                               stats_.uninterpolated > 0
                                   ? i18n::tr_format(" (+ {} cuts and held drawings)", stats_.uninterpolated)
                                   : std::string())},
                  {i18n::tr("Skipped"),
                   std::format(
                       "{}{}", stats_.dropped,
                       skipped > 0 ? i18n::tr_format(" (+ {} before compute)", skipped) : std::string())}},
       .detail = true});
  lines.push_back(
      {.fields = {{i18n::tr("Frame time"),
                   std::format("{} (σ {})", format_ms(stats_.frame_interval.median()),
                               format_ms(static_cast<std::int64_t>(stats_.frame_interval.stddev())))},
                  {i18n::tr("Render"), format_ms(stats_.render.median())},
                  {i18n::tr("Delay (p95)"), format_ms(stats_.lag.percentile(95))}},
       .detail = true});
  if (std::string graph = frame_graph(stats_.frame_interval); !graph.empty())
    lines.push_back({.fields = {{i18n::tr("Recent frames"), std::move(graph)}}, .detail = true});
}

// The screen's output and refresh rate, then the frames it is given.
void Session::display_lines(const StatsSettings& show, std::vector<OsdLine>& lines) const {
  const bool frames = show.all || show.frames;
  OsdLine head;
  if ((show.all || show.output) && !config_.output.empty())
    head.fields.push_back({i18n::tr("Display"), config_.output});
  if (frames && config_.display_hz > 0.0) {
    std::string rate = i18n::tr_format("{:.2f} Hz", config_.display_hz);
    if (speed_ != 1.0) rate += i18n::tr_format(" · locked to the display {:+.3f} %", (speed_ - 1.0) * 100.0);
    head.fields.push_back({i18n::tr("Refresh rate"), std::move(rate)});
  }
  if (frames && head.fields.empty()) head.fields.push_back({i18n::tr("Display"), {}});
  if (!head.fields.empty()) lines.push_back(std::move(head));
  if (frames) frame_lines(lines);
}

// The card's load, then its video memory: alone when nothing else reads the card.
void Session::card_lines(std::vector<OsdLine>& lines) const {
  std::vector<OsdLine> card = config_.extra->gpu();
  const bool read = !card.empty();
  std::ranges::move(card, std::back_inserter(lines));
  if (auto memory = config_.extra->memory())
    lines.push_back({.fields = {{i18n::tr("Video memory"), std::move(*memory)}}, .detail = read});
}

std::vector<OsdLine> Session::osd_lines() const {
  const StatsSettings& show = show_stats_;
  std::vector<OsdLine> lines;
  // "Show FPS": the cadence shown alone, as in a game; the frame statistics already give it.
  if (show.fps && !show.all && !show.frames)
    lines.push_back({.fields = {{{}, std::format("{} FPS", format_fps(stats_.shown_fps))}}});
  file_lines(show, lines);
  if (show.all || show.tracks) lines.insert(lines.end(), config_.tracks.begin(), config_.tracks.end());
  chain_lines(show, lines);
  display_lines(show, lines);
  if (config_.extra != nullptr && (show.all || show.memory)) card_lines(lines);
  // Refusals (stage name, internal code, detail) are for the statistics and the log: overlaid on
  // the image, a transient refusal would stay there until the end of the episode.
  if (show.all && !refusals_.empty()) {
    lines.push_back({.fields = {{i18n::tr("Errors"), {}}}});
    for (const std::string& refusal : refusals_) lines.push_back({.fields = {{{}, refusal}}, .detail = true});
  }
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
                     .ui_scale = ui.scale,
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
