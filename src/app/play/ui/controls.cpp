// State of the playback bar (controls.h): displayed clock, subtitle placement, fade, volume, dragging, short
// messages and notices.
#include "app/play/ui/controls.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <utility>
#include <variant>

#include "subs/subtitle_renderer.h"

namespace kirari::app::play {
namespace {

constexpr std::int64_t kSecondUs = 1'000'000;

// The fades of the bar and the messages; instant with "Reduce animations".
float ramp(std::int64_t elapsed_us) {
  if (reduced_motion()) return elapsed_us > 0 ? 1.0F : 0.0F;
  return std::clamp(static_cast<float>(elapsed_us) / static_cast<float>(kFadeUs), 0.0F, 1.0F);
}

}  // namespace

// --- Time and subtitles ---

std::string format_clock(std::int64_t us, std::int64_t duration_us) {
  if (us == kNoPts || us < 0) return "--:--";
  const std::int64_t total = us / kSecondUs;
  const std::int64_t seconds = total % 60;
  const std::int64_t minutes = (total / 60) % 60;
  const std::int64_t hours = total / 3600;
  if (hours > 0 || duration_us >= 3600 * kSecondUs)
    return std::format("{}:{:02}:{:02}", hours, minutes, seconds);
  return std::format("{}:{:02}", total / 60, seconds);
}

float subtitle_lift(float text_bottom, float height, float reserved) {
  if (reserved <= 0.0F) return 0.0F;
  return std::max(0.0F, text_bottom - (height - reserved));
}

std::vector<bool> bottom_cluster(std::span<const std::pair<float, float>> spans, float height) {
  std::vector<bool> in(spans.size(), false);
  std::vector<std::size_t> order;
  for (std::size_t i = 0; i < spans.size(); ++i) {
    if (spans[i].first >= height * 0.5F) order.push_back(i);
  }
  std::ranges::sort(order, [&](std::size_t a, std::size_t b) { return spans[a].second > spans[b].second; });
  const float gap = height * 0.05F;
  float top = 0.0F;  // top of the block already formed
  bool started = false;
  for (const std::size_t i : order) {
    if (started && spans[i].second < top - gap) continue;  // separate from the bottom block
    in[i] = true;
    top = started ? std::min(top, spans[i].first) : spans[i].first;
    started = true;
  }
  return in;
}

float line_lift(int reserved, int height) {
  if (reserved <= 0 || height <= 0) return 0.0F;
  return std::min(static_cast<float>(reserved) / static_cast<float>(height), subs::kMaxLineLift);
}

int bar_reserve(float bar_height, float opacity) {
  if (!(bar_height > 0.0F) || !(opacity > 0.0F)) return 0;
  const int full = static_cast<int>(std::ceil(bar_height));
  if (opacity >= 1.0F) return full;
  const int steps = static_cast<int>(std::ceil(bar_height * opacity / static_cast<float>(kBarReserveStep)));
  return std::min(steps * kBarReserveStep, full);
}

double fraction_of(std::int64_t position_us, std::int64_t duration_us) {
  if (duration_us <= 0 || position_us == kNoPts) return 0.0;
  return std::clamp(static_cast<double>(position_us) / static_cast<double>(duration_us), 0.0, 1.0);
}

std::int64_t time_at(double fraction, std::int64_t duration_us) {
  if (duration_us <= 0 || std::isnan(fraction)) return 0;
  return static_cast<std::int64_t>(
      std::llround(std::clamp(fraction, 0.0, 1.0) * static_cast<double>(duration_us)));
}

std::int64_t remaining_us(std::int64_t position_us, std::int64_t duration_us) {
  if (position_us == kNoPts) return kNoPts;
  return std::max<std::int64_t>(duration_us - std::max<std::int64_t>(position_us, 0), 0);
}

// --- Bar visibility ---

void Controls::activity(std::int64_t now_us) {
  // Only a bar that is off the screen fades in again: one held by the pause, a menu or a drag stays as it is.
  if (!active_at_ || opacity(now_us, framed_paused_) == 0.0F) shown_since_ = now_us;
  active_at_ = now_us;
  left_ = false;
}

void Controls::resumed(std::int64_t now_us) {
  if (opacity(now_us, true) == 1.0F && active_at_) active_at_ = now_us;
}

void Controls::pointer_left(std::int64_t now_us) {
  if (left_) return;
  left_ = true;
  left_at_ = now_us;
}

float Controls::opacity(std::int64_t now_us, bool paused) const {
  // OLED: a long pause without activity lets the bar fade out, as during playback.
  const bool paused_hold = paused && !oled_rest(now_us, paused);
  if (paused && !paused_hold && active_at_ && !held_ && !dragging_) {
    if (left_) return 0.0F;
    return 1.0F - ramp(now_us - (*active_at_ + kPausedHideUs));
  }
  if (paused_hold || held_ || dragging_) {
    // Fade-in only if it comes from recent activity.
    return active_at_ && now_us - shown_since_ < kFadeUs && !left_ ? ramp(now_us - shown_since_) : 1.0F;
  }
  if (!active_at_) return 0.0F;
  const std::int64_t hide_at = left_ ? left_at_ : *active_at_ + kHideAfterUs;
  const float out = 1.0F - ramp(now_us - hide_at);
  const float in = ramp(now_us - shown_since_);
  return std::min(in, out);
}

bool Controls::cursor_hidden(std::int64_t now_us, bool paused) const {
  return !left_ && opacity(now_us, paused) == 0.0F;
}

// --- Volume ---

void Controls::restore_volume(float volume) {
  volume_ = std::isnan(volume) ? volume_ : std::clamp(volume, 0.0F, kMaxVolume);
}

cmd::SetVolume Controls::set_volume(float volume) {
  restore_volume(volume);
  muted_ = false;
  return volume_command();
}

cmd::SetVolume Controls::step_volume(float delta) {
  // The steps land on multiples of kVolumeStep, even after an adjustment with the mouse.
  const float steps = std::round((volume_ + delta) / kVolumeStep);
  return set_volume(steps * kVolumeStep);
}

cmd::SetVolume Controls::toggle_mute() {
  muted_ = !muted_;
  return volume_command();
}

std::optional<cmd::SetVolume> change_volume(Controls& controls, const Input& input, std::int64_t now_us) {
  std::optional<cmd::SetVolume> command;
  if (std::holds_alternative<ToggleMute>(input))
    command = controls.toggle_mute();
  else if (const auto* step = std::get_if<VolumeStep>(&input))
    command = controls.step_volume(step->delta);
  if (command)
    controls.notify(controls.muted()
                        ? i18n::ui_tr("Muted")
                        : i18n::ui_tr_format("Volume {} %", std::lround(controls.volume() * 100.0F)),
                    now_us);
  return command;
}

// --- Clicks and progress bar ---

std::optional<Controls::VideoClick> Controls::click(int clicks) {
  if (clicks == 1) return VideoClick::TogglePause;
  if (clicks == 2) return VideoClick::Fullscreen;
  return std::nullopt;
}

void Controls::press(double fraction) {
  dragging_ = true;
  drag_fraction_ = std::clamp(fraction, 0.0, 1.0);
}

std::optional<cmd::Seek> Controls::drag_to(double fraction, std::int64_t duration_us, std::int64_t now_us) {
  dragging_ = true;
  drag_fraction_ = std::clamp(fraction, 0.0, 1.0);
  if (duration_us <= 0) return std::nullopt;
  const std::int64_t target = time_at(drag_fraction_, duration_us);
  if (target == drag_target_us_ || (drag_seek_at_ && now_us - *drag_seek_at_ < kDragSeekUs))
    return std::nullopt;
  drag_seek_at_ = now_us;
  drag_target_us_ = target;
  return cmd::Seek{.target_us = target, .exact = false};
}

bool Controls::drag_seek_due(std::int64_t now_us, std::int64_t duration_us) const {
  return dragging_ && duration_us > 0 && drag_seek_at_ && now_us - *drag_seek_at_ >= kDragSeekUs &&
         time_at(drag_fraction_, duration_us) != drag_target_us_;
}

cmd::Seek Controls::release(std::optional<double> fraction, std::int64_t duration_us) {
  dragging_ = false;
  drag_seek_at_.reset();
  drag_target_us_ = -1;
  return cmd::Seek{.target_us = time_at(fraction.value_or(drag_fraction_), duration_us), .exact = true};
}

// --- Messages and notices ---

namespace {

// A few words are read at a glance; a refusal, its reason after a file name, takes a notice's time.
std::int64_t brief_duration(std::string_view text) {
  constexpr std::size_t kGlance = 40;
  if (text.size() <= kGlance) return kToastUs;
  return std::min(kToastUs + static_cast<std::int64_t>(text.size() - kGlance) * kNoticeCharUs, kNoticeMaxUs);
}

}  // namespace

bool Controls::brief_shown(std::int64_t now_us) const {
  if (toast_.empty()) return false;
  const std::int64_t age = now_us - toast_at_us_;
  return age >= 0 && age < toast_us_;
}

const Controls::Notice* Controls::notice_at(std::int64_t now_us) const {
  for (const Notice& notice : notices_) {
    if (now_us >= notice.at_us && now_us < notice.at_us + notice.duration_us) return &notice;
  }
  return nullptr;
}

void Controls::notify(const i18n::Translated& text, std::int64_t now_us) {
  toast_ = text.str();
  toast_at_us_ = now_us;
  toast_us_ = brief_duration(toast_);
  // The waiting notices start again after this short message, in their order; one already on screen only
  // for what it had left (at least kNoticeResumeUs), not from its beginning.
  std::int64_t cursor = now_us + toast_us_;
  for (Notice& notice : notices_) {
    const std::int64_t end = notice.at_us + notice.duration_us;
    if (end <= now_us) continue;
    if (notice.at_us < now_us) notice.duration_us = std::max(end - now_us, kNoticeResumeUs);
    notice.at_us = cursor;
    cursor += notice.duration_us;
  }
}

void Controls::warn(const i18n::Translated& text, std::int64_t now_us) {
  std::erase_if(notices_, [&](const Notice& n) { return n.at_us + n.duration_us <= now_us; });
  if (!notices_.empty() && notices_.back().text == text.str()) return;
  if (notices_.size() >= kNoticesKept) notices_.erase(notices_.begin());
  std::int64_t start = brief_shown(now_us) ? toast_at_us_ + toast_us_ : now_us;
  if (!notices_.empty()) start = std::max(start, notices_.back().at_us + notices_.back().duration_us);
  const std::int64_t duration = std::clamp<std::int64_t>(
      static_cast<std::int64_t>(text.str().size()) * kNoticeCharUs, kNoticeUs, kNoticeMaxUs);
  notices_.push_back(Notice{.text = text.str(), .at_us = start, .duration_us = duration});
}

const std::string* Controls::standing_at(std::int64_t now_us) const {
  if (standing_.empty() || brief_shown(now_us) || notice_at(now_us) != nullptr) return nullptr;
  if (oled_care_ && now_us - standing_since_us_ >= kPausedHideUs) return nullptr;
  return &standing_.front();
}

const std::string* Controls::still_at(std::int64_t now_us) const {
  if (!waited_for_.empty() && !brief_shown(now_us) && notice_at(now_us) == nullptr) return &waited_for_;
  return standing_at(now_us);
}

void Controls::wait_for(const std::optional<i18n::Translated>& what) {
  waited_for_ = what ? what->str() : std::string();
}

void Controls::defer(const i18n::Translated& text, bool until_seen) {
  if (std::ranges::find(deferred_, text.str(), &Deferred::text) == deferred_.end())
    deferred_.push_back({.text = text.str(), .until_seen = until_seen});
}

void Controls::show_deferred(std::int64_t now_us) {
  for (Deferred& waiting : std::exchange(deferred_, {})) {
    if (!waiting.until_seen) {
      warn(i18n::Translated::data(waiting.text), now_us);
      continue;
    }
    standing_.push_back(std::move(waiting.text));
    standing_since_us_ = now_us;
  }
}

void Controls::seen(std::int64_t now_us) {
  for (const std::string& text : std::exchange(standing_, {})) warn(i18n::Translated::data(text), now_us);
}

void Controls::clear_messages() {
  toast_.clear();
  notices_.clear();
  waited_for_.clear();
}

std::optional<std::string_view> Controls::toast(std::int64_t now_us) const {
  if (brief_shown(now_us) && toast_opacity(now_us) > 0.0F) return toast_;
  if (const Notice* notice = notice_at(now_us)) return notice->text;
  if (const std::string* still = still_at(now_us)) return *still;
  return std::nullopt;
}

float Controls::toast_opacity(std::int64_t now_us) const {
  if (brief_shown(now_us)) {
    const std::int64_t age = now_us - toast_at_us_;
    return 1.0F - ramp(age - (toast_us_ - kFadeUs));
  }
  if (const Notice* notice = notice_at(now_us)) {
    const std::int64_t age = now_us - notice->at_us;
    return 1.0F - ramp(age - (notice->duration_us - kFadeUs));
  }
  return still_at(now_us) != nullptr ? 1.0F : 0.0F;
}

// --- Recomposition ---

bool Controls::fading_in(std::int64_t now_us) const {
  return active_at_ && !left_ && now_us >= shown_since_ && now_us - shown_since_ < kFadeUs;
}

bool Controls::animating(std::int64_t now_us, bool paused) const {
  return (toast_opacity(now_us) > 0.0F && still_at(now_us) == nullptr) || fading(now_us, paused);
}

bool Controls::fading(std::int64_t now_us, bool paused) const {
  const float bar = opacity(now_us, paused);
  const float message = toast_opacity(now_us);
  const bool morphing = paused_changed_us_ > 0 && now_us - paused_changed_us_ < kMorphUs;
  return (bar > 0.0F && bar < 1.0F) || (message > 0.0F && message < 1.0F) || fading_in(now_us) ||
         (bar > 0.0F && morphing) || next_card_.moving(now_us) || skip_pill_.moving(now_us);
}

float Controls::play_pause_shape(std::int64_t now_us, bool paused) const {
  const float settled = paused ? 0.0F : 1.0F;
  if (reduced_motion()) return settled;
  // The change is only timestamped at the end of the frame that sees it (framed): until then, the previous
  // icon. Otherwise this frame already showed the final icon, then the transformation started again from the
  // initial icon: a back-and-forth at each play or pause.
  if (paused != framed_paused_ && drawn_) return 1.0F - settled;
  if (paused_changed_us_ <= 0) return settled;
  const float t =
      std::clamp(static_cast<float>(now_us - paused_changed_us_) / static_cast<float>(kMorphUs), 0.0F, 1.0F);
  const float eased = 1.0F - (1.0F - t) * (1.0F - t) * (1.0F - t);  // fast at the start, gentle at the end
  return paused ? 1.0F - eased : eased;
}

namespace {

// A fingerprint of the shown chapters: the opening or the ending found while paused must appear on the bar
// without waiting for the position to move forward.
std::uint64_t chapters_print(std::span<const ChapterMark> chapters) {
  std::uint64_t print = chapters.size();
  for (const ChapterMark& chapter : chapters)
    print = print * 1'000'003U + static_cast<std::uint64_t>(chapter.start_us);
  return print;
}

}  // namespace

bool Controls::needs_frame(std::int64_t now_us, const ControlsView& view, bool input_pending) const {
  if (framed_at_ && now_us - *framed_at_ < kUiFrameUs) return false;
  if (next_card_.due(now_us) || skip_pill_.due(now_us)) return true;
  if (drag_seek_due(now_us, view.duration_us)) return true;
  const bool visible = shown(now_us, view.paused) || toast_opacity(now_us) > 0.0F || fading_in(now_us);
  if (!visible && !drawn_) return false;
  if (!visible && framed_visible_) return true;  // one last time, to take the bar off the screen
  // One more once a fade or the icon's transformation is over: while paused, nothing else would replace the
  // frame that caught it halfway.
  if (framed_fading_) return true;
  if (input_pending || !drawn_ || fading(now_us, view.paused) || view.paused != framed_paused_ ||
      toast(now_us).value_or(std::string_view{}) != framed_toast_ ||
      chapters_print(view.chapters) != framed_chapters_ || oled_rest(now_us, view.paused) != framed_rest_)
    return true;
  const std::int64_t step = view.position_us == kNoPts ? -1 : view.position_us / kPositionStepUs;
  return step != framed_position_step_;
}

void Controls::framed(std::int64_t now_us, const ControlsView& view, bool drawn) {
  framed_at_ = now_us;
  framed_position_step_ = view.position_us == kNoPts ? -1 : view.position_us / kPositionStepUs;
  if (view.paused != framed_paused_ && drawn_) paused_changed_us_ = now_us;
  framed_paused_ = view.paused;
  framed_chapters_ = chapters_print(view.chapters);
  framed_visible_ = shown(now_us, view.paused) || toast_opacity(now_us) > 0.0F || fading_in(now_us);
  framed_toast_ = toast(now_us).value_or(std::string_view{});
  framed_rest_ = oled_rest(now_us, view.paused);
  framed_fading_ = fading(now_us, view.paused);
  next_card_.composed(now_us);
  skip_pill_.composed(now_us);
  drawn_ = drawn;
}

}  // namespace kirari::app::play
