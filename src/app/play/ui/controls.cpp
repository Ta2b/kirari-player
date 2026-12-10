// État de la barre de lecture (controls.h) : horloge affichée, place des sous-titres, fondu, volume,
// glissement, messages brefs et avis.
#include "app/play/ui/controls.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <utility>

#include "subs/subtitle_renderer.h"

namespace kirari::app::play {
namespace {

constexpr std::int64_t kSecondUs = 1'000'000;

// Les fondus de la barre et des messages ; instantanés avec « Réduire les animations ».
float ramp(std::int64_t elapsed_us) {
  if (reduced_motion()) return elapsed_us > 0 ? 1.0F : 0.0F;
  return std::clamp(static_cast<float>(elapsed_us) / static_cast<float>(kFadeUs), 0.0F, 1.0F);
}

}  // namespace

// --- Temps et sous-titres ---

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
  float top = 0.0F;  // haut du paquet déjà formé
  bool started = false;
  for (const std::size_t i : order) {
    if (started && spans[i].second < top - gap) continue;  // séparé du paquet du bas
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

// --- Visibilité de la barre ---

void Controls::activity(std::int64_t now_us) {
  // Une activité après l'effacement fait repartir le fondu d'apparition.
  if (!active_at_ || left_ || now_us - *active_at_ >= kHideAfterUs + kFadeUs) shown_since_ = now_us;
  active_at_ = now_us;
  left_ = false;
}

void Controls::pointer_left(std::int64_t now_us) {
  if (left_) return;
  left_ = true;
  left_at_ = now_us;
}

float Controls::opacity(std::int64_t now_us, bool paused) const {
  // OLED : une pause longue sans activité laisse la barre s'effacer, comme en lecture.
  const bool paused_hold = paused && !(oled_care_ && active_at_ && now_us - *active_at_ >= kPausedHideUs);
  if (paused && !paused_hold && !held_ && !dragging_) {
    if (left_) return 0.0F;
    return 1.0F - ramp(now_us - (*active_at_ + kPausedHideUs));
  }
  if (paused_hold || held_ || dragging_) {
    // Fondu d'apparition seulement s'il vient d'une activité récente.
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

cmd::SetVolume Controls::set_volume(float volume) {
  volume_ = std::isnan(volume) ? volume_ : std::clamp(volume, 0.0F, kMaxVolume);
  muted_ = false;
  return volume_command();
}

cmd::SetVolume Controls::step_volume(float delta) {
  // Les pas tombent sur des multiples de kVolumeStep, même après un réglage à la souris.
  const float steps = std::round((volume_ + delta) / kVolumeStep);
  return set_volume(steps * kVolumeStep);
}

cmd::SetVolume Controls::toggle_mute() {
  muted_ = !muted_;
  return volume_command();
}

// --- Clics et barre de progression ---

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

cmd::Seek Controls::release(double fraction, std::int64_t duration_us) {
  dragging_ = false;
  drag_seek_at_.reset();
  drag_target_us_ = -1;
  return cmd::Seek{.target_us = time_at(fraction, duration_us), .exact = true};
}

// --- Messages et avis ---

bool Controls::brief_shown(std::int64_t now_us) const {
  if (toast_.empty()) return false;
  const std::int64_t age = now_us - toast_at_us_;
  return age >= 0 && age < kToastUs;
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
  // Les avis en attente repartent après ce message bref, dans leur ordre.
  std::int64_t cursor = now_us + kToastUs;
  for (Notice& notice : notices_) {
    if (notice.at_us + notice.duration_us <= now_us) continue;
    notice.at_us = cursor;
    cursor += notice.duration_us;
  }
}

void Controls::warn(const i18n::Translated& text, std::int64_t now_us) {
  std::erase_if(notices_, [&](const Notice& n) { return n.at_us + n.duration_us <= now_us; });
  if (!notices_.empty() && notices_.back().text == text.str()) return;
  if (notices_.size() >= kNoticesKept) notices_.erase(notices_.begin());
  std::int64_t start = brief_shown(now_us) ? toast_at_us_ + kToastUs : now_us;
  if (!notices_.empty()) start = std::max(start, notices_.back().at_us + notices_.back().duration_us);
  const std::int64_t duration = std::clamp<std::int64_t>(
      static_cast<std::int64_t>(text.str().size()) * kNoticeCharUs, kNoticeUs, kNoticeMaxUs);
  notices_.push_back(Notice{.text = text.str(), .at_us = start, .duration_us = duration});
}

void Controls::defer(const i18n::Translated& text) {
  if (std::ranges::find(deferred_, text.str()) == deferred_.end()) deferred_.push_back(text.str());
}

void Controls::show_deferred(std::int64_t now_us) {
  std::vector<std::string> waiting = std::move(deferred_);
  deferred_.clear();
  for (const std::string& text : waiting) warn(i18n::Translated::data(text), now_us);
}

std::optional<std::string_view> Controls::toast(std::int64_t now_us) const {
  if (brief_shown(now_us) && toast_opacity(now_us) > 0.0F) return toast_;
  if (const Notice* notice = notice_at(now_us)) return notice->text;
  return std::nullopt;
}

float Controls::toast_opacity(std::int64_t now_us) const {
  if (brief_shown(now_us)) {
    const std::int64_t age = now_us - toast_at_us_;
    return 1.0F - ramp(age - (kToastUs - kFadeUs));
  }
  if (const Notice* notice = notice_at(now_us)) {
    const std::int64_t age = now_us - notice->at_us;
    return 1.0F - ramp(age - (notice->duration_us - kFadeUs));
  }
  return 0.0F;
}

// --- Recomposition ---

bool Controls::fading_in(std::int64_t now_us) const {
  return active_at_ && !left_ && now_us >= shown_since_ && now_us - shown_since_ < kFadeUs;
}

bool Controls::animating(std::int64_t now_us, bool paused) const {
  const float bar = opacity(now_us, paused);
  const float toast = toast_opacity(now_us);
  const bool morphing = paused_changed_us_ > 0 && now_us - paused_changed_us_ < kMorphUs;
  return (bar > 0.0F && bar < 1.0F) || toast > 0.0F || fading_in(now_us) || (bar > 0.0F && morphing) ||
         next_card_.moving(now_us) || skip_pill_.moving(now_us);
}

float Controls::play_pause_shape(std::int64_t now_us, bool paused) const {
  const float settled = paused ? 0.0F : 1.0F;
  if (reduced_motion()) return settled;
  // Le changement n'est daté qu'à la fin de l'image qui le voit (framed) : jusque-là, l'icône d'avant. Sans
  // quoi cette image montrait déjà l'icône d'arrivée, puis la transformation repartait de l'icône de départ :
  // un aller-retour à chaque lecture ou pause.
  if (paused != framed_paused_ && drawn_) return 1.0F - settled;
  if (paused_changed_us_ <= 0) return settled;
  const float t =
      std::clamp(static_cast<float>(now_us - paused_changed_us_) / static_cast<float>(kMorphUs), 0.0F, 1.0F);
  const float eased = 1.0F - (1.0F - t) * (1.0F - t) * (1.0F - t);  // rapide au départ, doux à l'arrivée
  return paused ? 1.0F - eased : eased;
}

namespace {

// Une empreinte des chapitres montrés : l'opening ou l'ending trouvé en pause doit paraître sur la barre
// sans attendre que la position avance.
std::uint64_t chapters_print(std::span<const ChapterMark> chapters) {
  std::uint64_t print = chapters.size();
  for (const ChapterMark& chapter : chapters)
    print = print * 1'000'003U + static_cast<std::uint64_t>(chapter.start_us);
  return print;
}

}  // namespace

bool Controls::needs_frame(std::int64_t now_us, const ControlsView& view, bool input_pending) const {
  if (framed_at_ && now_us - *framed_at_ < kUiFrameUs) return false;
  if (next_card_.moving(now_us) || skip_pill_.moving(now_us)) return true;
  const bool visible = shown(now_us, view.paused) || toast_opacity(now_us) > 0.0F || fading_in(now_us);
  if (!visible) return drawn_;  // une dernière fois, pour ôter la barre de l'écran
  if (input_pending || !drawn_ || animating(now_us, view.paused) || view.paused != framed_paused_ ||
      chapters_print(view.chapters) != framed_chapters_)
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
  drawn_ = drawn;
}

}  // namespace kirari::app::play
