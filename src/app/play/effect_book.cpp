#include "app/play/effect_book.h"

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <utility>

#include "core/frame.h"

namespace kirari::app::play {
namespace {

// Écart de PTS ordonnés, y compris de part et d'autre de zéro.
std::uint64_t pts_delta(std::int64_t from, std::int64_t to) {
  return static_cast<std::uint64_t>(to) - static_cast<std::uint64_t>(from);
}

std::int64_t shown_span(std::int64_t from, std::int64_t to) {
  if (from == kNoPts || to <= from) return 0;
  return static_cast<std::int64_t>(
      std::min(pts_delta(from, to), static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())));
}

// Une source au PTS de b est la preuve entière. Pour une synthèse, les deux IDs et l'intervalle doivent
// coïncider : Smooth peut interpoler vers un dessin beaucoup plus loin, même au PTS d'une copie tenue.
std::optional<float> proof_fraction(const EffectNote& note, std::int64_t pts, const RingFrame* frame) {
  if (!note.tiles || note.from_us == kNoPts || pts == kNoPts || pts <= note.from_us || pts > note.to_us)
    return std::nullopt;
  if (note.tiles->hold && note.left != note.right) return std::nullopt;
  if (frame == nullptr)
    return pts == note.to_us || (note.tiles->hold && !note.tiles->cut) ? std::optional(1.0F) : std::nullopt;
  if (frame->left == frame->right) return frame->right == note.right ? std::optional(1.0F) : std::nullopt;
  if (frame->left != note.left || frame->right != note.right || frame->t_num <= 0 ||
      frame->t_num >= frame->t_den)
    return std::nullopt;
  if (note.tiles->hold && !note.tiles->cut) return 1.0F;
  const double t = static_cast<double>(frame->t_num) / static_cast<double>(frame->t_den);
  const double elapsed = static_cast<double>(pts_delta(note.from_us, pts)) /
                         static_cast<double>(pts_delta(note.from_us, note.to_us));
  return static_cast<float>(std::clamp(std::min(t, elapsed), 0.0, 1.0));
}

}  // namespace

render::EffectTiles effect_tiles_of(const kernels::SceneMotion& scene, int work_width, int work_height,
                                    std::int64_t span_us, bool cut,
                                    std::span<const std::uint8_t> current_brightening) {
  render::EffectTiles out;
  out.span_us = span_us;
  out.cut = cut || scene.cut_likely;
  // Une paire qui enjambe une coupe compare deux plans : NVOF y voit des effets là où il n'y en a pas (un
  // amas de 243 tuiles dans un fond sombre). Sans tuiles, la coupe remet le masque au neutre.
  if (out.cut || scene.fade) return out;
  const auto count =
      static_cast<std::size_t>(std::max(scene.cols, 0)) * static_cast<std::size_t>(std::max(scene.rows, 0));
  if (count == 0 || scene.tiles.size() != count || scene.tile_px <= 0 || work_width <= 0 || work_height <= 0)
    return out;  // vide : le masque revient vers le neutre
  out.cols = scene.cols;
  out.rows = scene.rows;
  out.cover_x = static_cast<double>(scene.cols * scene.tile_px) / work_width;
  out.cover_y = static_cast<double>(scene.rows * scene.tile_px) / work_height;
  out.effect.assign(count, 1.0F);
  out.sure.assign(count, 0.0F);
  if (current_brightening.size() == count)
    for (std::size_t i = 0; i < count; ++i)
      if (current_brightening[i] == 1U) out.sure[i] = 1.0F;
  return out;
}

std::optional<render::EffectTiles> effect_tiles_for_pair(const kernels::SceneMotion* scene, int work_width,
                                                         int work_height, std::int64_t span_us, bool cut,
                                                         std::span<const std::uint8_t> current_brightening,
                                                         bool same_source) {
  if (cut || (scene != nullptr && scene->cut_likely)) {
    render::EffectTiles tiles;
    tiles.cut = true;
    tiles.span_us = span_us;
    return tiles;
  }
  if (scene != nullptr && scene->fade)
    return effect_tiles_of(*scene, work_width, work_height, span_us, false);
  if (same_source) {
    render::EffectTiles tiles;
    tiles.hold = true;
    tiles.span_us = span_us;
    return tiles;
  }
  if (scene == nullptr) return std::nullopt;
  return effect_tiles_of(*scene, work_width, work_height, span_us, false, current_brightening);
}

bool effect_can_boost(const std::optional<EffectNote>& note) {
  if (!note || !note->tiles || note->tiles->cut) return false;
  if (note->tiles->hold) return note->left == note->right;
  return std::ranges::any_of(note->tiles->sure, [](float v) { return v > 0.0F; });
}

void EffectBook::add(EffectNote note) {
  if (!note.tiles || note.from_us == kNoPts || note.to_us == kNoPts || note.to_us <= note.from_us) return;
  const std::scoped_lock lock(mutex_);
  notes_[next_] = std::move(note);
  next_ = (next_ + 1) % kKept;
  count_ = std::min(count_ + 1, kKept);
}

std::optional<EffectNote> EffectBook::at(std::uint32_t epoch, std::int64_t pts_us) const {
  if (pts_us == kNoPts) return std::nullopt;
  const std::scoped_lock lock(mutex_);
  const EffectNote* interval = nullptr;
  for (std::size_t k = 1; k <= count_; ++k) {
    const EffectNote& note = notes_[(next_ + kKept - k) % kKept];
    if (note.epoch != epoch || !note.tiles || pts_us <= note.from_us) continue;
    if (pts_us == note.to_us) return note;
    if (!interval && pts_us < note.to_us) interval = &note;
  }
  return interval ? std::optional(*interval) : std::nullopt;
}

std::optional<EffectNote> EffectBook::for_source(std::uint32_t epoch, std::int64_t pts_us,
                                                 std::optional<SourceId> source_id) const {
  if (pts_us == kNoPts) return std::nullopt;
  const std::scoped_lock lock(mutex_);
  for (std::size_t k = 1; k <= count_; ++k) {
    const EffectNote& note = notes_[(next_ + kKept - k) % kKept];
    if (note.epoch == epoch && note.to_us == pts_us && note.tiles && (!source_id || note.right == *source_id))
      return note;
  }
  return std::nullopt;
}

void EffectBook::clear() {
  const std::scoped_lock lock(mutex_);
  for (EffectNote& note : notes_) note.tiles.reset();
  count_ = 0;
  next_ = 0;
}

EffectSummary effect_summary(const render::EffectMask& mask, bool on) {
  EffectSummary out{.on = on && !mask.values().empty(), .cols = mask.cols(), .rows = mask.rows()};
  if (!out.on) return out;
  for (const float v : mask.values()) out.held += 1.0 - static_cast<double>(v);
  const auto tiles = static_cast<double>(mask.values().size());
  out.held /= tiles;
  out.sure =
      static_cast<double>(std::ranges::count_if(mask.sure(), [](float v) { return v > 0.5F; })) / tiles;
  return out;
}

void EffectTally::count(bool noted, bool on, const render::EffectMask& mask, std::int64_t pts_us) {
  ++images_;
  if (noted) ++noted_;
  const EffectSummary seen = effect_summary(mask, on);
  if (!seen.on) return;
  ++masked_;
  held_sum_ += seen.held;
  if (pts_us != kNoPts && seen.sure >= kTallyEffectShare)
    keep(Moment{.pts_us = pts_us, .effect = seen.sure, .held = seen.held});
}

void EffectTally::keep(Moment moment) {
  // Un moment plus fort à moins de 10 s l'emporte ; sinon celui-ci remplace les plus faibles de son
  // voisinage, puis le plus faible de tous.
  const auto near = [&](const Moment& kept) {
    return kept.effect > 0.0 && std::abs(kept.pts_us - moment.pts_us) < kTallySpacingUs;
  };
  for (const Moment& kept : moments_) {
    if (near(kept) && kept.effect >= moment.effect) return;
  }
  for (Moment& kept : moments_) {
    if (near(kept)) kept = Moment{};
  }
  std::ranges::sort(moments_, std::ranges::greater{}, &Moment::effect);
  if (moment.effect > moments_.back().effect) moments_.back() = moment;
  std::ranges::sort(moments_, std::ranges::greater{}, &Moment::effect);
}

bool EffectFollower::show(const std::optional<EffectNote>& note, std::int64_t pts_us,
                          std::optional<std::uint32_t> frame_epoch, const RingFrame* frame) {
  const std::uint64_t before = mask_.serial();
  // Un ring recréé peut réutiliser époque, PTS et identifiants de source. La preuve d'une chaîne
  // précédente ne doit ni court-circuiter la nouvelle note, ni amorcer sa montée.
  if (frame && last_frame_ && frame->generation != last_frame_->generation) reset();
  if (frame_epoch) {
    if (epoch_ && *epoch_ != *frame_epoch) reset();
    epoch_ = frame_epoch;
  }
  // Un même emplacement représenté est encore exactement la même image, même si sa note vient de
  // sortir de l'anneau de preuves. Un autre slot, une autre paire ou une autre fraction ne l'est pas.
  const bool represented = frame && last_frame_ && frame->generation == last_frame_->generation &&
                           frame->slot == last_frame_->slot &&
                           frame->ready_value == last_frame_->ready_value &&
                           frame->epoch == last_frame_->epoch && pts_us == last_frame_->pts_us &&
                           frame->left == last_frame_->left && frame->right == last_frame_->right &&
                           frame->t_num == last_frame_->t_num && frame->t_den == last_frame_->t_den;
  last_frame_ = frame == nullptr ? std::nullopt : std::optional(*frame);
  const std::optional<float> fraction = note && (!frame_epoch || note->epoch == *frame_epoch)
                                            ? proof_fraction(*note, pts_us, frame)
                                            : std::nullopt;
  if (!fraction) {
    if (represented) return mask_.serial() != before;
    // Pas de carte pour l'image montrée : vers le neutre, au temps écoulé entre deux images montrées (une
    // image représentée ne compte pas ; un pts inconnu ou qui recule, comme une image à 23,976 i/s).
    const bool was_seen = std::exchange(seen_, false);
    if (mask_.neutral()) {
      last_pts_ = pts_us;
      return mask_.serial() != before;
    }
    if (!was_seen && pts_us != kNoPts && last_pts_ && *last_pts_ == pts_us) return mask_.serial() != before;
    const std::int64_t span = last_pts_ ? shown_span(*last_pts_, pts_us) : 0;
    last_pts_ = pts_us;
    mask_.relax(span);
    return mask_.serial() != before;
  }
  const bool same = seen_ && epoch_ == note->epoch && from_us_ == note->from_us && to_us_ == note->to_us &&
                    left_ == note->left && right_ == note->right;
  // Une vraie tenue ou une représentation de la même source ne fait pas monter artificiellement l'effet.
  if (same && (note->tiles->hold || (last_pts_ && *last_pts_ == pts_us && last_fraction_ == *fraction) ||
               (last_fraction_ == 1.0F && *fraction == 1.0F))) {
    last_pts_ = pts_us;
    return mask_.serial() != before;
  }
  if (epoch_ && *epoch_ != note->epoch) reset();  // saut ou rechargement
  // Une tenue n'autorise à conserver le guide que si le dessin précédent a été effectivement suivi.
  if (note->tiles->hold && (!seen_ || !last_pts_ || *last_pts_ != note->from_us || right_ != note->left))
    mask_.relax(note->tiles->span_us);
  // Les synthèses successives font avancer la montée à leur cadence, pas d'une paire entière à chaque
  // présentation. Le grade des sources (frame == nullptr) garde le pas de la paire et le PTS exact.
  std::int64_t span = 0;
  if (frame != nullptr) {
    const auto from = last_pts_ && *last_pts_ >= note->from_us ? *last_pts_ : note->from_us;
    span = shown_span(from, pts_us);
  }
  last_pts_ = pts_us;
  last_fraction_ = *fraction;
  epoch_ = note->epoch;
  from_us_ = note->from_us;
  to_us_ = note->to_us;
  left_ = note->left;
  right_ = note->right;
  seen_ = true;
  mask_.update(*note->tiles, *fraction, span);
  return mask_.serial() != before;
}

bool EffectFollower::source(std::uint32_t epoch, std::int64_t pts_us, const std::optional<EffectNote>& note) {
  return show(note && note->to_us == pts_us ? note : std::nullopt, pts_us, epoch);
}

void EffectFollower::reset() {
  mask_.reset();
  epoch_.reset();
  seen_ = false;
  last_fraction_ = 0.0F;
  last_pts_.reset();
  last_frame_.reset();
}

}  // namespace kirari::app::play
