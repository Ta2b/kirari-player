// Grille libre du mode Rapide (free_grid.h, docs/interpolation.md) : les instants de sortie de chaque paire.
#include "core/free_grid.h"

#include <algorithm>
#include <format>
#include <string>
#include <utility>

namespace kirari::core {
namespace {

// Le vsync à x ou le premier après lui ; période 0 (VRR) : x tel quel.
std::int64_t up_to_vsync(std::int64_t x, std::int64_t period, std::int64_t origin) {
  if (period <= 0) return x;
  const std::int64_t r = ((x - origin) % period + period) % period;
  return r == 0 ? x : x + (period - r);
}

// L'horloge prédite où peut tomber la première image de la paire. Essai --marginal-service : elle attend
// aussi le coût fixe de la paire, que le retard mesuré ne porte pas (médiane de FrameLatency, faite surtout
// des images suivantes).
std::int64_t first_ready(const FreeInputs& inputs) {
  if (!inputs.fixed_us || inputs.ready_us == INT64_MIN) return inputs.ready_us;
  return inputs.ready_us + std::max<std::int64_t>(*inputs.fixed_us, 0);
}

}  // namespace

CadenceStep FreeGrid::origin(const SourceStamp& source, GridEvent event) {
  left_ = source;
  started_ = true;
  last_emitted_ = source.pts_us;
  next_due_.reset();
  CadenceStep step(event, {}, source.id);
  step.add({.t = {1, 1}, .pts_us = source.pts_us});
  return step;
}

std::expected<FreeGrid::Pair, CadenceStep> FreeGrid::pair_with(const SourceStamp& source) {
  if (source.epoch < epoch_) return std::unexpected(CadenceStep(GridEvent::Stale, {}, source.id));
  if (source.epoch > epoch_) {
    epoch_ = source.epoch;
    left_.reset();
  }
  if (!left_) return std::unexpected(origin(source, started_ ? GridEvent::NewEpoch : GridEvent::Start));
  if (!source.pts_us || !left_->pts_us) return std::unexpected(origin(source, GridEvent::InvalidPts));
  const std::int64_t g = *left_->pts_us;
  const std::int64_t d = *source.pts_us;
  if (d <= g) return std::unexpected(origin(source, GridEvent::PtsNotIncreasing));
  return Pair{.left = left_->id, .g = g, .d = d};
}

CadenceStep FreeGrid::push(const SourceStamp& source, const FreeInputs& inputs) {
  starved_ = false;
  const std::expected<Pair, CadenceStep> pair = pair_with(source);
  if (!pair) return pair.error();
  const std::int64_t g = pair->g;
  const std::int64_t d = pair->d;

  const std::int64_t gap = d - g;
  const std::int64_t vsync = std::max<std::int64_t>(inputs.vsync_period_us, 0);
  const std::int64_t min_gap = std::max<std::int64_t>({inputs.min_gap_us, vsync, 1});
  // Sans mesure, deux instants par paire ; jamais plus de kMaxInstantsPerPair dans une paire.
  const std::size_t limit = std::clamp<std::size_t>(inputs.max_instants, 1, kMaxInstantsPerPair);
  const std::int64_t step = pair_step(gap, inputs, vsync, min_gap);

  // Jamais avant l'horloge prédite (l'image serait passée en paraissant), jamais plus près que l'écart
  // minimal du dernier instant émis, jamais avant la paire : les instants d'avant sont abandonnés sans
  // calcul. Au-delà, le pas : la phase continue d'une paire à l'autre.
  // Sur écran fixe, l'instant monte au vsync suivant (jamais entre deux) ; `base` est l'instant idéal, avant
  // ce calage : le pas moyen reste celui du GPU et l'image tenue l'est un vsync de plus quand il le faut. Un
  // écart minimal de « une période et quelques µs » (arrondis) ne doit pas sauter un vsync de plus.
  // L'écart au dernier instant émis borne l'instant calé, jamais `base` : y recaler `base` perdrait l'avance
  // de l'arrondi à chaque vsync monté, et un pas à peine plus long que la période en sauterait un sur cinq
  // (mesuré sans VRR à 165 Hz : pas de 6,5 ms, 120 i/s au lieu de 153).
  // Sur écran fixe, l'écart dur ne dépasse pas une période : un plafond entre une et deux périodes (144 i/s à
  // 165 Hz) en aurait fait deux à chaque image, 82,5 i/s. Le pas de `base` garde la moyenne du plafond (des
  // écarts d'une et de deux périodes) ; la cadence Stable l'arrondit d'abord à un nombre entier de périodes.
  const std::int64_t spacing = vsync > 0 ? std::min(min_gap, vsync) - vsync / 8 : min_gap;
  const std::int64_t after_last = last_emitted_.value_or(INT64_MIN) + spacing;
  // Sans vsync (VRR), l'instant tel quel : il n'est jamais avant after_last.
  const auto on_vsync = [&](std::int64_t x) {
    return up_to_vsync(std::max(x, after_last), vsync, inputs.vsync_origin_us);
  };
  const bool phase = vsync > 0 && next_due_.has_value();  // écran fixe, phase reportée : `base` la garde
  const std::int64_t ready = first_ready(inputs);
  std::int64_t base = std::max({next_due_.value_or(INT64_MIN), phase ? INT64_MIN : after_last, ready, g + 1});
  std::int64_t t = on_vsync(base);
  // Le même premier instant sans l'échéance reportée : ce que la paire aurait eu si le pas ne l'avait pas
  // repoussée.
  const std::int64_t unheld = on_vsync(std::max({last_emitted_.value_or(INT64_MIN) + spacing, ready, g + 1}));
  CadenceStep out(GridEvent::Pair, pair->left, source.id);
  std::size_t emitted = 0;
  std::size_t interpolated = 0;
  // Un instant à moins d'un quart de pas de la source droite lui est ramené : l'image est la source elle-même
  // (aucune passe d'interpolation), décalée de quelques millisecondes au plus. Sur écran fixe (P3.37), le
  // vsync à moins d'une demi-période avant la source la montre telle quelle, à l'heure du vsync.
  const std::int64_t snap = vsync > 0 ? vsync / 2 : step / 4;
  bool source_shown = false;
  while (emitted < limit && t <= d) {
    const bool on_source = d - t < snap;
    const std::int64_t at = on_source && vsync <= 0 ? d : t;
    out.add({.t = on_source ? Ratio{1, 1} : Ratio{at - g, gap}, .pts_us = at});
    last_emitted_ = at;
    ++emitted;
    if (!on_source) ++interpolated;
    base = vsync > 0 ? base + step : at + step;
    t = on_vsync(std::max(base, at + spacing));  // VRR : base, que at + spacing ne dépasse jamais
    if (on_source) {
      source_shown = true;
      break;
    }
  }
  // Sur écran fixe, le vsync à moins d'une demi-période après la source la montre aussi telle quelle
  // (B12-04). Sans cela, la paire suivante la recalculerait par le réseau à t presque nul : une inférence de
  // plus et une image légèrement adoucie au lieu du dessin d'origine.
  if (vsync > 0 && !source_shown && emitted > 0 && emitted < limit && t > d && t - d < snap) {
    out.add({.t = {1, 1}, .pts_us = t});  // à l'heure du vsync, comme une source rattrapée avant lui
    last_emitted_ = t;
    ++emitted;
    base += step;  // la source a pris l'instant de `base` ; la paire suivante se cale après elle
  }
  if (emitted == 0) {
    // Le GPU ne tient pas une image dans cette paire : la source seule, comme sans interpolation. Sur écran
    // fixe, au vsync le plus proche de son pts (jamais plus près du dernier instant que l'écart minimal) :
    // hors de la grille, elle pourrait viser le vblank de l'image d'avant, et l'une des deux manquerait.
    const std::int64_t at =
        vsync > 0 ? on_vsync(std::max(d - vsync / 2, last_emitted_.value_or(INT64_MIN) + spacing)) : d;
    out.add({.t = {1, 1}, .pts_us = at});
    last_emitted_ = at;
    base = std::max(base, at + min_gap);
  }
  // Affamée par le pas : la source seule, alors qu'un instant tenait à un écart minimal avant elle.
  starved_ = interpolated == 0 && inputs.step_us > 0 && unheld <= d - min_gap;
  next_due_ = base;
  left_ = source;
  return out;
}

void FreeGrid::resync() {
  if (left_ && left_->pts_us) {
    last_emitted_ = left_->pts_us;
    next_due_.reset();
  }
}

void FreeGrid::reset() {
  left_.reset();
  next_due_.reset();
  last_emitted_.reset();
  periods_ = 1;
}

std::int64_t FreeGrid::pair_step(std::int64_t gap, const FreeInputs& inputs, std::int64_t vsync,
                                 std::int64_t min_gap) {
  const auto limit =
      static_cast<std::int64_t>(std::clamp<std::size_t>(inputs.max_instants, 1, kMaxInstantsPerPair));
  std::int64_t wanted = inputs.step_us > 0 ? inputs.step_us : gap / 2;
  if (inputs.fixed_us && inputs.step_us > 0) wanted = budget_step(gap, *inputs.fixed_us, inputs.step_us);
  // Le pas que le GPU et la limite d'instants demandent, puis l'écart minimal de l'écran.
  const std::int64_t need = std::max(wanted, (gap + limit - 1) / limit);
  if (!inputs.steady || vsync <= 0) {
    periods_ = 1;
    return std::max(need, min_gap);
  }
  // Le plafond aussi en périodes entières (144 i/s à 165 Hz : deux), hors de l'hystérésis du pas du GPU.
  const std::int64_t cap = std::max<std::int64_t>((min_gap - vsync / 32 + vsync - 1) / vsync, 1) * vsync;
  return std::max(cap, steady_step(need, vsync));
}

std::int64_t FreeGrid::budget_step(std::int64_t gap, std::int64_t fixed_us, std::int64_t marginal_us) {
  // Le compte n'est pas arrondi : la phase reportée d'une paire à l'autre alterne 4 et 5 images pour 4,7, et
  // le GPU, en avance de plusieurs slots, tient la moyenne. À l'équilibre, le pas moyen donne le même compte
  // (n · pas = écart, pas = F/n + c) ; il y arrive par la mesure des paires qu'il a lui-même réduites,
  // celui-ci d'une paire à la suivante. La source ne paraît que si un instant tombe près d'elle : son coût
  // est dans le coût fixe, et la paire ne compte pas sur elle pour une image de plus.
  const std::int64_t room = gap - std::max<std::int64_t>(fixed_us, 0);
  if (room <= marginal_us) return gap;  // la source seule, ou une image
  return (gap * marginal_us + room - 1) / room;
}

std::int64_t FreeGrid::steady_step(std::int64_t step, std::int64_t vsync) {
  // Une période et quelques µs (arrondis du passage au temps de contenu) restent une période.
  const std::int64_t slack = vsync / 32;
  const auto needed = static_cast<int>(std::max<std::int64_t>((step - slack + vsync - 1) / vsync, 1));
  // Monter tout de suite (sinon des images arrivent en retard) ; descendre seulement avec la marge.
  if (needed > periods_ ||
      static_cast<double>(step) <= kSteadyDown * static_cast<double>((periods_ - 1) * vsync))
    periods_ = needed;
  return static_cast<std::int64_t>(periods_) * vsync;
}

std::expected<void, Refusal> FreeGrid::flush(std::uint32_t epoch) {
  if (epoch < epoch_) {
    return std::unexpected(
        Refusal{RefusalCode::SequenceOrder, std::format("époque {} antérieure à {}", epoch, epoch_)});
  }
  epoch_ = epoch;
  reset();
  return {};
}

}  // namespace kirari::core
