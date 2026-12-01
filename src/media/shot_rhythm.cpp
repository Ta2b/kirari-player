// Le rythme d'un plan (shot_rhythm.h) : par blocs de la grille, la part qui change d'une image à l'autre et
// le grain de ce qui ne bouge pas, puis les moyennes du plan.
#include "media/shot_rhythm.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace kirari::media {

namespace {

// Un bloc de la paire : son écart moyen |b − a| et sa luma moyenne la plus haute des deux images, en codes
// 8 bits.
struct BlockCodes {
  double change = 0.0;
  double light = 0.0;
};

BlockCodes block_codes(std::span<const float> previous, std::span<const float> luma, int width, int height,
                       int bx, int by) {
  constexpr int kSide = rhythm::kBlockPoints;
  double change = 0.0, before = 0.0, after = 0.0;
  int count = 0;
  for (int y = by * kSide; y < std::min(height, (by + 1) * kSide); ++y) {
    for (int x = bx * kSide; x < std::min(width, (bx + 1) * kSide); ++x) {
      const auto at =
          (static_cast<std::size_t>(y) * static_cast<std::size_t>(width)) + static_cast<std::size_t>(x);
      change += std::abs(static_cast<double>(luma[at]) - static_cast<double>(previous[at]));
      before += static_cast<double>(previous[at]);
      after += static_cast<double>(luma[at]);
      ++count;
    }
  }
  const double scale = 255.0 / static_cast<double>(count);
  return {.change = change * scale, .light = std::max(before, after) * scale};
}

}  // namespace

std::optional<RhythmPair> rhythm_pair_of(std::span<const float> previous, std::span<const float> luma,
                                         int width, int height) {
  if (width < 1 || height < 1) return std::nullopt;
  const auto points = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
  if (previous.size() != points || luma.size() != points) return std::nullopt;
  const int cols = (width + rhythm::kBlockPoints - 1) / rhythm::kBlockPoints;
  const int rows = (height + rhythm::kBlockPoints - 1) / rhythm::kBlockPoints;
  int moving = 0;
  int blocks = 0;
  double grain = 0.0;
  for (int by = 0; by < rows; ++by) {
    for (int bx = 0; bx < cols; ++bx) {
      const BlockCodes block = block_codes(previous, luma, width, height, bx, by);
      if (block.light < rhythm::kBlackCodes) continue;  // noir des deux côtés : bandes, fondu
      ++blocks;
      if (block.change >= rhythm::kMoveCodes) {
        ++moving;
      } else {
        grain += block.change;
      }
    }
  }
  RhythmPair pair;
  if (blocks == 0) return pair;  // une paire toute noire : rien ne bouge, aucun grain
  pair.changed = static_cast<float>(moving) / static_cast<float>(blocks);
  const int still = blocks - moving;
  pair.grain = still > 0 ? static_cast<float>(grain / still) : 0.0F;
  return pair;
}

bool held_pair(const RhythmPair& pair) {
  return pair.changed < rhythm::kHeldChanged;
}

bool strong_pair(const RhythmPair& pair) {
  return !held_pair(pair) && pair.changed >= rhythm::kStrongChanged;
}

float drawing_cadence(const ShotRhythm& rhythm) {
  if (rhythm.pairs == 0) return 0.0F;
  const std::uint32_t drawn = rhythm.pairs - std::min(rhythm.held, rhythm.pairs);
  // Aucun dessin nouveau sur tout le plan (un plan fixe) : autant d'images que de paires pour un dessin.
  return static_cast<float>(rhythm.pairs) / static_cast<float>(std::max<std::uint32_t>(drawn, 1));
}

void RhythmTotals::add(const RhythmPair& pair) {
  ++pairs_;
  const bool held = held_pair(pair);
  if (held) ++held_;
  if (strong_pair(pair)) ++strong_;
  if (!held) changed_ += pair.changed;
  grain_ += pair.grain;
  still_ += 1.0 - pair.changed;
}

ShotRhythm RhythmTotals::rhythm() const {
  ShotRhythm out{.pairs = pairs_, .held = held_, .strong = strong_};
  if (pairs_ == 0) return out;
  const auto n = static_cast<double>(pairs_);
  const std::uint32_t drawn = pairs_ - held_;
  out.changed = drawn > 0 ? static_cast<float>(changed_ / drawn) : 0.0F;
  out.grain = static_cast<float>(grain_ / n);
  out.still = static_cast<float>(still_ / n);
  return out;
}

std::optional<RhythmPair> RhythmProbe::push(std::vector<float> luma, int width, int height) {
  std::optional<RhythmPair> pair;
  if (width == width_ && height == height_) pair = rhythm_pair_of(previous_, luma, width, height);
  previous_ = std::move(luma);
  width_ = width;
  height_ = height;
  return pair;
}

}  // namespace kirari::media
