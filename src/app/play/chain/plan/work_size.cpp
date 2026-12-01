// La taille de travail ; le contrat est dans work_size.h.
#include "app/play/chain/plan/work_size.h"

#include <algorithm>
#include <cmath>

namespace kirari::app::play {

bool span_runs(bool upscale, bool restore_lines, int source_height, int work_height) {
  if (!upscale) return false;
  return restore_lines || work_height <= 0 || source_height <= work_height;
}

WorkSize work_size(int width, int height, int work_height) {
  if (work_height <= 0 || height <= work_height || width <= 0 || height <= 0) return {width, height};
  const auto scaled = static_cast<int>(std::lround(static_cast<double>(width) * work_height / height));
  return {std::max(2, scaled + (scaled % 2)), work_height};
}

int span_height_cap(int width, int height) {
  constexpr int kHalfWidth = kMaxOutputWidth / 2;
  constexpr int kHalfHeight = kMaxOutputHeight / 2;
  if (width <= 0 || height <= 0) return kHalfHeight;
  // La source tient déjà dans la moitié de la 4K. Le plafond ne doit pas la réduire d'une ligne
  // quand sa hauteur est impaire ; les contraintes des réseaux se vérifient séparément.
  if (width <= kHalfWidth && height <= kHalfHeight) return kHalfHeight;
  int lines = std::min(kHalfHeight, static_cast<int>(static_cast<long long>(kHalfWidth) * height / width));
  lines -= lines % 2;
  // work_size arrondit la largeur puis la rend paire : une ligne de moins tant qu'elle dépasse.
  while (lines > 2 && work_size(width, height, lines).width > kHalfWidth) lines -= 2;
  return std::max(2, lines);
}

WorkSize chain_work_size(bool upscale, bool restore_lines, int width, int height, int work_height) {
  const bool runs = span_runs(upscale, restore_lines, height, work_height);
  if (upscale && !runs) return work_size(width, height, 0);
  if (!runs) return work_size(width, height, work_height);
  const int cap = span_height_cap(width, height);
  const int lines = work_height > 0 ? std::min(work_height, cap) : cap;
  return work_size(width, height, lines);
}

}  // namespace kirari::app::play
