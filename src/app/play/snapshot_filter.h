// Sélection diagnostique d'un instantané au moment où son RingFrame est réellement présenté.
#pragma once

#include <cstdint>
#include <optional>

#include "core/ring.h"

namespace kirari::app::play {

struct SnapshotFilter {
  bool interpolated = false;
  std::optional<std::int64_t> media_at_us;
  bool video_only = false;  // une vraie image de vidéo, sans interface ni incrustations dans le fichier
  bool presented = false;   // observation des codes de la cible vidéo, jamais un second rendu

  bool accepts(const RingFrame* frame) const {
    if (!interpolated && !media_at_us && !video_only && !presented)
      return true;  // comportement historique, écran de préparation inclus
    if (frame == nullptr) return false;
    if (interpolated && (frame->t_num <= 0 || frame->t_num >= frame->t_den || frame->left == frame->right ||
                         frame->scene_cut || frame->repeated))
      return false;
    return !media_at_us || (frame->pts_us != kNoPts && frame->pts_us >= *media_at_us);
  }
};

}  // namespace kirari::app::play
