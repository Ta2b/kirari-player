// La taille de travail de la chaîne : la source, réduite à la hauteur choisie, et bornée pour que le double
// de SPAN tienne dans la 4K.
#pragma once

#include "core/profile.h"

namespace kirari::app::play {

// Facteur des modèles SPAN d'AnimeJaNai HD : 2 (sortie 2H × 2W).
inline constexpr int kSpanFactor = 2;

namespace limits {
inline constexpr core::Range<int> kWorkHeight{0, 4320};  // 0 : la source telle quelle
}  // namespace limits

// Taille de travail logique : la source telle quelle, ou réduite à work_height lignes en gardant
// le rapport d'aspect (largeur paire à la réduction : 1920x1080 avec 720 donne 1280x720).
struct WorkSize {
  int width = 0;
  int height = 0;
  friend bool operator==(const WorkSize&, const WorkSize&) = default;
};
constexpr bool even_dimensions(int width, int height) {
  return width > 0 && height > 0 && width % 2 == 0 && height % 2 == 0;
}
WorkSize work_size(int width, int height, int work_height);
// SPAN tourne-t-il sur cette source (P3.19) ? Pas sans « Restaurer les traits » quand il faudrait la réduire.
bool span_runs(bool upscale, bool restore_lines, int source_height, int work_height);
// La sortie la plus grande que l'agrandissement ×2 rend : la 4K UHD. Une image de travail plus grande que la
// moitié (1920x1080) est réduite avant SPAN ou Anime4K, jamais doublée au-delà.
inline constexpr int kMaxOutputWidth = 3840;
inline constexpr int kMaxOutputHeight = 2160;
// La hauteur de travail qui garde le double d'une source width x height dans la 4K (largeur paire comprise).
int span_height_cap(int width, int height);
// La taille de travail que la chaîne joue, la seule à lire (A08-15) : les moteurs, l'anneau, l'étage et
// l'export la prennent ici. C'est work_size, sauf quand SPAN est demandé mais ne tourne pas faute de
// « Restaurer les traits » : la source est alors gardée telle quelle, jamais réduite pour rien. Quand SPAN
// tourne, l'image de travail tient dans la moitié de la 4K (span_height_cap) : une source 1440p avec
// « Source, sans réduction » est réduite à 1080p puis doublée en 2160p, pas en 2880p.
WorkSize chain_work_size(bool upscale, bool restore_lines, int width, int height, int work_height);

}  // namespace kirari::app::play
