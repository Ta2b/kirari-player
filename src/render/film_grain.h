// La resynthèse du grain AV1 à l'affichage (docs/grain-av1.md) : le décodeur a laissé le grain de côté
// (--grain-split), la chaîne a travaillé sur l'image propre, l'écran rajoute le grain sur l'image montrée.
//
// Un hook de libplacebo sur RGB_INPUT, avant le grade, en trois passes :
//  1. l'image montrée réduite à la taille de la source décodée et repassée en YCbCr (matrice de la source) ;
//  2. le grain de libplacebo (pl_shader_film_grain, la synthèse de la norme AV1) sur ce YCbCr, puis l'écart
//     grainée − propre en RVB : le grain seul, modulé par la luma d'origine comme le ferait le décodeur ;
//  3. cet écart agrandi (Catmull-Rom) et ajouté à l'image montrée.
// Le grain garde ainsi la taille voulue par l'encodeur, quelle que soit celle de l'image agrandie. La chroma
// du grain est synthétisée en 4:4:4 : un grain de chroma plus fin que celui d'une source 4:2:0.
#pragma once

#include <cstdint>

#include <libplacebo/gpu.h>
#include <libplacebo/shaders/custom.h>
#include <libplacebo/shaders/film_grain.h>

#include "core/film_grain.h"

namespace kirari::render {

// La graine d'une image d'instant t = t_num / t_den dans sa paire : 0 pour une image source (le grain même du
// décodeur), un grain neuf pour une image intermédiaire, le même pour le même instant de la même paire.
// L'écran et l'export la calculent pareil.
inline std::uint64_t grain_salt(std::int64_t t_num, std::int64_t t_den) {
  return t_num != 0 ? (static_cast<std::uint64_t>(t_num) << 32U) ^ static_cast<std::uint64_t>(t_den) : 0;
}

// Les paramètres pour libplacebo ; salt comme pour FilmGrain::hook_for.
pl_film_grain_data film_grain_data(const Av1Grain& grain, std::uint64_t salt);

class FilmGrain {
 public:
  FilmGrain() = default;
  FilmGrain(const FilmGrain&) = delete;
  FilmGrain& operator=(const FilmGrain&) = delete;
  FilmGrain(FilmGrain&&) = delete;
  FilmGrain& operator=(FilmGrain&&) = delete;
  ~FilmGrain();

  // Le hook de l'image qui vient, nullptr sans grain. salt change la graine : 0 pour une image source (le
  // grain même du décodeur), une autre valeur pour chaque image intermédiaire, pour qu'un grain ne se fige
  // pas sur plusieurs images montrées.
  const pl_hook* hook_for(const Av1Grain* grain, std::uint64_t salt);

  // L'intensité du grain ajouté, de 0 (aucun : hook_for rend nullptr) à 1 (celui de l'encodeur) ; le réglage
  // Grain du menu, en %.
  void set_strength(double strength);
  double strength() const { return strength_; }

  // Passes réussies et échouées, pour le journal.
  std::uint64_t applied() const { return applied_; }
  std::uint64_t failed() const { return failed_; }

 private:
  static pl_hook_res run(void* priv, const pl_hook_params* params);
  pl_hook_res apply(const pl_hook_params& params);

  pl_hook hook_{};
  Av1Grain grain_{};
  std::uint64_t salt_ = 0;
  double strength_ = 1.0;
  pl_shader_obj state_ = nullptr;
  std::uint64_t applied_ = 0;
  std::uint64_t failed_ = 0;
};

}  // namespace kirari::render
