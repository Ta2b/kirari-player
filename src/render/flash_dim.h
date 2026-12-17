// L'atténuation des flashs dangereux à l'affichage (media/flash_dimmer.h, docs/flash-limiter.md) : un hook de
// libplacebo sur RGB, avant Anime4K, la netteté et le grade, qui multiplie la lumière de chaque point par le
// gain de sa case, interpolé entre les cases.
//
// Le gain s'applique en lumière linéaire (pl_shader_linearize sur l'espace de l'image à cette étape : SDR,
// PQ ou HLG), le même sur R, V et B : la teinte, les traits et le grain gardent leur forme, seule la lumière
// baisse. La grille est petite (16 × 9 cases au plus) : un tableau de variables, sans texture.
#pragma once

#include <array>
#include <cstdint>
#include <span>

#include <libplacebo/shaders/custom.h>

namespace kirari::render {

inline constexpr int kFlashDimMaxCells = 16 * 9;

class FlashDimHook {
 public:
  FlashDimHook() = default;
  FlashDimHook(const FlashDimHook&) = delete;
  FlashDimHook& operator=(const FlashDimHook&) = delete;
  FlashDimHook(FlashDimHook&&) = delete;
  FlashDimHook& operator=(FlashDimHook&&) = delete;
  ~FlashDimHook() = default;

  // Le hook de l'image qui vient, pour ses gains (w × h cases, ligne par ligne, de 0 à 1) ; nullptr si aucun
  // gain n'est sous 1, ou si la grille dépasse kFlashDimMaxCells.
  const pl_hook* hook_for(int w, int h, std::span<const float> gains);

  // Passes réussies et échouées, pour le journal.
  std::uint64_t applied() const { return applied_; }
  std::uint64_t failed() const { return failed_; }

 private:
  static pl_hook_res run(void* priv, const pl_hook_params* params);
  pl_hook_res apply(const pl_hook_params& params);

  pl_hook hook_{};
  int w_ = 0;
  int h_ = 0;
  std::array<float, kFlashDimMaxCells> gains_{};
  std::uint64_t applied_ = 0;
  std::uint64_t failed_ = 0;
};

}  // namespace kirari::render
