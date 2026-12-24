// AV1 grain resynthesis at display time (docs/av1-grain.md): the decoder left the grain aside
// (--grain-split), the chain worked on the clean image, the display adds the grain back onto the shown image.
//
// A libplacebo hook on RGB_INPUT, before the grade, in three passes:
// 1. the shown image downscaled to the decoded source size and converted back to YCbCr (the source's matrix);
// 2. libplacebo's grain (pl_shader_film_grain, the AV1 standard's synthesis) on this YCbCr, then the grained
//     − clean difference in RGB: the grain alone, modulated by the original luma as the decoder would do;
//  3. this difference upscaled (Catmull-Rom) and added to the shown image.
// The grain thus keeps the size the encoder intended, whatever the size of the upscaled image. The grain's
// chroma is synthesized in 4:4:4: a finer chroma grain than a 4:2:0 source's.
#pragma once

#include <cstdint>

#include <libplacebo/gpu.h>
#include <libplacebo/shaders/custom.h>
#include <libplacebo/shaders/film_grain.h>

#include "core/film_grain.h"

namespace kirari::render {

// The parameters for libplacebo; salt as for FilmGrain::hook_for.
pl_film_grain_data film_grain_data(const Av1Grain& grain, std::uint64_t salt);

class FilmGrain {
 public:
  FilmGrain() = default;
  FilmGrain(const FilmGrain&) = delete;
  FilmGrain& operator=(const FilmGrain&) = delete;
  FilmGrain(FilmGrain&&) = delete;
  FilmGrain& operator=(FilmGrain&&) = delete;
  ~FilmGrain();

  // The hook of the coming frame, nullptr without grain. salt changes the seed (core/film_grain.h,
  // grain_salt): 0 for a source frame (the decoder's own grain), another value for each intermediate frame,
  // so that grain does not freeze over several shown frames.
  const pl_hook* hook_for(const Av1Grain* grain, std::uint64_t salt);

  // The strength of the added grain, from 0 (none: hook_for returns nullptr) to 1 (the encoder's); the menu's
  // Grain setting, in %.
  void set_strength(double strength);
  double strength() const { return strength_; }

  // Successful and failed passes, for the log.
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
