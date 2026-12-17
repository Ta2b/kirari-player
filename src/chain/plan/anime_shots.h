// The "anime HDR" method per shot (--anime-shots, on by default; SDR output only, HDR output keeps the whole
// headroom: render::steady_hdr). Its highlight headroom (the scene's average luminance, fs_apl) is set by the
// pre-analysis, once per shot, and changes at the cut frame (a glide after the cut is visible, a change at
// the cut is masked by it). Surfaces keep the same lift from one shot to the next, without per-shot exposure
// (render::kAnimeLift).
#pragma once

#include <cstdint>
#include <vector>

#include "media/shot_cutter.h"
#include "render/grade_params.h"

namespace kirari::app::play {

inline constexpr std::int64_t kAnimeGlideUs = 250'000;  // the glide of the same shot better known

// The median APL of the known shots (nits); 0 without a shot.
double series_apl_of(const std::vector<media::Shot>& shots);

// The series of deep blacks that the grade shows: the known median, taken up at a cut only. It refines while
// the pre-analysis advances; taken up at once, the shadow moved in the middle of a shot. A gap under 1 % does
// not count. True if shown changed.
bool series_at_cut(double known, double& shown, bool cut);

// What the method keeps from a shot: its light.
struct AnimeShotLook {
  render::SceneLight light;
  friend bool operator==(const AnimeShotLook&, const AnimeShotLook&) = default;
};

// From one shot to the next: at a cut, the new shot at once (at the cut frame); outside a cut (the same shot
// better known, the seam between two analyses, a fade), a glide of kAnimeGlideUs from the shown value.
class AnimeGlide {
 public:
  void aim(const AnimeShotLook& target, std::int64_t now_us, bool cut);
  AnimeShotLook at(std::int64_t now_us) const;
  bool gliding(std::int64_t now_us) const;
  bool known() const { return known_; }

 private:
  AnimeShotLook from_;
  AnimeShotLook to_;
  std::int64_t start_us_ = 0;
  bool known_ = false;
};

}  // namespace kirari::app::play
