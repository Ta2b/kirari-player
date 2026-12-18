// Warp after SPAN (upscale_stage.h, warps_spanned): each instant blends the two upscaled sources of its pair,
// including the first instant of a pair following a held drawing, whose SPAN reuses the previous buffer.
#include <cstdint>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "upscale_rig.h"

namespace kirari::app::play {
using namespace upscale_test;

TEST_CASE("Étage gpu : warp après SPAN, après un dessin tenu le premier instant lit b, pas a deux fois",
          "[app][stage]") {
  const bool poses = GENERATE(false, true);
  const float motion = GENERATE(0.0F, 500.0F);  // middle pass alone, or RIFE at each instant
  INFO("poses " << poses << ", mouvement " << motion);
  Rig rig;
  // A drawing on two frames, like anime: 3 holds 2's drawing, 5 holds 4's.
  rig.backend.score(SourceId{2}, SourceId{3}, 0.0, 10);
  rig.backend.score(SourceId{4}, SourceId{5}, 0.0, 10);
  rig.backend.motion_max(motion);
  rig.live->set_keep_poses(poses);
  UpscaleSetup s = rig.setup(true, Factor{.num = 3, .den = 1});
  s.rife = nullptr;
  s.rife_motion = &rig.motion;
  s.warp_after_span = true;
  rig.start(std::move(s));
  rig.feed(1, 6);
  REQUIRE(rig.collect(12));  // 6 sources, two instants in pairs (1, 2), (3, 4) and (5, 6)
  rig.stage.reset();
  // a is the upscale of the previous drawing (2's serves 3, 4's serves 5), b the source's.
  using Pair = std::pair<std::uint32_t, std::uint32_t>;
  CHECK(rig.backend.warp_pairs() == std::vector<Pair>{{1, 2}, {1, 2}, {2, 4}, {2, 4}, {4, 6}, {4, 6}});
  CHECK(rig.backend.count("engine span") == 4);  // 1, 2, 4 and 6: held drawings reuse the previous one
}

}  // namespace kirari::app::play
