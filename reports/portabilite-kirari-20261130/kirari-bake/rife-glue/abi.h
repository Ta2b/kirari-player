// SPDX-License-Identifier: MPL-2.0
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace kirari::bake::rife {

// Bloc de push constant commun. Pas exprimés en éléments, ou en groupes pour csteps avec VkMat pack4.
struct GlueParams {
  std::uint32_t width, height, reduce, flows;
  std::uint32_t pair_cstep, encode_a_cstep, encode_b_cstep, x_cstep;
  std::uint32_t encode_pitch, x_pitch;
  std::array<std::uint32_t, 4> scales, pitches, csteps;
};

static_assert(sizeof(GlueParams) == 88);
static_assert(offsetof(GlueParams, scales) == 40);
static_assert(offsetof(GlueParams, pitches) == 56);
static_assert(offsetof(GlueParams, csteps) == 72);

}  // namespace kirari::bake::rife
