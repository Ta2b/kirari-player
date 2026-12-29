// The loops that the engine's shaders ask a driver to unroll have a number of turns made of constants. Mesa
// 25.2, the one of Ubuntu 24.04, unrolls no other: with a bound taken from the loop around it, it keeps both
// loops, reads the registers of their arrays by an index and moves these to memory. A layer of 16 to 64
// channels in net_conv_resident_f16p, compiled for RDNA 2: 22,226 instructions and 24 KB of memory for each
// group of 32 lanes, instead of 1,292 and none. Mesa 26.3 unrolls them all, so that nothing shows it there.
#include <algorithm>
#include <array>
#include <span>
#include <string_view>

#include <catch2/catch_test_macros.hpp>

#include "kirari_vk_backend_spirv.h"
#include "spirv_shared.h"

namespace {

using namespace kirari::gpu::vk;

// The modules that keep such a loop.
constexpr std::array<std::string_view, 10> kApart = {
    // To rewrite: the cells of a group, or the steps of a row.
    "net_conv_held_wino_f16p",
    "net_conv_held_wino_f16",
    "net_conv_held_stride_f16p",
    "rife_fused_glue_held",
    // A loop in every version: the packs of a slice of the input channels.
    "net_conv_f16p",
    // Without spirv-opt, which would replace the variables that hold their constants: Valve's products, which
    // Mesa 25.2 does not have, and a kernel of NVIDIA's cards.
    "net_conv_resident_dot2_f16",
    "net_conv_lane_wino_dot2_f16",
    "tfix_fused_head_teams",
    "tfix_fused_head_teams_by8",
    // Four turns at most, over values that are in memory anyway.
    "drba_fused_entry",
};

TEST_CASE("Shaders: the loops to unroll have a constant number of turns", "[no_device][net][shaders]") {
#ifndef KIRARI_SPIRV_OPT_FOUND
  SKIP("built without spirv-opt, which leaves these constants in registers");
#endif
  int read = 0;
  for (const net::spirv::SpirvShader& shader : net::spirv::shaders()) {
    if (std::ranges::contains(kApart, shader.name)) continue;
    INFO(shader.name);
    const auto left = test::spirv_left_to_driver(shader.words);
    REQUIRE(left);
    CHECK(left->moving_loops == 0);
    ++read;
  }
  CHECK(read > 100);
}

}  // namespace
