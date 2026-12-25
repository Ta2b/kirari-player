// The shared memory of the kernels on cooperative matrices: a coopMatLoad or coopMatStore on a Workgroup
// array wants each row of the matrix on 16 bytes (SPV_KHR_cooperative_matrix), and a driver places the arrays
// in the order it likes. With every array a multiple of 16 bytes, each one starts on 16 bytes in any order.
// The fused RIFE glue had 495 pairs of words before its tile: NVIDIA 580 (L4) put the tile 8 bytes off, the
// loads ignored the low bits of the address, and the picture was wrong (16 to 27 dB). And the count that the
// host makes of this memory for the coopmat variant, which bounds its settings, equal to what the module
// declares with its constants: 32 bytes apart have already lost the device. Read from the embedded SPIR-V: no
// GPU, and no matrices in lavapipe.
#include <algorithm>
#include <cstdint>
#include <map>
#include <span>
#include <string>

#include <catch2/catch_test_macros.hpp>

#include "gpu/vulkan/backend/net/lower_detail.h"
#include "kirari_vk_backend_spirv.h"
#include "kirari_vk_compute_spirv.h"
#include "spirv_shared.h"

namespace kirari::gpu::vk::test {
namespace {

// Checks a module at its default constants; true if it uses matrices and shared memory.
bool check_module(const std::string& name, std::span<const std::uint32_t> words) {
  if (!spirv_uses_matrices(words)) return false;
  INFO(name);
  const auto sizes = spirv_shared_sizes(words, {});
  REQUIRE(sizes);
  for (const std::uint64_t bytes : *sizes) {
    INFO("array of " << bytes << " bytes");
    CHECK(bytes % 16 == 0);
  }
  return !sizes->empty();
}

std::uint64_t declared_bytes(const std::map<std::uint32_t, std::uint32_t>& constants) {
  const std::span<const std::uint32_t> words = net::spirv::words("net_conv_coopmat_f16");
  REQUIRE_FALSE(words.empty());
  return spirv_shared_bytes(words, constants).value_or(0);
}

// B in shared memory or not, in subgroups of 32. SpecId: 13 COUT, 30 TM, 31 WG, 32 SGS, 33 KC, 36 SHARED_B.
void check_tiles(std::uint32_t subgroups, std::uint32_t tm, std::uint32_t kc, std::uint32_t tiles) {
  for (const std::uint32_t shared_b : {0U, 1U}) {
    INFO(subgroups << " subgroups, tm " << tm << ", kc " << kc << ", " << tiles << " tiles, B " << shared_b);
    CHECK(declared_bytes(
              {{13, tiles * 16}, {30, tm}, {31, subgroups * 32}, {32, 32}, {33, kc}, {36, shared_b}}) ==
          net::detail::matrix_shared_bytes(subgroups, tm, kc, shared_b == 1 ? tiles * 16 : 0));
  }
}

// Halo tiles of a 3 × 3 Conv, B never shared (SpecId 10: CIN, 64 channels in several packs, hence two
// windows; 16 and 17: KH, KW; 20 and 21: DH, DW; 38: HALO).
void check_halo_tiles(std::uint32_t subgroups, std::uint32_t tm) {
  for (const std::uint32_t kc : {16U, 32U}) {
    INFO(subgroups << " subgroups, tm " << tm << ", kc " << kc);
    const std::uint32_t hpix = net::detail::matrix_halo_pixels(subgroups * tm, 3, 3, 1, 1);
    CHECK(declared_bytes({{10, 64},
                          {13, 48},
                          {16, 3},
                          {17, 3},
                          {20, 1},
                          {21, 1},
                          {30, tm},
                          {31, subgroups * 32},
                          {32, 32},
                          {33, kc},
                          {38, 1}}) == net::detail::matrix_halo_shared_bytes(subgroups, kc, hpix));
  }
}

TEST_CASE("Cooperative matrices: every shared array takes a multiple of 16 bytes",
          "[vk_backend][shared][no_device]") {
  int fused = 0;
  for (const auto& shader : spirv::shaders())
    fused += check_module(std::string(shader.name), shader.words) ? 1 : 0;
  int convs = 0;
  for (const auto& shader : net::spirv::shaders())
    convs += check_module(std::string(shader.name), shader.words) ? 1 : 0;
  CHECK(fused >= 5);
  CHECK(convs > 0);
}

TEST_CASE("Cooperative matrices: the host counts the shared memory of the coopmat variant",
          "[vk_backend][shared][no_device]") {
  for (const std::uint32_t subgroups : {1U, 2U, 4U, 8U}) {
    for (const std::uint32_t tm : {1U, 2U, 4U}) {
      for (const std::uint32_t kc : {16U, 32U, 64U}) {
        for (const std::uint32_t tiles : {1U, 3U, 16U}) check_tiles(subgroups, tm, kc, tiles);
      }
      check_halo_tiles(subgroups, tm);
    }
  }
}

}  // namespace
}  // namespace kirari::gpu::vk::test
