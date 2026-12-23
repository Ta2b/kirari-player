// The shared memory of the kernels on cooperative matrices: a coopMatLoad or coopMatStore on a Workgroup
// array wants each row of the matrix on 16 bytes (SPV_KHR_cooperative_matrix), and a driver places the arrays
// in the order it likes. With every array a multiple of 16 bytes, each one starts on 16 bytes in any order.
// The fused RIFE glue had 495 pairs of words before its tile: NVIDIA 580 (L4) put the tile 8 bytes off, the
// loads ignored the low bits of the address, and the picture was wrong (16 to 27 dB). Read from the embedded
// SPIR-V: no GPU, and no matrices in lavapipe.
#include <algorithm>
#include <cstdint>
#include <string>

#include <catch2/catch_test_macros.hpp>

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

}  // namespace
}  // namespace kirari::gpu::vk::test
