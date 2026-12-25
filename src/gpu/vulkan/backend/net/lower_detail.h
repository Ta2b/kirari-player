// Tools shared by the lowering files (internal to the module).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "core/types.h"
#include "gpu/vulkan/backend/net/params.h"
#include "lower/graph.h"
#include "lower/memory_plan.h"

namespace kirari::gpu::vk::net::detail {

// TDesc of net_tensor.glsl: n, c, h, w, order, stored channels.
void put(std::vector<std::uint32_t>& push, const Desc4& d);
void put_f(std::vector<std::uint32_t>& push, float value);

// A refusal naming the operator and the node.
std::unexpected<Refusal> refuse_node(RefusalCode code, const lower::Node& node, std::string_view detail);
// The only node that reads v after node; nothing if there are several (v must then exist) or none.
std::optional<std::size_t> sole_reader(const lower::Graph& graph, std::size_t node, lower::TensorId v);
// Can v never be written, its only reader being fused with its producer: neither a graph output, nor stored
// in another tensor, nor the place of one.
bool unseen(const lower::Graph& graph, lower::TensorId v, std::span<const lower::Alias> aliases);
// Groups of a dispatch in y and z: the minimum Vulkan guarantees (maxComputeWorkGroupCount).
inline constexpr std::uint32_t kMaxGroups = 65535;
// Division rounded up: a number of groups or tiles, on 32 bits or, for a width in bytes or a product already
// widened, on 64.
constexpr std::uint32_t div_up(std::uint32_t a, std::uint32_t b) {
  return (a + b - 1) / b;
}
constexpr std::uint32_t div_up(std::uint64_t a, std::uint64_t b) {
  return static_cast<std::uint32_t>((a + b - 1) / b);
}
std::uint32_t count_of(const Desc4& d);
std::array<std::uint32_t, 4> dims_of(const Desc4& d);

constexpr std::uint32_t kIdentityPerm = 0U | (1U << 2U) | (2U << 4U) | (3U << 6U);

// Push block of net_copy.comp: views, box traversed, output offset, start, steps, perm.
struct CopyPush {
  std::array<std::uint32_t, 4> iter{};
  std::array<std::uint32_t, 4> out_offset{};
  std::array<std::int32_t, 4> start{};
  std::array<std::int32_t, 4> step{1, 1, 1, 1};
  std::uint32_t perm = kIdentityPerm;
};

// The push block of net_copy.comp: the two views then the block.
std::vector<std::uint32_t> copy_push(const Desc4& x, const Desc4& y, const CopyPush& c);

// Shared memory that the coopmat variant declares (net_conv_coopmat.glsl): two buffers of A (rows of kc / 8
// uvec4, plus one from kc = 32 on), the epilogue tile and two buffers of B, of kc rows of np output channels
// (rounded to 16) when B goes through shared memory (np > 0), of one uvec4 otherwise, which the kernel
// declares anyway. The count must equal the declaration: 32 forgotten bytes are enough to exceed
// maxComputeSharedMemorySize and lose the device.
std::uint32_t matrix_shared_bytes(std::uint32_t subgroups, std::uint32_t tm, std::uint32_t kc,
                                  std::uint32_t np);
// Halo variant (HALO, B never shared): two windows of hpix pixels instead of the two buffers of A, same row
// stride; only one (windows = 1) when a pack of kc channels takes them all.
std::uint32_t matrix_halo_shared_bytes(std::uint32_t subgroups, std::uint32_t kc, std::uint32_t hpix,
                                       std::uint32_t windows = 2);
// Pixels of the window of a halo group: its rows and its 16 output columns at stride (sh, sw), plus the halo;
// (rows + halo) × (16 + halo) at stride 1.
std::uint32_t matrix_halo_pixels(std::uint32_t rows, std::uint32_t kh, std::uint32_t kw, std::uint32_t dh,
                                 std::uint32_t dw, std::uint32_t sh = 1, std::uint32_t sw = 1);

// Epilogue of constants 0 to 29 shared by the convolution shaders (net_conv.comp).
struct ConvConstants {
  std::uint32_t tr = 0;
  std::uint32_t lr = 0;
  std::uint32_t crp = 1;
  std::uint32_t act = 0;
  float alpha = 0.0F;
  float lo = 0.0F;
  float hi = 0.0F;
  std::uint32_t residual = 0;  // 1: added before the activation; 2: gate (Epilogue::gate)
};
// Constants 0 to 29, in the order of the constant_ids of net_conv.comp and net_conv_coopmat.glsl.
std::vector<std::uint32_t> conv_constants(const Desc4& x, std::uint32_t tx, const Desc4& y, std::uint32_t ty,
                                          const Window& w, std::uint32_t groups, const ConvConstants& e);
// The shape computed by a Conv before its fused DepthToSpace: the layout (arrangement, stored channels) stays
// that of output y.
Desc4 result_desc(const Desc4& y, const lower::Epilogue& e);
// Behind those of every variant (net_conv_entry.glsl): the slope of the input's LeakyRelu, where there is
// one.
inline constexpr std::size_t kInSlopeConstant = 48;
// Constants of the fused DepthToSpace: block size (0 without), CRD order.
std::array<std::uint32_t, 2> space_constants(const lower::Epilogue& e);

}  // namespace kirari::gpu::vk::net::detail
