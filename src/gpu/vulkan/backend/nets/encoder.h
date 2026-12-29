// The encoder of a fused engine in one launch, on cooperative matrices with float16 sums
// (shaders/fused_encode_rows.glsl): what RIFE's (nets/rife/encoder.h) and TemporalFix's (nets/tfix/encoder.h)
// share.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

#include "core/types.h"
#include "gpu/vulkan/backend/net/head_split.h"
#include "gpu/vulkan/backend/net/matrix_form.h"
#include "gpu/vulkan/backend/net/program.h"
#include "gpu/vulkan/backend/nets/kernel_weights.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"
#include "gpu/vulkan/compute/vulkan.h"

namespace kirari::gpu::vk {

// How the kernel is cut on a device.
struct EncoderCut {
  std::uint32_t teams = 8;       // subgroups of 32 of a group: strips 16 · teams features wide
  std::uint32_t groups = 32;     // that share the image: each makes a few rows more than its own
  bool weights_columns = false;  // the tiles of the weights stored in columns
  // DistilDRBA's: the last sums reach the invocations that write them by pixels, through shared memory; on
  // NVIDIA's cards, they hold them that way.
  bool by_pixels = false;
  net::MatrixForm form = net::MatrixForm::Whole;
  constexpr std::uint32_t lanes() const { return teams * 32; }
};
// The shared memory of a group. last_size: the vectors of the last layer per subgroup and step (LAST_SIZE).
constexpr std::uint32_t encoder_shared_bytes(std::uint32_t teams, std::uint32_t last_size) {
  return 16 * ((12 * (16 * teams + 2)) + (6 * (16 * teams + 1)) + (2 * teams * last_size));
}
// NVIDIA's cards with matrices and RADV on RDNA 4 (Target::matrix_columns_held), whose registers hold these
// weights beside the sums; nothing on another device.
std::optional<EncoderCut> encoder_cut(const net::Target& target, std::uint32_t last_size);

// The layers that the kernel shares: 3 × 3 Convs of 3 → 16 channels with stride 2, then of 16 → 16 twice,
// with one slope between 0 and 1.
bool encoder_takes(std::span<const net::ConvHead, 3> convs);
// Their weights as the kernel reads them, then `last` tiles of zeros for the network's own layer, from tile
// kEncoderLast on. The biases: sixteen values per layer, the last ones zeros too, then the slope.
inline constexpr std::size_t kEncoderLast = 21;
KernelWeights encoder_weights(std::span<const net::ConvHead, 3> convs, std::size_t last, bool columns);
// A weight in its tile of 16 × 16 halves, [input][output] or in columns.
void put_weight(KernelWeights& to, std::size_t tile, std::size_t input, std::size_t output, float w,
                bool columns);

// What an encoder stores: the colours of the image, then what the last layer gives.
struct EncoderTexels {
  std::array<VkImageView, 2> stored{};
  std::uintptr_t key = 0;  // of their set (ImageSet::key)
};
// A launch of a kernel of an encoder, on an image of which the network reads height × width pixels.
Done record_encoder(PipelineCache& pipelines, Recorder& recorder, std::string_view shader,
                    std::span<const std::uint32_t> constants, int height, int width, const BufferView& image,
                    const TakenWeights& weights, const EncoderTexels& texels, const EncoderCut& cut);
// The constants of fused_encode_rows.glsl. half: the network reads the image with its pixels averaged by
// fours.
constexpr std::array<std::uint32_t, 3> encode_rows_constants(const EncoderCut& cut, bool half) {
  return {cut.lanes(), cut.weights_columns ? 1U : 0U, half ? 1U : 0U};
}

}  // namespace kirari::gpu::vk
