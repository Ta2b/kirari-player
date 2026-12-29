#include "gpu/vulkan/backend/nets/drba/encoder.h"

#include <array>
#include <cstddef>

#include "gpu/vulkan/backend/device/matrix_lanes.h"
#include "gpu/vulkan/compute/refuse.h"
#include "kernels/spec/drba_fused.h"

namespace kirari::gpu::vk {
namespace {

constexpr std::size_t kTile = 16;
constexpr std::size_t kChannels = kernels::kDrbaFusedEncodeChannels;
static_assert(kChannels == kTile);
constexpr std::size_t kLastTiles = 16;    // four pixels, by four features each
constexpr std::uint32_t kLastSize = 32;   // LAST_SIZE of the kernel, by the eight teams of encoder_cut
constexpr std::uint32_t kGivenSize = 16;  // and GIVEN_SIZE

}  // namespace

std::optional<EncoderCut> drba_encoder_cut(const net::Target& target) {
  const bool by_pixels = !target.nvidia_tiles;
  auto cut = encoder_cut(target, by_pixels ? kLastSize + kGivenSize : kLastSize);
  if (cut) cut->by_pixels = by_pixels;
  return cut;
}

std::expected<KernelWeights, Refusal> drba_encoder_weights(const net::ConvEncoder& encoder,
                                                           const EncoderCut& cut) {
  const net::ConvTail& tail = encoder.tail;
  if (!encoder_takes(encoder.convs) || tail.in_channels != static_cast<int>(kTile) ||
      tail.out_channels != static_cast<int>(kChannels) || tail.bias.size() != kChannels ||
      tail.weights.size() != kTile * kChannels * 16)
    return refuse(RefusalCode::ShapeInvalid, "fused DistilDRBA: encoder outside the kernel by matrices");
  // The channel in a column of the sums: an invocation of the kernel has four of them in a row.
  const auto channel = [&](std::size_t column) {
    return cut.by_pixels || cut.form == net::MatrixForm::Emulated ? column : channel_in_row(column);
  };
  KernelWeights out = encoder_weights(encoder.convs, kLastTiles, cut.weights_columns);
  // The pixel (2y + py, 2x + px) takes the features (y - 1 + py + ty, x - 1 + px + tx), and the ConvTranspose
  // adds the feature i to the pixel 2i - 1 + k with its weight k. Tiles: first those of the last row of
  // features that a pixel takes, then those of the first one; by pixels; by tx.
  for (std::size_t t = 0; t < kLastTiles; ++t) {
    const std::size_t ty = t < kLastTiles / 2 ? 1 : 0, py = t / 4 % 2, px = t / 2 % 2, tx = t % 2;
    const std::size_t ky = 3 - py - (2 * ty), kx = 3 - px - (2 * tx);
    for (std::size_t i = 0; i < kTile; ++i)
      for (std::size_t column = 0; column < kTile; ++column)
        put_weight(out, kEncoderLast + t, i, column,
                   tail.weights[((((i * kChannels) + channel(column)) * 4 + ky) * 4) + kx],
                   cut.weights_columns);
  }
  for (std::size_t column = 0; column < kTile; ++column)
    out.bias[(3 * kTile) + column] = tail.bias[channel(column)];
  return out;
}

Done record_drba_fused_encode(PipelineCache& pipelines, Recorder& recorder, int height, int width,
                              const BufferView& reduced, const TakenWeights& weights,
                              const EncoderTexels& texels, const EncoderCut& cut) {
  return record_encoder(pipelines, recorder,
                        cut.by_pixels ? "drba_fused_encode_pixels" : "drba_fused_encode_rows",
                        encode_rows_constants(cut, false), height, width, reduced, weights, texels, cut);
}

}  // namespace kirari::gpu::vk
