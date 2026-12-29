#include "gpu/vulkan/backend/nets/rife/encoder.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

#include "gpu/vulkan/compute/refuse.h"
#include "kernels/spec/rife_fused.h"

namespace kirari::gpu::vk {
namespace {

constexpr std::size_t kTile = 16;
constexpr std::size_t kPlanes = kernels::kFusedEncodePlanes;
constexpr std::size_t kLastTiles = 4;  // of the last layer: the features around a corner

bool fits(const net::ConvEncoder& encoder) {
  const net::ConvTail& tail = encoder.tail;
  return encoder_takes(encoder.convs) && tail.in_channels == static_cast<int>(kTile) &&
         tail.out_channels == static_cast<int>(kPlanes) && tail.weights.size() == kTile * kPlanes * 16 &&
         tail.bias.size() == kPlanes;
}

// The older kernel has two tiles for its first layer instead of three, by the 27 values of its window.
void put_window(KernelWeights& to, const net::ConvHead& conv, bool columns) {
  constexpr std::ptrdiff_t kHalves = kTile * kTile;
  to.weights.erase(to.weights.begin(), to.weights.begin() + kHalves);
  std::fill_n(to.weights.begin(), 2 * kHalves, std::uint16_t{0});
  for (std::size_t o = 0; o < kTile; ++o) {
    for (std::size_t input = 0; input < 27; ++input)
      put_weight(to, input / kTile, input % kTile, o,
                 conv.weights[(((o * 3) + (input % 3)) * 9) + (input / 3)], columns);
  }
}

// The last layer's tiles, the last ones: the pixels (2r + 1 + py, 2s + 1 + px) around the corner of the
// features (r + dy, s + dx), in the outputs 4 · (2 py + px) + c. The ConvTranspose adds feature i to pixel 2i
// − 1 + k with its weight k.
void put_corners(KernelWeights& to, const net::ConvTail& tail, bool columns) {
  const std::size_t first = (to.weights.size() / (kTile * kTile)) - kLastTiles;
  for (std::size_t corner = 0; corner < kLastTiles; ++corner) {
    for (std::size_t pixel = 0; pixel < 4; ++pixel) {
      const std::size_t ky = 2 + (pixel / 2) - (2 * (corner / 2));
      const std::size_t kx = 2 + (pixel % 2) - (2 * (corner % 2));
      for (std::size_t i = 0; i < kTile; ++i)
        for (std::size_t c = 0; c < kPlanes; ++c)
          put_weight(to, first + corner, i, (4 * pixel) + c,
                     tail.weights[((((i * kPlanes) + c) * 4 + ky) * 4) + kx], columns);
    }
  }
  for (std::size_t o = 0; o < kTile; ++o) to.bias[(3 * kTile) + o] = tail.bias[o % kPlanes];
}

}  // namespace

RifeEncoderCut rife_encoder_cut(const net::Target& target) {
  constexpr std::uint32_t kLastSize = 32;  // LAST_SIZE, rife_fused_encode_rows.comp
  if (const auto strips = encoder_cut(target, kLastSize)) return {.strips = *strips, .rows = true};
  RifeEncoderCut cut{.strips = {.weights_columns = target.weights_columns, .form = net::matrix_form(target)}};
  // A group holds the registers of a unit, or with two subgroups to a team, half of them.
  if (target.compute_units != 0) cut.strips.groups = target.compute_units * cut.split;
  return cut;
}

std::expected<KernelWeights, Refusal> rife_encoder_weights(const net::ConvEncoder& encoder,
                                                           const RifeEncoderCut& cut) {
  if (!fits(encoder))
    return refuse(RefusalCode::ShapeInvalid, "fused RIFE: encoder outside the kernel by matrices");
  const bool columns = cut.strips.weights_columns;
  KernelWeights out = encoder_weights(encoder.convs, kLastTiles, columns);
  if (!cut.rows) put_window(out, encoder.convs[0], columns);
  put_corners(out, encoder.tail, columns);
  return out;
}

Done record_rife_fused_encode(PipelineCache& pipelines, Recorder& recorder, const RifeTextures& textures,
                              unsigned slot, const BufferView& image, const TakenWeights& weights,
                              const RifeEncoderCut& cut) {
  const EncoderCut& strips = cut.strips;
  const auto stored = textures.stored_image(slot);
  const std::array rows = encode_rows_constants(strips, false);
  const std::array older{strips.lanes() * cut.split, cut.split, strips.weights_columns ? 1U : 0U};
  return record_encoder(pipelines, recorder, cut.rows ? "rife_fused_encode_rows" : "rife_fused_encode_matrix",
                        cut.rows ? rows : older, textures.height(), textures.width(), image, weights,
                        {.stored = stored, .key = textures.key()}, strips);
}

}  // namespace kirari::gpu::vk
