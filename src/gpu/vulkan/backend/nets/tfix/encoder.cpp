#include "gpu/vulkan/backend/nets/tfix/encoder.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>

#include "gpu/vulkan/compute/refuse.h"
#include "kernels/spec/tfix_fused.h"

namespace kirari::gpu::vk {
namespace {

constexpr std::size_t kFeatures = 16;
constexpr std::size_t kTraits = kernels::kTfixTraits;
constexpr std::size_t kTaps = 3;
constexpr std::uint32_t kLastSize = 40;  // LAST_SIZE, tfix_fused_encode_rows.comp

std::span<const net::ConvHead, 3> shared_layers(const net::ConvTraits& encoder) {
  return std::span(encoder).first<3>();
}

bool fits(const net::ConvTraits& encoder) {
  const net::ConvHead& last = encoder.back();
  return encoder_takes(shared_layers(encoder)) && last.in_channels == static_cast<int>(kFeatures) &&
         last.out_channels == static_cast<int>(kTraits) &&
         last.weights.size() == kTraits * kFeatures * kTaps * kTaps && last.bias.size() == kTraits;
}

}  // namespace

std::optional<EncoderCut> tfix_encoder_cut(const net::Target& target, const net::ConvTraits& encoder) {
  if (!fits(encoder)) return std::nullopt;
  return encoder_cut(target, kLastSize);
}

std::expected<KernelWeights, Refusal> tfix_encoder_weights(const net::ConvTraits& encoder, bool columns) {
  if (!fits(encoder))
    return refuse(RefusalCode::ShapeInvalid, "fused TemporalFix: encoder outside the kernel by matrices");
  const net::ConvHead& last = encoder.back();
  KernelWeights out = encoder_weights(shared_layers(encoder), kTaps, columns);
  for (std::size_t c = 0; c < kTraits; ++c) {
    for (std::size_t i = 0; i < kFeatures; ++i) {
      const std::size_t taps = ((c * kFeatures) + i) * kTaps * kTaps;
      for (std::size_t row = 0; row < kTaps; ++row)
        for (std::size_t dx = 0; dx < kTaps; ++dx)
          put_weight(out, kEncoderLast + dx, i, (row * kTraits) + c,
                     last.weights[taps + ((kTaps - 1 - row) * kTaps) + dx], columns);
    }
  }
  std::ranges::copy(last.bias, out.bias.begin() + static_cast<std::ptrdiff_t>(3 * kFeatures));
  return out;
}

Done record_tfix_fused_encode(PipelineCache& pipelines, Recorder& recorder, const TfixSize& size,
                              const BufferView& rgb, const ImageViews& features, const TfixFrame& frame,
                              const TakenWeights& weights, const EncoderCut& cut) {
  recorder.hold(frame.images);
  const std::array stored{frame.stored(TfixPart::Image), features.stored};
  return record_encoder(pipelines, recorder, "tfix_fused_encode_rows", encode_rows_constants(cut, size.half),
                        size.height, size.width, rgb, weights, {.stored = stored, .key = frame.key}, cut);
}

}  // namespace kirari::gpu::vk
