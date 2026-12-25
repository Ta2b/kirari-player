#include "gpu/vulkan/backend/nets/encoder.h"

#include <algorithm>
#include <string>

#include "gpu/vulkan/backend/net/tile_place.h"
#include "gpu/vulkan/compute/kernel_dispatch.h"
#include "kernels/ref/half.h"
#include "kirari_vk_backend_spirv.h"

namespace kirari::gpu::vk {
namespace {

constexpr std::size_t kSide = 16;  // of a tile, and the channels of a feature
constexpr std::size_t kTaps = 9;
// The first tile of the second layer and of the third.
constexpr std::size_t kSecond = 3;
constexpr std::size_t kThird = 12;

float weight_of(const net::ConvHead& conv, std::size_t output, std::size_t input, std::size_t tap) {
  return conv.weights[(((output * static_cast<std::size_t>(conv.in_channels)) + input) * kTaps) + tap];
}

}  // namespace

std::optional<EncoderCut> encoder_cut(const net::Target& target, std::uint32_t last_size) {
  EncoderCut cut{.weights_columns = target.weights_columns, .form = net::matrix_form(target)};
  if (!target.nvidia_tiles || !target.matrix_units || !target.matrix_first || !target.matrix_f16_acc ||
      target.max_shared_memory < encoder_shared_bytes(cut.teams, last_size) ||
      target.max_workgroup_invocations < cut.lanes())
    return std::nullopt;
  if (target.compute_units != 0) cut.groups = target.compute_units;
  return cut;
}

bool encoder_takes(std::span<const net::ConvHead, 3> convs) {
  return std::ranges::all_of(convs, [&](const net::ConvHead& conv) {
    const std::size_t in = &conv == convs.data() ? 3 : kSide;
    return conv.in_channels == static_cast<int>(in) && conv.out_channels == static_cast<int>(kSide) &&
           conv.weights.size() == kSide * in * kTaps && conv.bias.size() == kSide &&
           conv.alpha == convs[0].alpha && conv.alpha >= 0.0F && conv.alpha <= 1.0F;
  });
}

void put_weight(KernelWeights& to, std::size_t tile, std::size_t input, std::size_t output, float w,
                bool columns) {
  to.weights[(tile * kSide * kSide) + net::tile_place(input, output, columns)] =
      kernels::ref::float_to_half(w);
}

KernelWeights encoder_weights(std::span<const net::ConvHead, 3> convs, std::size_t last, bool columns) {
  KernelWeights out;
  out.weights.assign((kEncoderLast + last) * kSide * kSide, 0);
  for (std::size_t o = 0; o < kSide; ++o) {
    // A tile per row of the image: its inputs are the pixels of a feature and of the one before it, the reds
    // of two, their greens, their blues, two zeros. The first of these four pixels is no tap's.
    for (std::size_t tap = 0; tap < kTaps; ++tap) {
      const std::size_t pixel = (tap % 3) + 1;
      for (std::size_t c = 0; c < 3; ++c)
        put_weight(out, tap / 3, (pixel / 2 * 8) + (2 * c) + (pixel % 2), o, weight_of(convs[0], o, c, tap),
                   columns);
      for (std::size_t i = 0; i < kSide; ++i) {
        put_weight(out, kSecond + tap, i, o, weight_of(convs[1], o, i, tap), columns);
        put_weight(out, kThird + tap, i, o, weight_of(convs[2], o, i, tap), columns);
      }
    }
  }
  for (const net::ConvHead& conv : convs) out.bias.insert(out.bias.end(), conv.bias.begin(), conv.bias.end());
  out.bias.resize(4 * kSide, 0.0F);
  out.bias.push_back(convs[0].alpha);
  return out;
}

Done record_encoder(PipelineCache& pipelines, Recorder& recorder, std::string_view shader,
                    std::span<const std::uint32_t> constants, int height, int width, const BufferView& image,
                    const TakenWeights& weights, const EncoderTexels& texels, const EncoderCut& cut) {
  const std::string name = net::matrix_shader(shader, cut.form);
  const std::array<std::int32_t, 2> push{height, width};
  const std::array buffers{image, weights.weights(), weights.bias()};
  const PipelineDesc desc{.shader = name,
                          .constants = constants,
                          .buffers = static_cast<std::uint32_t>(buffers.size()),
                          .images = static_cast<std::uint32_t>(texels.stored.size()),
                          .push_bytes = sizeof(push),
                          .spirv = net::spirv::words(name),
                          .subgroup_size = net::matrix_form_subgroup(cut.form)};
  if (pipelines.rehearses(desc)) return {};
  auto pipeline = pipelines.get(desc);
  if (!pipeline) return std::unexpected(pipeline.error());
  return recorder.dispatch(**pipeline, buffers, texels.stored, detail::bytes_of(push), {cut.groups, 1, 1},
                           DispatchOrder::AfterPrevious, texels.key);
}

}  // namespace kirari::gpu::vk
