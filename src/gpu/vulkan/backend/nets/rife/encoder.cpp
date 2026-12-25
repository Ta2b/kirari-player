#include "gpu/vulkan/backend/nets/rife/encoder.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <format>
#include <string_view>
#include <vector>

#include "gpu/vulkan/backend/net/tile_place.h"
#include "gpu/vulkan/compute/kernel_dispatch.h"
#include "gpu/vulkan/compute/refuse.h"
#include "kernels/ref/half.h"
#include "kernels/spec/rife_fused.h"
#include "kirari_vk_backend_spirv.h"

namespace kirari::gpu::vk {
namespace {

constexpr std::size_t kTile = 16;
constexpr int kFeatures = 16;
// The first tile of each layer, and their number.
constexpr std::size_t kSecond = 2;
constexpr std::size_t kThird = 11;
constexpr std::size_t kLast = 20;
constexpr std::size_t kTiles = 24;

bool fits(const net::ConvEncoder& encoder) {
  for (std::size_t l = 0; l < encoder.convs.size(); ++l) {
    const net::ConvHead& conv = encoder.convs[l];
    const int in = l == 0 ? 3 : kFeatures;
    if (conv.in_channels != in || conv.out_channels != kFeatures || conv.bias.size() != kTile ||
        conv.weights.size() != kTile * static_cast<std::size_t>(in) * 9 ||
        conv.alpha != encoder.convs[0].alpha || conv.alpha < 0.0F || conv.alpha > 1.0F)
      return false;
  }
  return encoder.tail.in_channels == kFeatures && encoder.tail.out_channels == kernels::kFusedEncodePlanes &&
         encoder.tail.weights.size() == kTile * kernels::kFusedEncodePlanes * 16 &&
         encoder.tail.bias.size() == kernels::kFusedEncodePlanes;
}

}  // namespace

RifeEncoderCut rife_encoder_cut(const net::Target& target) {
  RifeEncoderCut cut{.weights_columns = target.weights_columns, .form = net::matrix_form(target)};
  // A group holds the registers of a unit, or with two subgroups to a team, half of them.
  if (target.compute_units != 0) cut.groups = target.compute_units * cut.split;
  return cut;
}

std::expected<KernelWeights, Refusal> rife_encoder_weights(const net::ConvEncoder& encoder, bool columns) {
  if (!fits(encoder))
    return refuse(RefusalCode::ShapeInvalid, "fused RIFE: encoder outside the kernel by matrices");
  KernelWeights out;
  out.weights.assign(kTiles * kTile * kTile, 0);
  const auto put = [&](std::size_t tile, std::size_t input, std::size_t output, float w) {
    const std::size_t at = net::tile_place(input, output, columns);
    out.weights[(tile * kTile * kTile) + at] = kernels::ref::float_to_half(w);
  };
  const auto conv = [&](std::size_t l, std::size_t o, std::size_t c, std::size_t tap) {
    const net::ConvHead& layer = encoder.convs[l];
    return layer.weights[(((o * static_cast<std::size_t>(layer.in_channels)) + c) * 9) + tap];
  };
  for (std::size_t o = 0; o < kTile; ++o) {
    for (std::size_t tap = 0; tap < 9; ++tap) {
      for (std::size_t c = 0; c < 3; ++c) {
        const std::size_t input = (3 * tap) + c;
        put(input / kTile, input % kTile, o, conv(0, o, c, tap));
      }
      for (std::size_t c = 0; c < kTile; ++c) {
        put(kSecond + tap, c, o, conv(1, o, c, tap));
        put(kThird + tap, c, o, conv(2, o, c, tap));
      }
    }
  }
  // The pixels (2r + 1 + py, 2s + 1 + px) around the corner of the features (r + dy, s + dx), in the outputs
  // 4 · (2 py + px) + c: the ConvTranspose adds feature i to pixel 2i − 1 + k with its weight k.
  constexpr std::size_t kPlanes = kernels::kFusedEncodePlanes;
  for (std::size_t corner = 0; corner < 4; ++corner) {
    for (std::size_t pixel = 0; pixel < 4; ++pixel) {
      const std::size_t ky = 2 + (pixel / 2) - (2 * (corner / 2));
      const std::size_t kx = 2 + (pixel % 2) - (2 * (corner % 2));
      for (std::size_t i = 0; i < kTile; ++i)
        for (std::size_t c = 0; c < kPlanes; ++c)
          put(kLast + corner, i, (4 * pixel) + c,
              encoder.tail.weights[((((i * kPlanes) + c) * 4 + ky) * 4) + kx]);
    }
  }
  for (const net::ConvHead& layer : encoder.convs)
    out.bias.insert(out.bias.end(), layer.bias.begin(), layer.bias.end());
  for (int pixel = 0; pixel < 4; ++pixel)
    out.bias.insert(out.bias.end(), encoder.tail.bias.begin(), encoder.tail.bias.end());
  out.bias.push_back(encoder.convs[0].alpha);
  return out;
}

Done record_rife_fused_encode_matrix(PipelineCache& pipelines, Recorder& recorder,
                                     const RifeTextures& textures, unsigned slot, const BufferView& image,
                                     const TakenWeights& weights, const RifeEncoderCut& cut) {
  const std::string shader = net::matrix_shader("rife_fused_encode_matrix", cut.form);
  constexpr std::uint32_t kSubgroup = 32;
  const std::array constants{cut.teams * cut.split * kSubgroup, cut.split, cut.weights_columns ? 1U : 0U};
  const std::array<std::uint32_t, 2> push{static_cast<std::uint32_t>(textures.height()),
                                          static_cast<std::uint32_t>(textures.width())};
  const std::array buffers{image, weights.weights(), weights.bias()};
  const auto stored = textures.stored_image(slot);
  const PipelineDesc desc{.shader = shader,
                          .constants = constants,
                          .buffers = static_cast<std::uint32_t>(buffers.size()),
                          .images = static_cast<std::uint32_t>(stored.size()),
                          .push_bytes = sizeof(push),
                          .spirv = net::spirv::words(shader),
                          .subgroup_size = net::matrix_form_subgroup(cut.form)};
  if (pipelines.rehearses(desc)) return {};
  auto pipeline = pipelines.get(desc);
  if (!pipeline) return std::unexpected(pipeline.error());
  return recorder.dispatch(**pipeline, buffers, stored, detail::bytes_of(push), {cut.groups, 1, 1},
                           DispatchOrder::AfterPrevious, textures.key());
}

}  // namespace kirari::gpu::vk
