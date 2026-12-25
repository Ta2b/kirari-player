#include "gpu/vulkan/compute/kernel_dispatch.h"

#include <array>
#include <format>
#include <string>
#include <vector>

namespace kirari::gpu::vk::detail {
namespace {

// The numbers of yuv.glsl follow the enumerations of kernels/spec/color.h.
static_assert(static_cast<int>(kernels::Format::Nv12) == 0 && static_cast<int>(kernels::Format::P010) == 1 &&
              static_cast<int>(kernels::Format::P016) == 2 &&
              static_cast<int>(kernels::Format::Yuv420p) == 3 &&
              static_cast<int>(kernels::Format::Yuv420p10) == 4 &&
              static_cast<int>(kernels::Format::Yuv444p16) == 5);
static_assert(static_cast<int>(kernels::Matrix::Bt601) == 0 &&
              static_cast<int>(kernels::Matrix::Bt709) == 1 &&
              static_cast<int>(kernels::Matrix::Bt2020Ncl) == 2);
static_assert(static_cast<int>(kernels::Range::Limited) == 0 && static_cast<int>(kernels::Range::Full) == 1);

}  // namespace

std::array<std::uint32_t, 6> yuv_constants(kernels::Format format, kernels::Matrix matrix,
                                           kernels::Range range) {
  const kernels::FormatInfo info = kernels::info(format);
  return {static_cast<std::uint32_t>(format), static_cast<std::uint32_t>(matrix),
          static_cast<std::uint32_t>(range),  static_cast<std::uint32_t>(info.bytes),
          info.interleaved ? 1U : 0U,         info.subsampled ? 1U : 0U};
}

Done check_color(const ColorSpec& color) {
  if (static_cast<int>(color.matrix) > static_cast<int>(kernels::Matrix::Bt2020Ncl) ||
      static_cast<int>(color.range) > static_cast<int>(kernels::Range::Full) ||
      static_cast<int>(color.siting) > static_cast<int>(kernels::Siting::TopLeft)) {
    return refuse(RefusalCode::InputMismatch,
                  std::format("unknown color: matrix {}, range {}, siting {}", static_cast<int>(color.matrix),
                              static_cast<int>(color.range), static_cast<int>(color.siting)));
  }
  return {};
}

Done check_filter(kernels::Filter filter) {
  if (static_cast<int>(filter) > static_cast<int>(kernels::Filter::Area)) {
    return refuse(RefusalCode::InputMismatch, std::format("unknown filter {}", static_cast<int>(filter)));
  }
  return {};
}

std::expected<WeightViews, Refusal> record_weights(Recorder& recorder, const WeightTable& table) {
  auto start = recorder.constants(std::as_bytes(std::span(table.start)));
  if (!start) return std::unexpected(start.error());
  auto weights = recorder.constants(std::as_bytes(std::span(table.w)));
  if (!weights) return std::unexpected(weights.error());
  return WeightViews{.start = *start, .weights = *weights, .taps = table.taps};
}

std::expected<ChromaUpsampling, Refusal> prepare_chroma(Recorder& recorder, kernels::Format format,
                                                        kernels::Siting siting, kernels::Filter filter,
                                                        std::uint32_t width, std::uint32_t height) {
  const std::uint32_t cw = chroma_width(format, width);
  const std::uint32_t ch = chroma_height(format, height);
  const kernels::ChromaShift shift = kernels::chroma_shift_up(siting);
  auto wx = compute_weights(static_cast<int>(cw), static_cast<int>(width), shift.x, filter);
  if (!wx) return std::unexpected(wx.error());
  auto wy = compute_weights(static_cast<int>(ch), static_cast<int>(height), shift.y, filter);
  if (!wy) return std::unexpected(wy.error());
  auto tx = record_weights(recorder, *wx);
  if (!tx) return std::unexpected(tx.error());
  auto ty = record_weights(recorder, *wy);
  if (!ty) return std::unexpected(ty.error());
  auto rows = recorder.scratch(tensor_bytes(width, ch, 2, Precision::F32));
  if (!rows) return std::unexpected(rows.error());
  auto full = recorder.scratch(tensor_bytes(width, height, 2, Precision::F32));
  if (!full) return std::unexpected(full.error());
  return ChromaUpsampling{.width = cw, .height = ch, .x = *tx, .y = *ty, .rows = *rows, .full = *full};
}

Done run(PipelineCache& pipelines, Recorder& recorder, std::string_view shader, Precision variant,
         std::span<const std::uint32_t> constants, std::span<const BufferView> buffers,
         std::span<const VkImageView> images, std::span<const std::byte> push,
         std::array<std::uint32_t, 3> groups, DispatchOrder order, std::uint32_t subgroup_size) {
  std::string name(shader);
  if (variant == Precision::F16) name += "_f16";
  const PipelineDesc desc{.shader = name,
                          .constants = constants,
                          .buffers = static_cast<std::uint32_t>(buffers.size()),
                          .images = static_cast<std::uint32_t>(images.size()),
                          .push_bytes = static_cast<std::uint32_t>(push.size()),
                          .subgroup_size = subgroup_size};
  if (pipelines.rehearses(desc)) return {};
  auto pipeline = pipelines.get(desc);
  if (!pipeline) return std::unexpected(pipeline.error());
  return recorder.dispatch(**pipeline, buffers, images, push, groups, order);
}

Done run_reaching(PipelineCache& pipelines, Recorder& recorder, std::string_view shader,
                  std::span<const std::uint32_t> constants, const Reached& reached,
                  std::span<const std::byte> push, std::array<std::uint32_t, 3> groups,
                  std::uint32_t subgroup_size) {
  const PipelineDesc desc{.shader = shader,
                          .constants = constants,
                          .push_bytes = static_cast<std::uint32_t>(push.size()),
                          .subgroup_size = subgroup_size};
  if (pipelines.rehearses(desc)) return {};
  auto pipeline = pipelines.get(desc);
  if (!pipeline) return std::unexpected(pipeline.error());
  return recorder.dispatch_reaching(**pipeline, reached, push, groups);
}

Done run_textured(PipelineCache& pipelines, Recorder& recorder, std::string_view shader, Precision variant,
                  std::span<const std::uint32_t> constants, std::span<const BufferView> buffers,
                  const Textures& images, std::span<const std::byte> push,
                  std::array<std::uint32_t, 3> groups, DispatchOrder order, std::uint32_t subgroup_size) {
  std::string name(shader);
  if (variant == Precision::F16) name += "_f16";
  const PipelineDesc desc{.shader = name,
                          .constants = constants,
                          .buffers = static_cast<std::uint32_t>(buffers.size()),
                          .images = static_cast<std::uint32_t>(images.stored.size()),
                          .sampled = static_cast<std::uint32_t>(images.sampled.size()),
                          .linear = true,
                          .zeros_outside = images.zeros_outside,
                          .push_bytes = static_cast<std::uint32_t>(push.size()),
                          .subgroup_size = subgroup_size};
  if (pipelines.rehearses(desc)) return {};
  auto pipeline = pipelines.get(desc);
  if (!pipeline) return std::unexpected(pipeline.error());
  std::vector<VkImageView> views(images.stored.begin(), images.stored.end());
  views.insert(views.end(), images.sampled.begin(), images.sampled.end());
  return recorder.dispatch(**pipeline, buffers, views, push, groups, order, images.key);
}

Done run_planes(PipelineCache& pipelines, Recorder& recorder, std::string_view shader, Precision variant,
                std::span<const std::uint32_t> constants, std::span<const BufferView> buffers,
                std::span<const VkImageView> sampled, std::span<const std::byte> push,
                std::array<std::uint32_t, 3> groups) {
  std::string name(shader);
  if (variant == Precision::F16) name += "_f16";
  auto pipeline = pipelines.get({.shader = name,
                                 .constants = constants,
                                 .buffers = static_cast<std::uint32_t>(buffers.size()),
                                 .images = 0,
                                 .sampled = static_cast<std::uint32_t>(sampled.size()),
                                 .push_bytes = static_cast<std::uint32_t>(push.size())});
  if (!pipeline) return std::unexpected(pipeline.error());
  return recorder.dispatch(**pipeline, buffers, sampled, push, groups, DispatchOrder::AfterPrevious);
}

Done upsample_rows(PipelineCache& pipelines, Recorder& recorder, const ChromaUpsampling& chroma,
                   std::uint32_t width, std::uint32_t height) {
  const ResamplePush vertical{width, chroma.height, height, chroma.y.taps};
  const std::array buffers{chroma.rows, chroma.y.start, chroma.y.weights, chroma.full};
  return run(pipelines, recorder, "resample_v", Precision::F32, {}, buffers, {}, bytes_of(vertical),
             {groups_for(width), groups_for(height), 2});
}

}  // namespace kirari::gpu::vk::detail
