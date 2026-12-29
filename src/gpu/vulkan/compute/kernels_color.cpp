// YUV → RGB ingestion and separable resampling. The order of the passes is that of kernels/spec/resample.h
// and kernels/ref/color.cpp: the input chroma is resampled in raw codes before the matrix.
#include <algorithm>
#include <array>
#include <format>
#include <string_view>

#include "gpu/vulkan/compute/kernel_dispatch.h"
#include "gpu/vulkan/compute/kernel_runner.h"

namespace kirari::gpu::vk {

using detail::bytes_of;
using detail::groups_for;

namespace {

// Pixels of a group of resample.comp along a row.
constexpr std::uint32_t kResampleSide = 32;

// Rows that a group of resample.comp renders, and rows of the source that it keeps for them.
struct ResampleGroups {
  std::uint32_t tall;
  std::uint32_t rows;
};

// The tallest groups whose rows fit in the shared memory that every device has: the taller they are, the
// fewer rows two groups both read.
ResampleGroups resample_groups(const WeightTable& columns) {
  constexpr std::uint32_t kMostRows = 16384 / (kResampleSide * sizeof(float));
  for (std::uint32_t tall = 32;; tall /= 2) {
    std::uint32_t rows = 0;
    for (std::uint32_t top = 0; top < columns.dst; top += tall) {
      const std::uint32_t last = std::min(top + tall, columns.dst) - 1;
      rows =
          std::max(rows, static_cast<std::uint32_t>(columns.start[last] - columns.start[top]) + columns.taps);
    }
    if (rows <= kMostRows || tall == 1) return {.tall = tall, .rows = rows};
  }
}

}  // namespace

Done KernelRunner::ingest(Recorder& recorder, const YuvView& src, const ColorSpec& color,
                          const TensorView& dst, kernels::Filter chroma) {
  if (auto ok = check_yuv(src, "ingestion: YUV frame"); !ok) return ok;
  if (auto ok = check_tensor(dst, 3, context_->caps().enabled, "ingestion: RGB tensor"); !ok) return ok;
  if (auto ok = check_same_size(src.width, src.height, dst.width, dst.height, "ingestion"); !ok) return ok;
  if (auto ok = detail::check_color(color); !ok) return ok;
  if (auto ok = detail::check_filter(chroma); !ok) return ok;
  const auto plan = detail::plan_ingest(recorder, src.format, color, chroma, dst);
  if (!plan) return std::unexpected(plan.error());
  const YuvLayout& l = src.layout;
  const detail::PlanesPush push{l.luma.offset,      l.luma.pitch,       l.cb.offset, l.cb.pitch,
                                l.cr.offset,        l.cr.pitch,         src.width,   src.height,
                                plan->chroma_width, plan->chroma_height};
  // 4:4:4 has no table: the frame bound in their place, without being read.
  const auto table = [&](const BufferView& view) {
    return view.buffer == VK_NULL_HANDLE ? src.buffer : view;
  };
  const std::array buffers{src.buffer,           table(plan->x.start),   table(plan->x.weights),
                           table(plan->y.start), table(plan->y.weights), dst.buffer};
  return detail::run(
      *pipelines_, recorder, "ingest", dst.precision, plan->constants, buffers, {}, bytes_of(push),
      {groups_for(src.width, detail::kIngestSide), groups_for(src.height, detail::kIngestSide), 1});
}

Done KernelRunner::resize(Recorder& recorder, const TensorView& src, const TensorView& dst,
                          kernels::Filter filter) {
  const Features& enabled = context_->caps().enabled;
  if (auto ok = check_tensor(src, src.planes == 0 ? 1 : src.planes, enabled, "resampling: source"); !ok) {
    return ok;
  }
  if (auto ok = check_tensor(dst, src.planes, enabled, "resampling: target"); !ok) return ok;
  for (const std::uint32_t n : {src.width, src.height, dst.width, dst.height}) {
    if (!kernels::valid_frame_dimension(static_cast<int>(n))) {
      return refuse(RefusalCode::InputMismatch,
                    std::format("resampling {}x{} to {}x{}: even dimensions in [2, {}] expected", src.width,
                                src.height, dst.width, dst.height, kernels::kMaxDimension));
    }
  }
  if (auto ok = detail::check_filter(filter); !ok) return ok;
  auto wx = compute_weights(static_cast<int>(src.width), static_cast<int>(dst.width), 0.0, filter);
  if (!wx) return std::unexpected(wx.error());
  auto wy = compute_weights(static_cast<int>(src.height), static_cast<int>(dst.height), 0.0, filter);
  if (!wy) return std::unexpected(wy.error());
  return resize(recorder, src, dst, *wx, *wy);
}

Done KernelRunner::resize(Recorder& recorder, const TensorView& src, const TensorView& dst,
                          const WeightTable& wx, const WeightTable& wy) {
  const Features& enabled = context_->caps().enabled;
  if (auto ok = check_tensor(src, src.planes == 0 ? 1 : src.planes, enabled, "resampling: source"); !ok) {
    return ok;
  }
  if (auto ok = check_tensor(dst, src.planes, enabled, "resampling: target"); !ok) return ok;
  if (wx.src != src.width || wx.dst != dst.width || wy.src != src.height || wy.dst != dst.height) {
    return refuse(RefusalCode::InputMismatch,
                  std::format("resampling {}x{} to {}x{}: tables from {}x{} to {}x{}", src.width, src.height,
                              dst.width, dst.height, wx.src, wy.src, wx.dst, wy.dst));
  }
  auto tx = detail::record_weights(recorder, wx);
  if (!tx) return std::unexpected(tx.error());
  auto ty = detail::record_weights(recorder, wy);
  if (!ty) return std::unexpected(ty.error());
  const ResampleGroups tiles = resample_groups(wy);
  const std::array constants{tx->taps, ty->taps, tiles.tall, tiles.rows};
  const detail::ResamplePush push{src.width, src.height, dst.width, dst.height};
  const std::array buffers{src.buffer, tx->start, tx->weights, ty->start, ty->weights, dst.buffer};
  // The name of a pair of precisions is whole, that of a single one takes its suffix.
  const bool mixed = src.precision != dst.precision;
  const std::string_view shader = !mixed                            ? "resample"
                                  : dst.precision == Precision::F16 ? "resample_to_f16"
                                                                    : "resample_from_f16";
  return detail::run(*pipelines_, recorder, shader, mixed ? Precision::F32 : dst.precision, constants,
                     buffers, {}, bytes_of(push),
                     {groups_for(dst.width, kResampleSide), groups_for(dst.height, tiles.tall), src.planes});
}

}  // namespace kirari::gpu::vk
