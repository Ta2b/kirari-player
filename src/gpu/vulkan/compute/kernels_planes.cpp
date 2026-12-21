// The ingestion that reads a decoded frame in place, plane by plane (planes.glsl), instead of its packed
// copy. Same contract and same results as its YuvView counterpart; the push block keeps the layout of the
// original shader, whose offsets and pitches are not used here.
#include <array>
#include <format>
#include <string_view>

#include "gpu/vulkan/compute/kernel_dispatch.h"
#include "gpu/vulkan/compute/kernel_runner.h"

namespace kirari::gpu::vk {
namespace {

using detail::bytes_of;
using detail::groups_for;

}  // namespace

Done KernelRunner::ingest(Recorder& recorder, const YuvPlanes& src, const ColorSpec& color,
                          const TensorView& dst, kernels::Filter chroma) {
  if (auto ok = check_planes(src, "ingestion: frame planes"); !ok) return ok;
  if (auto ok = check_tensor(dst, 3, context_->caps().enabled, "ingestion: RGB tensor"); !ok) return ok;
  if (auto ok = check_same_size(src.width, src.height, dst.width, dst.height, "ingestion"); !ok) return ok;
  if (auto ok = detail::check_color(color); !ok) return ok;
  if (auto ok = detail::check_filter(chroma); !ok) return ok;
  const std::uint32_t w = src.width;
  const std::uint32_t h = src.height;
  const auto constants = detail::yuv_constants(src.format, color.matrix, color.range);
  const detail::PlanesPush planes{0, 0, 0, 0, 0, 0, w, h};
  const std::uint32_t cw = chroma_width(src.format, w);
  const std::uint32_t ch = chroma_height(src.format, h);
  const kernels::ChromaShift shift = kernels::chroma_shift_up(color.siting);
  auto wx = compute_weights(static_cast<int>(cw), static_cast<int>(w), shift.x, chroma);
  if (!wx) return std::unexpected(wx.error());
  auto wy = compute_weights(static_cast<int>(ch), static_cast<int>(h), shift.y, chroma);
  if (!wy) return std::unexpected(wy.error());
  auto tx = detail::record_weights(recorder, *wx);
  if (!tx) return std::unexpected(tx.error());
  auto ty = detail::record_weights(recorder, *wy);
  if (!ty) return std::unexpected(ty.error());
  auto rows = recorder.scratch(tensor_bytes(w, ch, 2, Precision::F32));
  if (!rows) return std::unexpected(rows.error());
  auto full = recorder.scratch(tensor_bytes(w, h, 2, Precision::F32));
  if (!full) return std::unexpected(full.error());

  const detail::ChromaPush horizontal{0, 0, 0, 0, cw, ch, w, tx->taps};
  const std::array h_buffers{tx->start, tx->weights, *rows};
  const std::array chroma_plane{src.views[1]};
  if (auto ok = detail::run_planes(*pipelines_, recorder, "ingest_chroma_h_planes", Precision::F32, constants,
                                   h_buffers, chroma_plane, bytes_of(horizontal),
                                   {groups_for(w), groups_for(ch), 1});
      !ok) {
    return ok;
  }
  const detail::ResamplePush vertical{w, ch, h, ty->taps};
  const std::array v_buffers{*rows, ty->start, ty->weights, *full};
  if (auto ok = detail::run(*pipelines_, recorder, "resample_v", Precision::F32, {}, v_buffers, {},
                            bytes_of(vertical), {groups_for(w), groups_for(h), 2});
      !ok) {
    return ok;
  }
  const std::array buffers{*full, dst.buffer};
  return detail::run_planes(*pipelines_, recorder, "ingest_combine_planes", dst.precision, constants, buffers,
                            src.views, bytes_of(planes), {groups_for(w), groups_for(h), 1});
}

}  // namespace kirari::gpu::vk
