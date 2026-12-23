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
  const auto up = detail::prepare_chroma(recorder, src.format, color.siting, chroma, w, h);
  if (!up) return std::unexpected(up.error());
  const detail::ChromaPush horizontal{0, 0, 0, 0, up->width, up->height, w, up->x.taps};
  const std::array h_buffers{up->x.start, up->x.weights, up->rows};
  const std::array chroma_plane{src.views[1]};
  if (auto ok = detail::run_planes(*pipelines_, recorder, "ingest_chroma_h_planes", Precision::F32, constants,
                                   h_buffers, chroma_plane, bytes_of(horizontal),
                                   {groups_for(w), groups_for(up->height), 1});
      !ok) {
    return ok;
  }
  if (auto ok = detail::upsample_rows(*pipelines_, recorder, *up, w, h); !ok) return ok;
  const std::array buffers{up->full, dst.buffer};
  return detail::run_planes(*pipelines_, recorder, "ingest_combine_planes", dst.precision, constants, buffers,
                            src.views, bytes_of(planes), {groups_for(w), groups_for(h), 1});
}

}  // namespace kirari::gpu::vk
