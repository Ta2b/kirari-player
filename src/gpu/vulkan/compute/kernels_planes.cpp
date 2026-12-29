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
  const auto plan = detail::plan_ingest(recorder, src.format, color, chroma, dst);
  if (!plan) return std::unexpected(plan.error());
  const detail::PlanesPush push{
      0, 0, 0, 0, 0, 0, src.width, src.height, plan->chroma_width, plan->chroma_height};
  const std::array buffers{plan->x.start, plan->x.weights, plan->y.start, plan->y.weights, dst.buffer};
  return detail::run_planes(
      *pipelines_, recorder, "ingest_planes", dst.precision, plan->constants, buffers, src.views,
      bytes_of(push),
      {groups_for(src.width, detail::kIngestSide), groups_for(src.height, detail::kIngestSide), 1});
}

}  // namespace kirari::gpu::vk
