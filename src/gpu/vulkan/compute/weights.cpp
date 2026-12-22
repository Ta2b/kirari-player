// The tables of kernels/ref (resample.h), taken as they are: the tables of the Vulkan ingestion and export
// are those of the CPU reference, without copying its formulas. The reference's errors become the base's
// refusals.
#include "gpu/vulkan/compute/weights.h"

#include <cstddef>
#include <utility>

#include "kernels/error.h"
#include "kernels/ref/resample.h"

namespace kirari::gpu::vk {
namespace {

std::unexpected<Refusal> refused(const kernels::Error& error) {
  const bool size = error.code == kernels::ErrorCode::DimensionOutOfRange ||
                    error.code == kernels::ErrorCode::FilterDirection;
  return refuse(size ? RefusalCode::InputMismatch : RefusalCode::FieldOutOfRange, error.detail);
}

}  // namespace

std::expected<WeightTable, Refusal> compute_weights(int src, int dst, double shift, kernels::Filter filter) {
  auto ref = kernels::ref::compute_weights(src, dst, shift, filter);
  if (!ref) return refused(ref.error());
  WeightTable out{.taps = static_cast<std::uint32_t>(ref->taps),
                  .src = static_cast<std::uint32_t>(ref->src),
                  .dst = static_cast<std::uint32_t>(ref->dst),
                  .start = std::vector<std::int32_t>(ref->start.begin(), ref->start.end()),
                  .w = std::move(ref->w)};
  return out;
}

}  // namespace kirari::gpu::vk
