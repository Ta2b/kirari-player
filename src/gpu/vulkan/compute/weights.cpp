// Les tables et les écrans de kernels/ref (resample.h, transfer.h), pris tels quels : les tables de
// l'ingestion et de l'export Vulkan sont celles de la référence CPU, sans copie de ses formules. Les
// erreurs de la référence deviennent les refus du socle.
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

std::expected<HlgDisplay, Refusal> hlg_display(float peak_nits) {
  auto display = kernels::ref::hlg_display(peak_nits);
  if (!display) return refused(display.error());
  return *display;
}

std::expected<Bt1886Display, Refusal> bt1886_display(float white, float black) {
  auto display = kernels::ref::bt1886_display(white, black);
  if (!display) return refused(display.error());
  return *display;
}

}  // namespace kirari::gpu::vk
