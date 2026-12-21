// GMFSS Fortuna Union between its two graphs (kernels/spec/gmfss.h): the softmax splatting and the instant of
// the fusion. Same computations as the CUDA backend's kernels (gpu/nvidia/nets/gmfss/kernels.cu), reference
// kernels/ref/gmfss.cpp.
#include <array>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <format>

#include "gpu/vulkan/compute/kernel_dispatch.h"
#include "gpu/vulkan/compute/kernel_runner.h"
#include "kernels/spec/gmfss.h"

namespace kirari::gpu::vk {
namespace {

using detail::bytes_of;
using detail::groups_for;

constexpr std::uint32_t kTimeGroup = 64;  // local_size_x of gmfss_time.comp

// Trial KIRARI_AB_VK_ATOMIC_FLOAT=1: the splat adds with the native atomic float addition where the device
// has enabled it, instead of a compare-exchange loop (gmfss_splat.comp). Both orders of addition are free:
// the sums differ in their last bits from one run to the next either way. To keep as default on an ABBA
// measurement of the splat (docs/engines.md).
bool native_atomic_trial() {
  const char* const value = std::getenv("KIRARI_AB_VK_ATOMIC_FLOAT");  // env: bench
  return value != nullptr && std::strcmp(value, "1") == 0;
}

}  // namespace

VkDeviceSize KernelRunner::splat_sums_bytes(std::uint32_t width, std::uint32_t height, std::uint32_t planes) {
  return VkDeviceSize{width} * height * (VkDeviceSize{planes} + 1) * sizeof(float);
}

Done KernelRunner::soft_splat(Recorder& recorder, const TensorView& source, const TensorView& motion, float s,
                              const TensorView& out, const BufferView& sums) {
  const Features& enabled = context_->caps().enabled;
  if (auto ok = check_tensor(source, source.planes, enabled, "GMFSS splat: source"); !ok) return ok;
  if (auto ok = check_tensor(motion, kernels::kGmfssMotionChannels, enabled, "GMFSS splat: motion"); !ok)
    return ok;
  if (auto ok = check_tensor(out, source.planes, enabled, "GMFSS splat: output"); !ok) return ok;
  if (auto ok = check_same_size(source.width, source.height, motion.width, motion.height,
                                "GMFSS splat: source and motion");
      !ok)
    return ok;
  if (auto ok = check_same_size(source.width, source.height, out.width, out.height,
                                "GMFSS splat: source and output");
      !ok)
    return ok;
  if (source.precision != motion.precision || source.precision != out.precision)
    return refuse(RefusalCode::InputMismatch, "GMFSS splat: tensors of different precisions");
  if (!(s >= 0.0F && s <= 1.0F))
    return refuse(RefusalCode::FieldOutOfRange, std::format("GMFSS splat: instant {} outside [0, 1]", s));
  const VkDeviceSize bytes = splat_sums_bytes(source.width, source.height, source.planes);
  if (sums.size < bytes) {
    return refuse(RefusalCode::InputMismatch,
                  std::format("GMFSS splat: {} B of sums for {} expected", sums.size, bytes));
  }
  const BufferView used{.buffer = sums.buffer, .offset = sums.offset, .size = bytes};
  if (auto ok = recorder.fill(used, 0); !ok) return ok;
  auto instant = recorder.parameter(std::bit_cast<std::uint32_t>(s));
  if (!instant) return std::unexpected(instant.error());
  const detail::GmfssSplatPush push{source.width, source.height, source.planes};
  const std::array<std::uint32_t, 3> groups{groups_for(source.width), groups_for(source.height), 1};
  const std::array splat{source.buffer, motion.buffer, used, *instant};
  const bool native = enabled.buffer_float32_atomic_add && native_atomic_trial();
  if (auto ok = detail::run(*pipelines_, recorder, native ? "gmfss_splat_atomic" : "gmfss_splat",
                            source.precision, {}, splat, {}, bytes_of(push), groups);
      !ok)
    return ok;
  const std::array normalize{used, out.buffer};
  return detail::run(*pipelines_, recorder, "gmfss_normalize", out.precision, {}, normalize, {},
                     bytes_of(push), groups);
}

Done KernelRunner::gmfss_time(Recorder& recorder, const TensorView& time, float t) {
  if (auto ok = check_tensor(time, time.planes, context_->caps().enabled, "GMFSS instant"); !ok) return ok;
  if (!(t >= 0.0F && t <= 1.0F))
    return refuse(RefusalCode::FieldOutOfRange, std::format("GMFSS instant {} outside [0, 1]", t));
  auto instant = recorder.parameter(std::bit_cast<std::uint32_t>(t));
  if (!instant) return std::unexpected(instant.error());
  const detail::GmfssTimePush push{time.width * time.height * time.planes};
  const std::array buffers{time.buffer, *instant};
  return detail::run(*pipelines_, recorder, "gmfss_time", time.precision, {}, buffers, {}, bytes_of(push),
                     {groups_for(push.count, kTimeGroup), 1, 1});
}

}  // namespace kirari::gpu::vk
