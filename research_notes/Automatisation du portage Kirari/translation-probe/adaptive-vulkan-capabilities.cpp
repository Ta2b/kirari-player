// Contrôle hôte spécifique au backend Vulkan AdaptiveCpp exact. device::has(fp16)
// est codé à false pour tous les backends dans cette version, même quand les bits
// requis sont réellement déclarés puis activés par vk_hardware_context.
#include <sycl/sycl.hpp>
#include <hipSYCL/runtime/vk/vk_hardware_manager.hpp>
#include <iostream>

namespace dpct {
bool checked_vulkan_fp16(const sycl::device& device) {
  using namespace hipsycl::rt;
  if (device.get_backend() != backend_id::vk) return false;
  const auto id = device.AdaptiveCpp_device_id();
  auto* base = device.AdaptiveCpp_runtime()->backends().get(id.get_backend())->get_hardware_manager()
                   ->get_device(id.get_id());
  if (!base) return false;
  const auto* vk = static_cast<const vk_hardware_context*>(base);
  const auto required = vk_device_features::shaderFloat16 | vk_device_features::shaderInt16 |
                        vk_device_features::shaderInt64 | vk_device_features::uniformAndStorageBuffer16BitAccess;
  const auto enabled = vk->get_phys_dev_features();
  const bool supports = (enabled & required) == required;
  if (!supports) std::cerr << "Vulkan FP16 requis absent: " << enabled << '\n';
  return supports;
}
}  // namespace dpct
