#pragma once

// Inclure depuis une unité NCNN qui ne charge pas les en-têtes Vulkan de Kirari.
#include <expected>
#include <string_view>

#include "../player_boundary.h"

namespace kirari::ncnn_portable {

enum class QueueUse { Shared, Exclusive };

struct EnabledFp16 {
  bool storage;
  bool uniform;
  bool arithmetic;
};

// Le lecteur déduit fp16 de la chaîne de création activée. En mode Exclusive,
// les opérations sur la file sont sérialisées par le lecteur. En mode Shared,
// tous les modules utilisent les mêmes callbacks pour soumettre sur cette file.
inline std::expected<ncnn::VulkanDevice*, std::string_view> adopt_context(const GpuDevice& render,
                                                                          EnabledFp16 fp16, QueueUse usage) {
  if (!render.vulkan) return std::unexpected("appareil de rendu sans Vulkan");
  const auto& vk = *render.vulkan;
  const auto device = static_cast<VkDevice>(vk.device);
  if (const auto error = validate_context(render, device); !error.empty()) return std::unexpected(error);
  if (usage == QueueUse::Shared && !vk.lock_queue)
    return std::unexpected("file de calcul partagée sans verrou commun");
  if (vk.api_version < VK_MAKE_VERSION(1, 2, 0))
    return std::unexpected("appareil de rendu antérieur à Vulkan 1.2");

  const auto instance = static_cast<VkInstance>(vk.instance);
  const auto get_instance_proc = reinterpret_cast<PFN_vkGetInstanceProcAddr>(vk.get_instance_proc_addr);
  const auto get_device_proc =
      reinterpret_cast<PFN_vkGetDeviceProcAddr>(get_instance_proc(instance, "vkGetDeviceProcAddr"));
  if (!get_device_proc) return std::unexpected("chargeur Vulkan du lecteur incomplet");
  const auto get_queue = reinterpret_cast<PFN_vkGetDeviceQueue>(get_device_proc(device, "vkGetDeviceQueue"));
  if (!get_queue) return std::unexpected("vkGetDeviceQueue indisponible");

  VkQueue queue = VK_NULL_HANDLE;
  get_queue(device, vk.compute.family, vk.compute.index, &queue);
  if (!queue) return std::unexpected("file de calcul non créée");

  const ncnn::BorrowedVulkanContext context{
      .get_instance_proc_addr = get_instance_proc,
      .instance = instance,
      .physical_device = static_cast<VkPhysicalDevice>(vk.physical_device),
      .device = device,
      .queue = queue,
      .api_version = vk.api_version,
      .queue_family = vk.compute.family,
      .queue_index = vk.compute.index,
      .storage_buffer_16_bit_access = static_cast<VkBool32>(fp16.storage),
      .uniform_and_storage_buffer_16_bit_access = static_cast<VkBool32>(fp16.uniform),
      .shader_float16 = static_cast<VkBool32>(fp16.arithmetic),
      .queue_context = vk.queue_context,
      .lock_queue = vk.lock_queue,
      .unlock_queue = vk.unlock_queue,
  };
  if (ncnn::adopt_gpu_instance(context) != 0)
    return std::unexpected("NCNN a refusé le contexte Vulkan du lecteur");

  auto* runtime = ncnn::get_gpu_device(0);
  if (!runtime || !runtime->is_valid() || runtime->vkdevice() != device) {
    ncnn::destroy_gpu_instance();
    return std::unexpected("échec de l'initialisation NCNN sur le dispositif du lecteur");
  }
  return runtime;
}

}  // namespace kirari::ncnn_portable
