// Contrat de compilation IREE v3.14.0 avec les handles réels du lecteur.
// Pas de main, pas de création de GPU dans l'épreuve syntaxique.
// Les deux fonctions d'allocation/offset Vulkan internes sont délibérément
// isolées : l'en-tête public n'expose pas le décalage natif d'un sous-buffer.
#include <vulkan/vulkan.h>
#include <algorithm>
#include <cstdint>
#include <vector>
#include "core/gpu_device.h"
#include "iree/hal/drivers/vulkan/api.h"
#include "iree/hal/drivers/vulkan/allocator.h"
#include "iree/hal/drivers/vulkan/buffer.h"
#include "iree/modules/hal/types.h"
#include "iree/vm/api.h"

namespace kirari::portable_iree_probe {

iree_hal_vulkan_features_t enabled(const VulkanDevice& ctx) {
  iree_hal_vulkan_features_t bits = 0;
  auto put = [&](VkBool32 value, iree_hal_vulkan_feature_bits_t bit) {
    if (value) bits |= bit;
  };
  for (auto* f = static_cast<const VkBaseInStructure*>(ctx.enabled_features); f; f = f->pNext) {
    switch (f->sType) {
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2: {
        const auto& v = *reinterpret_cast<const VkPhysicalDeviceFeatures2*>(f);
        put(v.features.shaderInt16, IREE_HAL_VULKAN_FEATURE_ENABLE_SHADER_INT16);
        put(v.features.shaderInt64, IREE_HAL_VULKAN_FEATURE_ENABLE_SHADER_INT64);
        put(v.features.shaderFloat64, IREE_HAL_VULKAN_FEATURE_ENABLE_SHADER_FLOAT64);
        break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES: {
        const auto& v = *reinterpret_cast<const VkPhysicalDeviceVulkan11Features*>(f);
        put(v.storageBuffer16BitAccess, IREE_HAL_VULKAN_FEATURE_ENABLE_STORAGE_BUFFER_16BIT_ACCESS);
        break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES: {
        const auto& v = *reinterpret_cast<const VkPhysicalDeviceVulkan12Features*>(f);
        put(v.timelineSemaphore, IREE_HAL_VULKAN_FEATURE_ENABLE_TIMELINE_SEMAPHORES);
        put(v.scalarBlockLayout, IREE_HAL_VULKAN_FEATURE_ENABLE_SCALAR_BLOCK_LAYOUT);
        put(v.shaderFloat16, IREE_HAL_VULKAN_FEATURE_ENABLE_SHADER_FLOAT16);
        put(v.shaderInt8, IREE_HAL_VULKAN_FEATURE_ENABLE_SHADER_INT8);
        put(v.storageBuffer8BitAccess, IREE_HAL_VULKAN_FEATURE_ENABLE_STORAGE_BUFFER_8BIT_ACCESS);
        put(v.bufferDeviceAddress, IREE_HAL_VULKAN_FEATURE_ENABLE_BUFFER_DEVICE_ADDRESSES);
        put(v.vulkanMemoryModel, IREE_HAL_VULKAN_FEATURE_ENABLE_VULKAN_MEMORY_MODEL);
        put(v.vulkanMemoryModelDeviceScope, IREE_HAL_VULKAN_FEATURE_ENABLE_VULKAN_MEMORY_MODEL_DEVICE_SCOPE);
        break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES: {
        const auto& v = *reinterpret_cast<const VkPhysicalDeviceVulkan13Features*>(f);
        put(v.synchronization2, IREE_HAL_VULKAN_FEATURE_ENABLE_SYNCHRONIZATION2);
        put(v.subgroupSizeControl, IREE_HAL_VULKAN_FEATURE_ENABLE_SUBGROUP_SIZE_CONTROL);
        put(v.shaderIntegerDotProduct, IREE_HAL_VULKAN_FEATURE_ENABLE_SHADER_INTEGER_DOT_PRODUCT);
        break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES:
        put(reinterpret_cast<const VkPhysicalDeviceTimelineSemaphoreFeatures*>(f)->timelineSemaphore,
            IREE_HAL_VULKAN_FEATURE_ENABLE_TIMELINE_SEMAPHORES);
        break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES:
        put(reinterpret_cast<const VkPhysicalDeviceScalarBlockLayoutFeatures*>(f)->scalarBlockLayout,
            IREE_HAL_VULKAN_FEATURE_ENABLE_SCALAR_BLOCK_LAYOUT);
        break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES:
        put(reinterpret_cast<const VkPhysicalDeviceSynchronization2Features*>(f)->synchronization2,
            IREE_HAL_VULKAN_FEATURE_ENABLE_SYNCHRONIZATION2);
        break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES:
        put(reinterpret_cast<const VkPhysicalDevice16BitStorageFeatures*>(f)->storageBuffer16BitAccess,
            IREE_HAL_VULKAN_FEATURE_ENABLE_STORAGE_BUFFER_16BIT_ACCESS);
        break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES: {
        const auto& v = *reinterpret_cast<const VkPhysicalDeviceShaderFloat16Int8Features*>(f);
        put(v.shaderFloat16, IREE_HAL_VULKAN_FEATURE_ENABLE_SHADER_FLOAT16);
        put(v.shaderInt8, IREE_HAL_VULKAN_FEATURE_ENABLE_SHADER_INT8);
        break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR:
        put(reinterpret_cast<const VkPhysicalDeviceCooperativeMatrixFeaturesKHR*>(f)->cooperativeMatrix,
            IREE_HAL_VULKAN_FEATURE_ENABLE_COOPERATIVE_MATRIX);
        break;
      default: break;
    }
  }
  return bits;
}

iree_status_t wrap(const VulkanDevice& ctx, QueueRef lane, bool exclusive,
                   iree_async_proactor_pool_t* proactors, iree_allocator_t host, iree_hal_device_t** result) {
  *result = nullptr;
  if (!exclusive || !ctx.instance || !ctx.physical_device || !ctx.device || !ctx.get_instance_proc_addr
      || !proactors || ctx.api_version < VK_API_VERSION_1_3 || lane.index >= 64
      || (ctx.lock_queue && lane.family == ctx.compute.family && lane.index == ctx.compute.index))
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION, "device 1.3 et file exclusive requis");
  const bool queue_declared = std::ranges::any_of(ctx.families, [&](const QueueFamily& family) {
    return family.index == lane.family && lane.index < family.count && (family.flags & queue_flags::kCompute);
  });
  if (!queue_declared) return iree_make_status(IREE_STATUS_FAILED_PRECONDITION, "file non creee");
  const auto bits = enabled(ctx);
  constexpr auto required = IREE_HAL_VULKAN_FEATURE_REQUIRED_BASELINE |
      IREE_HAL_VULKAN_FEATURE_ENABLE_STORAGE_BUFFER_16BIT_ACCESS |
      IREE_HAL_VULKAN_FEATURE_ENABLE_SHADER_FLOAT16;
  if ((bits & required) != required)
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION, "baseline IREE ou FP16 non activee");
  std::vector<const char*> extensions;
  for (const auto& ext : ctx.device_extensions) extensions.push_back(ext.c_str());
  iree_hal_vulkan_external_device_params_t external{};
  external.enabled_features = bits;
  IREE_RETURN_IF_ERROR(iree_hal_vulkan_device_extensions_from_names(
      extensions.size(), extensions.data(), &external.enabled_extensions));
  external.compute_queue_set.queue_family_index = lane.family;
  external.compute_queue_set.queue_indices = uint64_t{1} << lane.index;
  // Pas de file transfer séparée : réutiliser celle de compute.
  iree_hal_vulkan_device_options_t options;
  iree_hal_vulkan_device_options_initialize(&options);
  options.dispatch_abis = IREE_HAL_VULKAN_DISPATCH_ABI_DESCRIPTOR;
  auto create_params = iree_hal_device_create_params_default();
  create_params.proactor_pool = proactors;
  iree_hal_vulkan_syms_t* syms = nullptr;
  IREE_RETURN_IF_ERROR(iree_hal_vulkan_syms_create(
      reinterpret_cast<void*>(ctx.get_instance_proc_addr), host, &syms));
  const auto status = iree_hal_vulkan_wrap_device(iree_make_cstring_view("kirari-vulkan"),
      &options, &create_params, syms, static_cast<VkInstance>(ctx.instance),
      static_cast<VkPhysicalDevice>(ctx.physical_device), static_cast<VkDevice>(ctx.device),
      &external, host, result);
  iree_hal_vulkan_syms_release(syms);
  return status;
}

struct NativeRange {
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  iree_device_size_t offset = 0, size = 0;
};

iree_status_t native_range(iree_hal_buffer_view_t* view, NativeRange* out) {
  auto* buffer = iree_hal_buffer_view_buffer(view);
  iree_hal_buffer_t* backing = nullptr;
  IREE_RETURN_IF_ERROR(iree_hal_vulkan_buffer_resolve_backing(buffer, &backing));
  IREE_RETURN_IF_ERROR(iree_hal_vulkan_buffer_resolve_backing_offset(buffer, backing, 0, &out->offset));
  IREE_RETURN_IF_ERROR(iree_hal_vulkan_allocated_buffer_handle(backing, &out->memory, &out->buffer));
  out->size = iree_hal_buffer_byte_length(buffer);
  if (!out->memory || !out->buffer || !out->size)
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION, "buffer dense Vulkan requis");
  return iree_ok_status();
}

// Entrée IREE dédiée, producteur Kirari écrivant le NativeRange sur le même device.
// allocate_direct_buffer appartient au backend concret (non une API HAL portable).
iree_status_t input_view(iree_hal_device_t* device, const iree_hal_dim_t (&shape)[4],
                         iree_allocator_t host, iree_hal_buffer_view_t** result) {
  iree_device_size_t bytes = 2;
  for (auto dim : shape) {
    if (!dim || dim > 4096 || bytes > (256ULL << 20) / dim)
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "shape hors eprouvette");
    bytes *= dim;
  }
  iree_hal_buffer_params_t params{};
  params.type = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL;
  params.usage = IREE_HAL_BUFFER_USAGE_TRANSFER | IREE_HAL_BUFFER_USAGE_DISPATCH_STORAGE;
  iree_hal_buffer_t* buffer = nullptr;
  IREE_RETURN_IF_ERROR(iree_hal_vulkan_allocator_allocate_direct_buffer(
      iree_hal_device_allocator(device), &params, bytes, &buffer));
  const auto status = iree_hal_buffer_view_create(buffer, 4, shape, IREE_HAL_ELEMENT_TYPE_FLOAT_16,
      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, host, result);
  iree_hal_buffer_release(buffer);
  return status;
}

// La fence HAL de sortie et son handle natif restent vivants jusqu'au
// dernier consommateur. L'entrée exige une dépendance producer→HAL attestée.
iree_status_t completion_fence(iree_hal_device_t* device, uint64_t value,
                               iree_allocator_t host,
                               iree_hal_semaphore_t** semaphore, iree_hal_fence_t** fence,
                               VkSemaphore* native) {
  IREE_RETURN_IF_ERROR(iree_hal_semaphore_create(device, IREE_HAL_QUEUE_AFFINITY_ANY, 0,
      IREE_HAL_SEMAPHORE_FLAG_NONE, semaphore));
  auto status = iree_hal_vulkan_semaphore_handle(*semaphore, native);
  if (iree_status_is_ok(status))
    status = iree_hal_fence_create_at(*semaphore, value, host, fence);
  if (!iree_status_is_ok(status)) {
    iree_hal_semaphore_release(*semaphore);
    *semaphore = nullptr;
  }
  return status;
}

// Même ABI des trois VMFB $async déjà testés. Retourne après invocation VM ;
// ne promet pas la terminaison GPU. La fence signalée est l'autorité.
iree_status_t invoke_async(iree_vm_context_t* context, iree_vm_function_t function,
                           iree_hal_buffer_view_t* input, iree_hal_fence_t* wait,
                           iree_hal_fence_t* signal, iree_allocator_t host, iree_hal_buffer_view_t** output) {
  *output = nullptr;
  iree_vm_list_t* in_list = nullptr;
  iree_vm_list_t* out_list = nullptr;
  auto status = iree_vm_list_create(iree_vm_make_undefined_type_def(), 3, host, &in_list);
  if (iree_status_is_ok(status)) status = iree_vm_list_resize(in_list, 3);
  if (iree_status_is_ok(status)) status = iree_vm_list_set_buffer_view_retain(in_list, 0, input);
  if (iree_status_is_ok(status)) status = iree_vm_list_set_fence_retain(in_list, 1, wait);
  if (iree_status_is_ok(status)) status = iree_vm_list_set_fence_retain(in_list, 2, signal);
  if (iree_status_is_ok(status))
    status = iree_vm_list_create(iree_vm_make_undefined_type_def(), 1, host, &out_list);
  if (iree_status_is_ok(status))
    status = iree_vm_invoke(context, function, 0, nullptr, in_list, out_list, host);
  if (iree_status_is_ok(status)) {
    *output = iree_vm_list_get_buffer_view_retain(out_list, 0);
    if (!*output) status = iree_make_status(IREE_STATUS_FAILED_PRECONDITION, "sortie non buffer_view");
  }
  if (out_list) iree_vm_list_release(out_list);
  if (in_list) iree_vm_list_release(in_list);
  return status;
}
} // namespace kirari::portable_iree_probe

#ifdef KIRARI_IREE_CONTRACT_CPU_TEST
#include <cassert>
#include <iostream>
int main() {
  VkPhysicalDeviceVulkan13Features v13{};
  v13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
  v13.synchronization2 = VK_TRUE;
  VkPhysicalDeviceVulkan12Features v12{};
  v12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
  v12.pNext = &v13;
  v12.timelineSemaphore = VK_TRUE;
  v12.scalarBlockLayout = VK_TRUE;
  v12.shaderFloat16 = VK_TRUE;
  VkPhysicalDeviceVulkan11Features v11{};
  v11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
  v11.pNext = &v12;
  v11.storageBuffer16BitAccess = VK_TRUE;
  VkPhysicalDeviceFeatures2 features{};
  features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
  features.pNext = &v11;
  kirari::VulkanDevice ctx;
  ctx.enabled_features = &features;
  constexpr auto required = IREE_HAL_VULKAN_FEATURE_REQUIRED_BASELINE |
      IREE_HAL_VULKAN_FEATURE_ENABLE_STORAGE_BUFFER_16BIT_ACCESS |
      IREE_HAL_VULKAN_FEATURE_ENABLE_SHADER_FLOAT16;
  assert((kirari::portable_iree_probe::enabled(ctx) & required) == required);
  v12.scalarBlockLayout = VK_FALSE;
  assert((kirari::portable_iree_probe::enabled(ctx) & required) != required);
  v12.scalarBlockLayout = VK_TRUE;
  v13.synchronization2 = VK_FALSE;
  assert((kirari::portable_iree_probe::enabled(ctx) & required) != required);
  std::cout << "CPU_ONLY_FEATURE_MASK_GUARD_OK_NO_IREE_OR_VULKAN_LINKAGE\n";
}
#endif
