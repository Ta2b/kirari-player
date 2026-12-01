// Contrat d'interop MNN 3.6.2 Buffer : vérification de compilation uniquement.
// Le caller possède encore tous les handles/contextes ; pas d'initialisation GPU ici.
#include <type_traits>
#include <vulkan/vulkan.h>
#include <MNN/Interpreter.hpp>
#include <MNN/Tensor.hpp>
#define MNN_VULKAN
#include <MNN/MNNSharedContext.h>

static_assert(std::is_same_v<decltype(MNNVulkanContext::pDevice), VkDevice>);
static_assert(std::is_same_v<decltype(MNNVulkanTensorContent::buffer), VkBuffer>);
static_assert(std::is_same_v<decltype(MNNVulkanTensorContent::offset), VkDeviceSize>);

MNN::ScheduleConfig make_mnn_shared_schedule(MNN::BackendConfig& backend,
                                             MNNVulkanContext& caller_context) {
  backend.sharedContext = &caller_context;
  backend.precision = MNN::BackendConfig::Precision_High;
  MNN::ScheduleConfig config;
  config.type = MNN_FORWARD_VULKAN;
  // Cette option seule n'empêche PAS le backend secondaire CPU du Pipeline.
  config.backupType = MNN_FORWARD_CPU;
  config.backendConfig = &backend;
  return config;
}

bool query_mnn_buffer(const MNN::Tensor& tensor, MNNVulkanTensorContent& content) {
  if (!tensor.getDeviceInfo(&content, MNN_FORWARD_VULKAN)) return false;
  return content.buffer != VK_NULL_HANDLE && content.size != 0;
}
