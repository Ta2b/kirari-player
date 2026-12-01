#include "kirari_context_probe.h"

#include <algorithm>
#include <format>
#include <stdexcept>
#include <vector>

#include <spdlog/sinks/stdout_sinks.h>

#include "core/log.h"
#include "gpu/vulkan/compute/context.h"

namespace kirari::ncnn_portable {

namespace {

void require_fp16_matrix(const gpu::vk::VkContext& context) {
  const auto& caps = context.caps();
  const auto& features = caps.enabled;
  if (!features.cooperative_matrix || !features.shader_float16 || !features.storage_buffer_16bit ||
      !features.vulkan_memory_model || !features.vulkan_memory_model_device_scope)
    throw std::runtime_error("matrices coopératives KHR, Float16 ou modèle mémoire Vulkan non activés");
  constexpr auto shared_bytes = (33U * 9U * 32U + 32U * 16U) * 2U;
  if (caps.subgroup_size != 32 || (caps.subgroup_operations & VK_SUBGROUP_FEATURE_BASIC_BIT) == 0 ||
      caps.max_workgroup_invocations < 128 || caps.max_shared_memory < shared_bytes)
    throw std::runtime_error("le noyau B4 exige quatre sous-groupes de 32 et 20 032 octets partagés");

  const auto get = context.get_instance_proc_addr();
  const auto get_properties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
      get(context.instance(), "vkGetPhysicalDeviceProperties2"));
  const auto list_tiles = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
      get(context.instance(), "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
  if (!get_properties || !list_tiles) throw std::runtime_error("interrogation des matrices KHR indisponible");

  VkPhysicalDeviceCooperativeMatrixPropertiesKHR stages{
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR};
  VkPhysicalDeviceProperties2 properties{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                                         .pNext = &stages};
  get_properties(context.physical_device(), &properties);
  if ((stages.cooperativeMatrixSupportedStages & VK_SHADER_STAGE_COMPUTE_BIT) == 0 ||
      properties.properties.limits.maxComputeWorkGroupSize[0] < 128)
    throw std::runtime_error("matrices coopératives KHR indisponibles pour le groupe de calcul B4");

  std::uint32_t count = 0;
  const auto physical = context.physical_device();
  if (list_tiles(physical, &count, nullptr) != VK_SUCCESS || count == 0)
    throw std::runtime_error("aucune propriété de matrice coopérative KHR");
  std::vector<VkCooperativeMatrixPropertiesKHR> tiles(
      count, VkCooperativeMatrixPropertiesKHR{.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
  if (list_tiles(physical, &count, tiles.data()) != VK_SUCCESS)
    throw std::runtime_error("lecture des propriétés de matrice coopérative KHR impossible");
  tiles.resize(count);
  constexpr auto f16 = VK_COMPONENT_TYPE_FLOAT16_KHR;
  const auto half_tile = [f16](const auto& tile) {
    return tile.AType == f16 && tile.BType == f16 && tile.CType == f16 && tile.ResultType == f16 &&
           tile.scope == VK_SCOPE_SUBGROUP_KHR && tile.saturatingAccumulation == VK_FALSE;
  };
  if (std::ranges::any_of(tiles, [&](const auto& tile) {
        return half_tile(tile) && tile.MSize == 16 && tile.NSize == 16 && tile.KSize == 16;
      }))
    return;

  std::string shapes;
  for (const auto& tile : tiles) {
    if (half_tile(tile)) shapes.append(std::format(" M{}N{}K{}", tile.MSize, tile.NSize, tile.KSize));
  }
  throw std::runtime_error("tuile coopérative KHR FP16 M16N16K16 non saturante absente. Tuiles FP16 : " +
                           (shapes.empty() ? std::string("aucune") : shapes));
}

}  // namespace

struct KirariContextProbe::State {
  std::unique_ptr<gpu::vk::VkContext> owner;
  GpuDevice render;
};

KirariContextProbe::KirariContextProbe() : KirariContextProbe(ProbeMatrix::Disabled) {}

KirariContextProbe::KirariContextProbe(ProbeMatrix matrix) : state_(std::make_unique<State>()) {
  // Les sondes numériques réservent stdout au flux binaire à comparer à l'oracle.
  install_module_log_sinks({std::make_shared<spdlog::sinks::stderr_sink_mt>()}, spdlog::level::info);
  gpu::vk::CreateOptions options;
  options.cooperative_matrix = matrix == ProbeMatrix::Fp16M16N16K16;
  auto created = gpu::vk::VkContext::create(options);
  if (!created) throw std::runtime_error(created.error().detail);
  state_->owner = std::move(*created);
  auto& context = *state_->owner;
  if (options.cooperative_matrix) require_fp16_matrix(context);
  const auto& caps = context.caps();
  auto& render = state_->render;
  render.pci_vendor = caps.vendor_id;
  render.pci_device = caps.device_id;
  render.name = caps.device_name;
  render.uuid = caps.uuid;
  auto& vk = render.vulkan.emplace();
  vk.instance = context.instance();
  vk.physical_device = context.physical_device();
  vk.device = context.device();
  vk.get_instance_proc_addr = reinterpret_cast<VoidFunction>(context.get_instance_proc_addr());
  vk.api_version = caps.api_version;
  vk.compute = {context.queue_family(), context.queue_index()};
  // La sonde prête la file compute et conserve l'accès exclusif avant/après NCNN.
  vk.families.push_back({vk.compute.family, vk.compute.index + 1, queue_flags::kCompute, 0});
}

KirariContextProbe::~KirariContextProbe() = default;

const GpuDevice& KirariContextProbe::render() const {
  return state_->render;
}

void* KirariContextProbe::queue() const {
  return state_->owner->queue();
}

void KirariContextProbe::run_native(const std::function<void(void*)>& record) const {
  if (auto result = state_->owner->run_once([&record](VkCommandBuffer cmd) { record(cmd); }); !result)
    throw std::runtime_error(result.error().detail);
}

void KirariContextProbe::prove_queue_alive() const {
  if (auto result = state_->owner->run_once([](VkCommandBuffer) {}); !result)
    throw std::runtime_error(result.error().detail);
}

}  // namespace kirari::ncnn_portable
