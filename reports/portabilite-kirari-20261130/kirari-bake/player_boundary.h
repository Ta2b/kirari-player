#pragma once

#include <algorithm>
#include <limits>
#include <ncnn/gpu.h>
#include <ncnn/mat.h>
#include <optional>
#include <string_view>

#include "core/gpu_device.h"

namespace kirari::ncnn_portable {

enum class Precision { Float32, HalfStorage, HalfArithmetic };

// Le profil 16 bits emploie des SSBO typés. Passer les fonctionnalités activées du contexte adopté.
inline bool supports_precision(Precision precision, bool storage_fp16, bool arithmetic_fp16) {
  switch (precision) {
    case Precision::Float32:
      return true;
    case Precision::HalfStorage:
      return storage_fp16;
    case Precision::HalfArithmetic:
      return storage_fp16 && arithmetic_fp16;
  }
  return false;
}

// Le contexte reste possédé par le lecteur. Une identité physique seule ne permet pas de partager des
// handles.
inline std::string_view validate_context(const GpuDevice& render, VkDevice inference) {
  if (render.api != GpuApi::Vulkan || !render.vulkan) return "appareil de rendu sans Vulkan";
  const auto& vk = *render.vulkan;
  if (!vk.instance || !vk.physical_device || !vk.device || !vk.get_instance_proc_addr)
    return "appareil Vulkan incomplet";
  if (vk.device != inference) return "NCNN et le lecteur utilisent des VkDevice distincts";
  const auto family = std::ranges::find(vk.families, vk.compute.family, &QueueFamily::index);
  if (family == vk.families.end() || vk.compute.index >= family->count ||
      !(family->flags & queue_flags::kCompute))
    return "file de calcul Vulkan absente";
  if ((vk.lock_queue == nullptr) != (vk.unlock_queue == nullptr)) return "verrou de file Vulkan incomplet";
  return {};
}

// Métadonnées fournies au shader par le runtime après allocation. cstep est en éléments empaquetés.
struct TensorView {
  VkBuffer buffer;
  std::size_t offset;
  std::size_t bytes;
  int width;
  int height;
  int channels;
  int pack;
  std::uint32_t cstep;
};

inline std::optional<TensorView> tensor_view(const ncnn::VkMat& tensor, const ncnn::VulkanDevice* device,
                                             int scalar_bytes, std::size_t offset_alignment,
                                             std::size_t max_range) {
  if (!device || !tensor.data || !tensor.refcount || !tensor.allocator || tensor.allocator->vkdev != device ||
      tensor.dims != 3 || tensor.n != 1 || tensor.w < 1 || tensor.h < 1 || tensor.c < 1 ||
      (scalar_bytes != 2 && scalar_bytes != 4) ||
      (tensor.elempack != 1 && tensor.elempack != 4 && tensor.elempack != 8))
    return std::nullopt;
  const auto pack = tensor.elempack;
  if (tensor.elemsize != static_cast<std::size_t>(scalar_bytes * pack) ||
      tensor.c > std::numeric_limits<int>::max() / pack ||
      tensor.cstep > std::numeric_limits<std::uint32_t>::max() ||
      tensor.cstep / static_cast<std::size_t>(tensor.h) < static_cast<std::size_t>(tensor.w))
    return std::nullopt;
  const auto groups = static_cast<std::size_t>(tensor.c);
  // Le shader adresse les éléments packés avec des indices uint32.
  if (tensor.cstep > std::numeric_limits<std::uint32_t>::max() / groups ||
      tensor.cstep > std::numeric_limits<std::size_t>::max() / groups / tensor.elemsize)
    return std::nullopt;
  const auto bytes = tensor.cstep * groups * tensor.elemsize;
  if (!tensor.buffer() || tensor.offset > tensor.data->capacity ||
      tensor.data->offset > std::numeric_limits<std::size_t>::max() - tensor.offset ||
      bytes > tensor.data->capacity - tensor.offset || bytes > max_range)
    return std::nullopt;
  const auto offset = tensor.buffer_offset();
  if (offset_alignment == 0 || offset % offset_alignment != 0) return std::nullopt;
  return TensorView{tensor.buffer(), offset,          bytes, tensor.w,
                    tensor.h,        tensor.c * pack, pack,  static_cast<std::uint32_t>(tensor.cstep)};
}

}  // namespace kirari::ncnn_portable
