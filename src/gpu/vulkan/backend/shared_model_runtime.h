#pragma once

#include <expected>
#include <functional>
#include <memory>
#include <span>

#include "gpu/backend.h"
#include "gpu/vulkan/compute/refuse.h"

namespace kirari::gpu::vk {

class BackendQueue;
class VkContext;
class MemoryAllocator;
class PipelineCache;

// Les tenseurs et leurs offsets appartiennent à VulkanBackend. Le moteur
// conserve ses enregistrements jusqu'à la retraite de leurs soumissions.
class SharedModelEngine : public Engine {
 public:
  virtual Done enqueue(BackendQueue& queue, std::span<const Tensor> inputs, std::span<Tensor> outputs) = 0;
};

class SharedModelProvider {
 public:
  virtual ~SharedModelProvider() = default;
  // FormatUnsupported laisse le backend construire sa recette de référence.
  virtual std::expected<Artifact, Refusal> build(const ModelSpec& model, const ShapeSet& shapes,
                                                 Progress& progress) = 0;
  virtual bool owns(const Artifact& artifact) const = 0;
  virtual std::expected<std::unique_ptr<Engine>, Refusal> load(const Artifact& artifact) = 0;
};

using SharedModelFactory = std::function<std::expected<std::unique_ptr<SharedModelProvider>, Refusal>(
    const BackendInit&, VkContext&, MemoryAllocator&, PipelineCache&)>;

}  // namespace kirari::gpu::vk
