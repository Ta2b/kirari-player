#include "gpu/vulkan/backend/shared_models/shared_models.h"

#include <system_error>

#include "gpu/vulkan/backend/shared_models/rife_ncnn.h"
#include "gpu/vulkan/backend/shared_models/span_slang.h"
#include "gpu/vulkan/compute/context.h"

namespace kirari::gpu::vk {
namespace {

bool present(const std::filesystem::path& path) {
  std::error_code error;
  return std::filesystem::is_regular_file(path, error);
}

class SlangNcnnModels final : public SharedModelProvider {
 public:
  SlangNcnnModels(const BackendInit& init, VkContext& context, MemoryAllocator& memory,
                  PipelineCache& pipelines, bool span_ready, bool rife_ready)
      : root_(init.cache_dir / "shared-models"),
        render_(init.render),
        context_(context),
        memory_(memory),
        pipelines_(pipelines),
        span_ready_(span_ready),
        rife_ready_(rife_ready) {}

  std::expected<Artifact, Refusal> build(const ModelSpec& model, const ShapeSet& shapes,
                                         Progress& progress) override {
    if (span_ready_) {
      auto span = build_span_slang(model, shapes, progress, root_ / "span-balanced", root_ / "artifacts");
      if (span || span.error().code != RefusalCode::FormatUnsupported || !rife_ready_) return span;
    }
    return build_rife_ncnn(model, shapes, progress, root_);
  }

  bool owns(const Artifact& artifact) const override {
    return (span_ready_ && span_slang_artifact_key(artifact.cache_key)) ||
           (rife_ready_ && rife_ncnn_artifact_key(artifact.cache_key));
  }

  std::expected<std::unique_ptr<Engine>, Refusal> load(const Artifact& artifact) override {
    if (span_ready_ && span_slang_artifact_key(artifact.cache_key))
      return load_span_slang(artifact, context_, memory_, pipelines_);
    if (rife_ready_ && rife_ncnn_artifact_key(artifact.cache_key)) return load_rife_ncnn(artifact, *render_);
    return refuse(RefusalCode::FormatUnsupported, "Artefact absent du fournisseur Vulkan Slang/ncnn");
  }

 private:
  std::filesystem::path root_;
  const GpuDevice* render_;
  VkContext& context_;
  MemoryAllocator& memory_;
  PipelineCache& pipelines_;
  bool span_ready_;
  bool rife_ready_;
};

}  // namespace

std::expected<std::unique_ptr<SharedModelProvider>, Refusal> make_shared_model_provider(
    const BackendInit& init, VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines) {
  if (init.cache_dir.empty()) return std::unique_ptr<SharedModelProvider>{};
  const auto root = init.cache_dir / "shared-models";
  const bool span_ready =
      present(root / "span-balanced" / "span-balanced.ajpspan") && span_slang_device_supported(context);
  const auto& caps = context.caps();
  const bool rife_ready = init.render != nullptr && init.render->vulkan &&
                          caps.api_version >= VK_API_VERSION_1_2 && caps.enabled.storage_buffer_16bit &&
                          rife_ncnn_package_present(root);
  if (!span_ready && !rife_ready) return std::unique_ptr<SharedModelProvider>{};
  return std::make_unique<SlangNcnnModels>(init, context, memory, pipelines, span_ready, rife_ready);
}

}  // namespace kirari::gpu::vk
