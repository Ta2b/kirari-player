#pragma once

#include <expected>
#include <filesystem>
#include <memory>
#include <string_view>

#include "gpu/backend.h"

namespace kirari::gpu::vk {

class MemoryAllocator;
class PipelineCache;
class VkContext;

// Recette Slang FP16 scalaire de SPAN Balanced, pour le profil NCHW 1080p vers 4K.
bool span_slang_artifact_key(std::string_view key);
bool span_slang_device_supported(const VkContext& context);

// package_root contient la ressource span-balanced.ajpspan, cache_root les artefacts compilés.
// Un modèle, un profil ou une ressource hors de ce périmètre rend FormatUnsupported.
std::expected<Artifact, Refusal> build_span_slang(const ModelSpec& model, const ShapeSet& shapes,
                                                  Progress& progress,
                                                  const std::filesystem::path& package_root,
                                                  const std::filesystem::path& cache_root);

std::expected<std::unique_ptr<Engine>, Refusal> load_span_slang(const Artifact& artifact, VkContext& context,
                                                                MemoryAllocator& memory,
                                                                PipelineCache& pipelines);

}  // namespace kirari::gpu::vk
