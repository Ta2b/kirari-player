#pragma once

#include <expected>
#include <filesystem>
#include <memory>
#include <string_view>

#include "gpu/backend.h"

namespace kirari::gpu::vk {

bool rife_ncnn_artifact_key(std::string_view key);
bool rife_ncnn_package_present(const std::filesystem::path& root);

std::expected<Artifact, Refusal> build_rife_ncnn(const ModelSpec& model, const ShapeSet& shapes,
                                                 Progress& progress, const std::filesystem::path& root);

std::expected<std::unique_ptr<Engine>, Refusal> load_rife_ncnn(const Artifact& artifact,
                                                               const GpuDevice& render);

}  // namespace kirari::gpu::vk
