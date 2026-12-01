#pragma once

#include <algorithm>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <string_view>

#include "gpu/vulkan/backend/net_program.h"

namespace kirari::gpu::vk::net::private_slang_x4 {

struct Shader {
  std::string_view stock;
  std::string_view name;
  std::span<const std::uint32_t> words;
  std::span<const std::uint32_t> spec;
};

struct Stage {
  std::string_view file;
  std::string_view artifact_sha;
  std::string_view model_sha;
  std::size_t dispatches;
};

#include "graph_words.inc"

inline const Stage* find_stage(std::string_view file) {
  const auto found = std::ranges::find(kStages, file, &Stage::file);
  return found == std::end(kStages) ? nullptr : &*found;
}

inline std::span<const std::uint32_t> shader_words(std::string_view name) {
  const auto found = std::ranges::find(kShaders, name, &Shader::name);
  return found == std::end(kShaders) ? std::span<const std::uint32_t>{} : found->words;
}

inline std::expected<void, std::string> remap(const Stage& stage, std::string_view model_sha,
                                              Program& program) {
  if (stage.model_sha != model_sha || program.dispatches.size() != stage.dispatches)
    return std::unexpected("identité ou taille de programme différente");
  std::vector<const Shader*> replacements;
  replacements.reserve(program.dispatches.size());
  for (const Dispatch& d : program.dispatches) {
    const auto found = std::ranges::find_if(kShaders, [&](const Shader& shader) {
      return d.shader == shader.stock &&
             (shader.spec.empty() || std::ranges::equal(shader.spec, d.constants));
    });
    if (found == std::end(kShaders)) return std::unexpected("shader ou spécialisation absente : " + d.shader);
    replacements.push_back(&*found);
  }
  for (std::size_t i = 0; i < replacements.size(); ++i) {
    Dispatch& dispatch = program.dispatches[i];
    dispatch.shader = replacements[i]->name;
    if (!replacements[i]->spec.empty()) dispatch.constants.clear();
  }
  return {};
}

}  // namespace kirari::gpu::vk::net::private_slang_x4
