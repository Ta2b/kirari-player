// Généré par kirari_add_spirv(kirari_vk_backend) : ne pas modifier.
#pragma once

#include <cstdint>
#include <span>
#include <string_view>

namespace kirari::gpu::vk::net::spirv {

struct SpirvShader {
  std::string_view name;
  std::span<const std::uint32_t> words;
};

// Tous les shaders de kirari_vk_backend, dans l'ordre de leur déclaration.
std::span<const SpirvShader> shaders();

// Les mots du shader nommé, vides s'il n'existe pas.
std::span<const std::uint32_t> words(std::string_view name);

}  // namespace kirari::gpu::vk::net::spirv
