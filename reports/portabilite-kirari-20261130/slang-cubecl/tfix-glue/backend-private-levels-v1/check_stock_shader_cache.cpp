// Diagnostic CPU: désérialiser les artefacts stock, comparer le catalogue réellement relié.
#include <filesystem>
#include <iomanip>
#include <iostream>

#include "gpu/vulkan/backend/net_build.h"
#include "kirari_vk_backend_spirv.h"

namespace net = kirari::gpu::vk::net;
namespace vk = kirari::gpu::vk;

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  for (int i = 1; i < argc; ++i) {
    const std::filesystem::path path(argv[i]);
    auto bytes = net::read_file(path);
    if (!bytes) {
      std::cerr << bytes.error().detail << '\n';
      return 1;
    }
    auto data = net::deserialize(*bytes);
    if (!data) {
      std::cerr << data.error().detail << '\n';
      return 1;
    }
    std::cout << path.filename().string() << " model=" << data->model_id << " device=" << data->device_key
              << " lowering=" << data->lowering << '\n';
    unsigned mismatches = 0;
    for (const auto& shader : data->shaders) {
      const auto words = net::spirv::words(shader.shader);
      const auto local = net::spirv_hash(words);
      bool same = !words.empty() && shader.hash == local;
      mismatches += !same;
      std::cout << "shader " << shader.shader << " public=" << std::hex << std::setw(16) << std::setfill('0')
                << shader.hash << " local=" << std::setw(16) << local << std::dec << " words=" << words.size()
                << ' ' << (same ? "exact" : "MISMATCH") << '\n';
    }
    // La raison recherchée se trouve avant l'examen du Target/des choix dans check_artifact.
    // Cette clé est celle du reçu ; pas de prétention à une sonde des capacités matérielles.
    vk::DeviceProfile matching_key{};
    matching_key.key = data->device_key;
    const auto result = net::check_artifact(*data, matching_key);
    std::cout << "shader_mismatches=" << mismatches << '/' << data->shaders.size() << '\n';
    if (!result)
      std::cout << "check_artifact_key_only=" << result.error().detail << '\n';
    else
      std::cout << "check_artifact_key_only=pass\n";
  }
  return 0;
}
