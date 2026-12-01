#include <iostream>

#include "gpu/vulkan/backend/net_artifact.h"
#include "gpu/vulkan/backend/net_build.h"
#include "route.h"

namespace net = kirari::gpu::vk::net;
namespace slang = net::private_slang_x4;

int main(int argc, char** argv) {
  if (argc != 8) return 1;
  std::size_t graphs = 0;
  std::size_t matrices = 0;
  for (int i = 1; i < argc; ++i) {
    const std::filesystem::path file(argv[i]);
    const auto* stage = slang::find_stage(file.filename().native());
    const auto bytes = net::read_file(file);
    if (!stage || !bytes) return 2;
    const auto data = net::deserialize(*bytes);
    if (!data) return 3;
    net::Program program{.dispatches = data->dispatches};
    auto invalid = program;
    invalid.dispatches.back().shader = "inconnu";
    const auto rejected = invalid.dispatches;
    if (slang::remap(*stage, data->model_sha256, invalid) || invalid.dispatches != rejected ||
        slang::remap(*stage, "modèle différent", program) || program.dispatches != data->dispatches ||
        !slang::remap(*stage, data->model_sha256, program))
      return 4;
    for (std::size_t j = 0; j < program.dispatches.size(); ++j) {
      auto remapped = program.dispatches[j];
      const auto& original = data->dispatches[j];
      if (!remapped.shader.starts_with("diag_slang_x4_") || slang::shader_words(remapped.shader).empty())
        return 5;
      remapped.shader = original.shader;
      if (original.shader == "net_conv_coopmat_f16") {
        if (!remapped.constants.empty()) return 6;
        remapped.constants = original.constants;
        ++matrices;
      }
      if (remapped != original) return 7;
      ++graphs;
    }
  }
  if (graphs != 151 || matrices != 61 || slang::find_stage("inconnu.ajpvk")) return 8;
  std::cout << "CPU PASS : 7 artefacts et 151 dispatchs Slang sans repli, dont 61 CoopMat\n";
}
