#include <iostream>

#include "gpu/vulkan/backend/net_artifact.h"
#include "gpu/vulkan/backend/net_build.h"

namespace net = kirari::gpu::vk::net;

int main(int argc, char** argv) {
  if (argc != 2) return 1;
  const auto bytes = net::read_file(argv[1]);
  if (!bytes) return 2;
  const auto data = net::deserialize(*bytes);
  if (!data) {
    std::cerr << data.error().detail << '\n';
    return 3;
  }
  std::cout << data->model_id << '\t' << data->model_sha256 << '\n';
  for (const auto& digest : data->shaders)
    std::cout << "hash\t" << digest.shader << '\t' << std::hex << digest.hash << std::dec << '\n';
  for (const auto& dispatch : data->dispatches) {
    std::cout << "dispatch\t" << dispatch.shader << '\t' << dispatch.node << '\t' << dispatch.bindings.size()
              << '\t' << dispatch.push.size() << '\t' << dispatch.subgroup;
    for (auto size : dispatch.groups) std::cout << '\t' << size;
    std::cout << '\t';
    for (auto constant : dispatch.constants) std::cout << constant << ',';
    std::cout << '\n';
  }
}
