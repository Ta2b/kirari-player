#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>

#include "gpu/vulkan/backend/net_artifact.h"

namespace net = kirari::gpu::vk::net;

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  std::ifstream input(argv[1], std::ios::binary | std::ios::ate);
  const auto size = input.tellg();
  if (size <= 0) return 2;
  std::vector<std::byte> bytes(static_cast<std::size_t>(size));
  input.seekg(0);
  if (!input.read(reinterpret_cast<char*>(bytes.data()), size)) return 2;
  auto artifact = net::deserialize(bytes);
  if (!artifact) {
    std::cerr << artifact.error().detail << '\n';
    return 3;
  }
  std::cout << artifact->model_sha256 << '\n';
  for (const net::Dispatch& dispatch : artifact->dispatches) {
    if (dispatch.node >= artifact->graph.nodes.size()) return 3;
    const auto& node = artifact->graph.nodes[dispatch.node];
    std::cout << dispatch.node << ' ' << std::quoted(node.name) << ' ' << std::quoted(dispatch.shader)
              << ' ' << dispatch.groups[0] << ' ' << dispatch.groups[1] << ' ' << dispatch.groups[2]
              << ' ' << dispatch.subgroup << ' ' << dispatch.bindings.size() << '\n';
  }
}
