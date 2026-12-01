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
  const auto artifact = net::deserialize(bytes);
  if (!artifact) {
    std::cerr << artifact.error().detail << '\n';
    return 3;
  }
  std::cout << artifact->model_sha256 << '\n';
  for (const net::Dispatch& row : artifact->dispatches) {
    if (row.node >= artifact->graph.nodes.size()) return 3;
    std::cout << row.node << ' ' << std::quoted(artifact->graph.nodes[row.node].name) << ' '
              << std::quoted(row.shader);
    for (const auto group : row.groups) std::cout << ' ' << group;
    std::cout << ' ' << row.subgroup << ' ' << row.bindings.size();
    for (const auto& binding : row.bindings)
      std::cout << ' ' << static_cast<unsigned>(binding.kind) << ' ' << binding.index;
    std::cout << ' ' << row.constants.size();
    for (const auto value : row.constants) std::cout << ' ' << value;
    std::cout << ' ' << row.push.size();
    for (const auto value : row.push) std::cout << ' ' << value;
    std::cout << '\n';
  }
}
