// SPDX-License-Identifier: MPL-2.0
#include <iostream>
#include <stdexcept>

#include "gpu/vulkan/backend/net_lower.h"
#include "inject.h"

namespace net = kirari::gpu::vk::net;

int main(int argc, char** argv) try {
  if (argc != 7) throw std::runtime_error("six artefacts RIFE requis");
  unsigned count = 0;
  for (int i = 1; i < argc; ++i) {
    const auto bytes = net::read_file(argv[i]);
    if (!bytes) throw std::runtime_error(bytes.error().detail);
    const auto data = net::deserialize(*bytes);
    if (!data) throw std::runtime_error(data.error().detail);
    net::Target target{.f16_storage = true,
                       .f16_math = true,
                       .matrix_units = true,
                       .matrix_first = true,
                       .matrix_f16_acc = true,
                       .subgroup_size = 32,
                       .subgroup_min = 32,
                       .subgroup_max = 32,
                       .max_push_constants = 256,
                       .max_shared_memory = 49152,
                       .max_workgroup_invocations = 1024};
    net::Program program;
    bool matched = false;
    for (unsigned alignment : {4U, 8U, 16U, 32U, 64U, 128U, 256U}) {
      target.storage_alignment = alignment;
      auto native = net::lower(data->graph, data->choices, target);
      if (!native || native->dispatches != data->dispatches) continue;
      program = std::move(*native);
      matched = true;
      break;
    }
    if (!matched) throw std::runtime_error("programme témoin non reproduit");
    const auto* blob_address = program.blobs.data();
    const auto* aliases_address = program.aliases.data();
    const auto scratch_size = program.scratch_bytes;
    auto wrong = program;
    ++wrong.dispatches.front().groups[0];
    const auto bad = net::private_sycl::inject(data->model_id, data->model_sha256, argv[i], wrong);
    if (bad || wrong.dispatches.front().shader != program.dispatches.front().shader)
      throw std::runtime_error("programme altéré non refusé");
    const auto good = net::private_sycl::inject(data->model_id, data->model_sha256, argv[i], program);
    if (!good) throw std::runtime_error(good.error().detail);
    if (!*good || program.dispatches.size() != data->dispatches.size() ||
        program.blobs.data() != blob_address || program.aliases.data() != aliases_address ||
        program.scratch_bytes != scratch_size)
      throw std::runtime_error("programme RIFE non appliqué");
    for (const auto& dispatch : program.dispatches) {
      if (!dispatch.shader.starts_with("private_sycl_") || dispatch.push.empty() ||
          !dispatch.constants.empty())
        throw std::runtime_error("dispatch RIFE incomplet");
      ++count;
    }
  }
  if (count != 115) throw std::runtime_error("couverture RIFE inattendue");
  std::cout
      << "CPU PASS : six abaissements, 115 dispatchs remplacés, mutation refusée sur chaque programme\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
