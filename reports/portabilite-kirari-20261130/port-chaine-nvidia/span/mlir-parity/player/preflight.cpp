// Rejoue l'abaissement du cache RC11 sur CPU et contrôle le remplacement du stem.
#include <iostream>
#include <ranges>
#include <stdexcept>

#include "gpu/vulkan/backend/net_artifact.h"
#include "gpu/vulkan/backend/net_build.h"
#include "gpu/vulkan/backend/net_lower.h"
#include "stem_inject.h"

namespace net = kirari::gpu::vk::net;
namespace ir = kirari::gpu::ir;

template <typename T>
T take(std::expected<T, kirari::Refusal> r) {
  if (!r) throw std::runtime_error(r.error().detail);
  return std::move(*r);
}

void need(bool valid, const char* message) {
  if (!valid) throw std::runtime_error(message);
}

int main(int argc, char** argv) try {
  need(argc == 2, "artefact RC11 requis");
  const auto data = take(net::deserialize(take(net::read_file(argv[1]))));
  const auto& g = data.graph;
  need(data.model_sha256 == "b308e93c3dda3c4f9f968295b2b7b8d1c0583a711bca53a08d51134d9d1cbd5c",
       "modèle différent");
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
  unsigned matches = 0;
  for (auto alignment : {4U, 8U, 16U, 32U, 64U, 128U, 256U}) {
    target.storage_alignment = alignment;
    auto maybe = net::lower(g, data.choices, target);
    if (!maybe || maybe->dispatches != data.dispatches) continue;
    auto original = std::move(*maybe);
    auto program = original;
    auto applied = net::private_mlir::inject(g, program);
    if (!applied) throw std::runtime_error(applied.error());
    need(*applied && program.dispatches.size() == original.dispatches.size() &&
             program.blobs.size() == original.blobs.size() + 2 &&
             program.scratch_bytes == original.scratch_bytes &&
             std::ranges::equal(original.blobs, program.blobs | std::views::take(original.blobs.size())),
         "le programme dépasse le remplacement ciblé");
    need(std::ranges::equal(original.aliases, program.aliases,
                            [](const auto& a, const auto& b) {
                              return a.parent == b.parent && a.offset == b.offset &&
                                     a.channel_slab == b.channel_slab;
                            }),
         "alias modifiés");
    unsigned differences = 0;
    for (std::size_t k = 0; k < original.dispatches.size(); ++k) {
      const auto& before = original.dispatches[k];
      const auto& after = program.dispatches[k];
      if (before == after) continue;
      ++differences;
      need(g.nodes[after.node].name == net::private_mlir::kNode && before.node == after.node &&
               after.shader == net::private_mlir::kShader && after.constants.empty() && after.push.empty() &&
               after.subgroup == 0 && after.bindings.size() == 4 &&
               after.bindings.front() == before.bindings.front() &&
               after.bindings.back() == before.bindings.back() &&
               after.groups == net::private_mlir::kStemGroups,
           "stem modifié avec une autre ABI");
      auto corrupt = original;
      corrupt.dispatches[k].constants[7] = 64;
      need(!net::private_mlir::inject(g, corrupt) && corrupt.blobs.size() == original.blobs.size(),
           "une vue incompatible est passée");
    }
    need(differences == 1, "exactement un dispatch doit changer");
    ++matches;
  }
  need(matches > 0, "artefact stock non reproduit");
  std::cout << "CPU PASS : " << matches << " abaissements, un seul dispatch, deux blobs FP16, mêmes alias\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
