// CPU-only: validate stock artifacts with matching recorded shader bytes, no Vulkan context.
#include <array>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>

#include "gpu/vulkan/backend/net_build.h"
#include "gpu/vulkan/backend/tfix_fused_contract.h"
#include "kirari_vk_backend_spirv.h"

namespace vk = kirari::gpu::vk;
namespace net = vk::net;

int main(int argc, char** argv) try {
  if (argc != 3) throw std::runtime_error("two stock artifacts required");
  if (vk::kTfixVkKeyPrefix != "tfix-fused-vk-private4-public-stock:" ||
      vk::tfix_vk_piece_id("piece", false) != "piece-tfix-vk-private4-public-stock-fixed" ||
      vk::tfix_vk_piece_id("piece", true) != "piece-tfix-vk-private4-public-stock-tuned")
    throw std::runtime_error("private TFix cache namespace");
  for (int i = 1; i < argc; ++i) {
    const auto bytes = net::read_file(argv[i]);
    if (!bytes) throw std::runtime_error(bytes.error().detail);
    const auto data = net::deserialize(*bytes);
    if (!data) throw std::runtime_error(data.error().detail);
    for (const auto& h : data->shaders) {
      const auto words = net::spirv::words(h.shader);
      const auto local = net::spirv_hash(words);
      if (words.empty() || local != h.hash) throw std::runtime_error("shader mismatch " + h.shader);
      std::cout << data->model_id << ' ' << h.shader << ' ' << std::hex << std::setw(16) << std::setfill('0')
                << local << std::dec << " MATCH\n";
    }
    // Cible CPU dérivée des caps historiques RTX Ada (même méthode que choice_plan),
    // nous ne l'appelons pas une interrogation physique de GPU. Vérifier qu'au moins
    // un alignement compatible refait le programme exact et passe check_artifact.
    vk::DeviceProfile profile{};
    profile.key = data->device_key;
    auto& t = profile.target;
    t.f16_storage = true;
    t.f16_math = true;
    t.matrix_units = true;
    t.matrix_first = true;
    t.matrix_f16_acc = true;
    t.matrix_i8 = true;
    t.subgroup_size = t.subgroup_min = t.subgroup_max = 32;
    t.max_shared_memory = 49152;
    t.max_workgroup_invocations = 1024;
    t.max_push_constants = 256;
    unsigned passed = 0;
    for (const auto align : {4u, 8u, 16u, 32u, 64u, 128u, 256u}) {
      t.storage_alignment = align;
      const auto check = net::check_artifact(*data, profile);
      const auto verified = net::verify_artifact(*data, profile);
      std::cout << data->model_id << " alignment=" << align << " check=" << (check ? "PASS" : check.error().detail)
                << " verify=" << (verified ? "PASS" : verified.error().detail) << '\n';
      if (check && verified) ++passed;
    }
    if (passed == 0) throw std::runtime_error("no synthetic profile reproduces artifact " + data->model_id);
  }
  std::cout << "CPU PASS stock SPAN/RIFE both check_artifact and verify_artifact; TFix private4 namespace\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
