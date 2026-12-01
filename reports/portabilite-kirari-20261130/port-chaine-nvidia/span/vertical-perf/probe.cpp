// Mesure les trois convolutions dans le même harnais résident Vulkan.
#include "gpu/slang/network.h"

namespace {
using namespace c64;
using namespace c64::balanced;

constexpr U width = 960;
constexpr U height = 540;
constexpr U channels = 64;
constexpr VkDeviceSize tensor_bytes = VkDeviceSize{width} * height * channels * 2;
constexpr std::array<std::uint8_t, 16> uuid{0x73, 0x4b, 0x8f, 0x77, 0x02, 0x47, 0xbd, 0x1e,
                                           0x82, 0xeb, 0x5a, 0x94, 0xbb, 0x03, 0x1e, 0x31};

void shape_guard(const Device& gpu) {
  require(std::string_view(gpu.props.deviceName) == "NVIDIA GeForce RTX 4070 Ti", "GPU différent");
  const auto properties = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
      vkGetInstanceProcAddr(gpu.instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
  require(properties, "matrices coopératives absentes");
  U count = 0;
  ck(properties(gpu.physical, &count, nullptr));
  std::vector<VkCooperativeMatrixPropertiesKHR> rows(count, {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
  ck(properties(gpu.physical, &count, rows.data()));
  require(gpu.subgroup == 32 && !gpu.force_wave32 && std::ranges::any_of(rows, [](const auto& m) {
    return m.MSize == 16 && m.NSize == 16 && m.KSize == 16 && m.scope == VK_SCOPE_SUBGROUP_KHR &&
           m.AType == VK_COMPONENT_TYPE_FLOAT16_KHR && m.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
           m.CType == VK_COMPONENT_TYPE_FLOAT32_KHR && m.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
           !m.saturatingAccumulation;
  }), "tuile 16³ F16/F32 et sous-groupe natif 32 requis");
  const auto& limits = gpu.props.limits;
  require(limits.maxComputeSharedMemorySize >= 49152 && limits.maxComputeWorkGroupInvocations >= 256 &&
              limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxStorageBufferRange >= tensor_bytes,
          "limites de calcul HALO stock insuffisantes");
}

Plan plan_for(std::string_view arm, const fs::path& shader, const fs::path& fixture) {
  const bool halo = arm == "halo-4x8";
  const bool n4 = arm == "vertical-n4";
  require(halo || n4 || arm == "vertical-32x4", "bras inconnu");
  const U tile_x = halo || n4 ? 16 : 32;
  const U tile_y = halo ? 32 : n4 ? 8 : 4;
  const U gx = (width + tile_x - 1) / tile_x;
  const U gy = (height + tile_y - 1) / tile_y;
  const auto weights = fixture / (halo ? "packed-direct.f16" : "packed-vertical.f16");
  const auto bias = fixture / "bias.f32";
  const VkDeviceSize weight_bytes = VkDeviceSize{halo ? 9u : 12u} * channels * channels * 2;
  require(fs::file_size(shader) >= 20 && fs::file_size(shader) % 4 == 0, "SPIR-V invalide");
  require(fs::file_size(fixture / "x.f16") == tensor_bytes && fs::file_size(weights) == weight_bytes &&
              fs::file_size(bias) == channels * 4, "taille fixture incorrecte");
  Plan p;
  p.views.emplace("X", View{tensor_bytes});
  p.views.emplace("Y", View{tensor_bytes});
  p.views.emplace("W", View{weight_bytes, 0, 0, weights});
  p.views.emplace("B", View{channels * 4, 0, 0, bias});
  p.kernels.emplace("conv", Kernel{shader, gx, gy});
  p.launches.push_back(halo ? Launch{"conv", {"X", "W", "B", "X", "X", "Y"}} :
                              Launch{"conv", {"X", "W", "B", "Y"}});
  std::cout << "grid\t" << gx << '\t' << gy << "\ntile\t" << tile_x << '\t' << tile_y << '\n';
  return p;
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc == 2 && std::string_view(argv[1]) == "--help") {
    std::cout << "probe check ARM SHADER FIXTURE\nprobe run ARM SHADER FIXTURE OUTPUT REPS\n";
    return 0;
  }
  const bool checking = argc == 5 && std::string_view(argv[1]) == "check";
  require(checking || (argc == 7 && std::string_view(argv[1]) == "run"), "arguments, voir --help");
  auto p = plan_for(argv[2], argv[3], argv[4]);
  if (checking) return 0;
  const fs::path output = argv[5];
  require(!fs::exists(output), "sortie existe déjà");
  const U reps = dimension(argv[6], 32);
  Device gpu;
  gpu.open(false, true, false, uuid, true, false);
  shape_guard(gpu);
  Network net(gpu, p, reps, false, {width, height});
  net.execute(fs::path(argv[4]) / "x.f16", output);
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
