#include "gpu/slang/network.h"

namespace {
using namespace c64;
using namespace c64::balanced;

void require_matrix(const Device& gpu) {
  const auto properties = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
      vkGetInstanceProcAddr(gpu.instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
  require(properties != nullptr, "formes de matrices KHR indisponibles");
  U n = 0;
  ck(properties(gpu.physical, &n, nullptr));
  std::vector<VkCooperativeMatrixPropertiesKHR> shapes(n, {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
  ck(properties(gpu.physical, &n, shapes.data()));
  require(gpu.subgroup == 32 && std::ranges::any_of(shapes, [](auto s) {
            return s.scope == VK_SCOPE_SUBGROUP_KHR && !s.saturatingAccumulation && s.MSize == 16 &&
                   s.NSize == 16 && s.KSize == 16 && s.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                   s.BType == VK_COMPONENT_TYPE_FLOAT16_KHR && s.CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                   s.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR;
          }), "cooperative matrix F16×F16→F32 M16N16K16 et sous-groupe 32 requis");
  require(gpu.props.limits.maxComputeSharedMemorySize >= 49152 &&
              gpu.props.limits.maxComputeWorkGroupInvocations >= 256 &&
              gpu.props.limits.maxComputeWorkGroupSize[0] >= 256,
          "limites du pavage HALO stock");
}

void require_finite(const fs::path& path, std::uint64_t size) {
  const auto bytes = read(path);
  require(bytes.size() == size, "taille de sortie HALO différente");
  for (std::size_t i = 0; i < bytes.size(); i += 2) {
    std::uint16_t h;
    std::memcpy(&h, bytes.data() + i, sizeof(h));
    require((h & 0x7c00u) != 0x7c00u, "sortie HALO non finie ou poison non écrasé");
  }
}

}  // namespace

int main(int argc, char** argv) try {
  if (argc == 2 && std::string_view(argv[1]) == "--help") {
    std::cout << "replay --local-authorized stock|slang 1|2 GLSL_SPV SLANG_SPV FIXTURE SORTIE W H verify|REPS\n";
    return 0;
  }
  require(argc == 11 && std::string_view(argv[1]) == "--local-authorized", "autorisation locale requise");
  const std::string_view arm(argv[2]);
  require(arm == "stock" || arm == "slang", "bras inconnu");
  const auto layers = dimension(argv[3], 2);
  const fs::path stock(argv[4]), slang(argv[5]), fixture(argv[6]), output(argv[7]);
  const U w = dimension(argv[8], 960), h = dimension(argv[9], 540);
  const bool verify = std::string_view(argv[10]) == "verify";
  const U reps = verify ? 1 : dimension(argv[10], 16);
  require(!fs::exists(output) && ((w == 17 && h == 13) || (w == 960 && h == 540)), "forme ou sortie inconnue");

  const std::uint64_t size = std::uint64_t(w) * h * 64 * 2;
  const auto x = fixture / "x.f16";
  require(fs::file_size(x) == size, "fixture X mal dimensionnée");
  Plan plan;
  plan.views.emplace("X", View{size});
  plan.views.emplace("Y", View{size});
  const U gx = (w + 15) / 16, gy = (h + 31) / 32;
  plan.kernels.emplace("c1", Kernel{arm == "slang" ? slang : stock, gx, gy});
  if (layers == 2) {
    plan.views.emplace("mid", View{size});
    plan.kernels.emplace("c2", Kernel{stock, gx, gy});
  }
  for (U i = 1; i <= layers; ++i) {
    const auto tag = std::to_string(i);
    const auto weights = fixture / ("c" + tag + ".weights.f16");
    const auto bias = fixture / ("c" + tag + ".bias.f32");
    require(fs::file_size(weights) == 9 * 64 * 64 * 2 && fs::file_size(bias) == 64 * 4,
            "poids ou biais HALO mal dimensionnés");
    plan.views.emplace("W" + tag, View{9 * 64 * 64 * 2, 0, 0, weights});
    plan.views.emplace("B" + tag, View{64 * 4, 0, 0, bias});
    const std::string input = i == 1 ? "X" : "mid";
    plan.launches.push_back(Launch{"c" + tag,
                                  {input, "W" + tag, "B" + tag, input, input, i == layers ? "Y" : "mid"}});
  }

  constexpr std::array<std::uint8_t, 16> uuid{0x73, 0x4b, 0x8f, 0x77, 0x02, 0x47, 0xbd, 0x1e,
                                                0x82, 0xeb, 0x5a, 0x94, 0xbb, 0x03, 0x1e, 0x31};
  Device gpu;
  gpu.open(false, true, false, uuid, true, false);
  require(std::string_view(gpu.props.deviceName) == "NVIDIA GeForce RTX 4070 Ti", "GPU différent");
  require_matrix(gpu);
  Network network(gpu, plan, reps, layers == 2, {w, h});
  if (verify) {
    network.initialize(Endpoints::Host, x);
    auto input = read(x);
    Bytes actual(size);
    network.execute_host(input, actual);
    std::ofstream file(output, std::ios::binary);
    file.write(reinterpret_cast<const char*>(actual.data()), static_cast<std::streamsize>(actual.size()));
    file.close();
    require(file.good(), "sortie HALO incomplète");
  } else {
    network.execute(x, output);
  }
  require_finite(output, size);
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
