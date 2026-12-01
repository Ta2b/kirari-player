// Lance seulement la sonde CoopMat et contrôle bit-identique aux fixtures dyadiques.
#include "../../../../src/gpu/slang/network.h"

namespace {
using namespace c64;
using namespace c64::balanced;

void require_shape(const Device& gpu, bool acc16) {
  const auto props = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
      vkGetInstanceProcAddr(gpu.instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
  require(props != nullptr, "interface de capacités coopmat absente");
  U n = 0;
  ck(props(gpu.physical, &n, nullptr));
  std::vector<VkCooperativeMatrixPropertiesKHR> shapes(n,
                                                       {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
  ck(props(gpu.physical, &n, shapes.data()));
  const auto type = acc16 ? VK_COMPONENT_TYPE_FLOAT16_KHR : VK_COMPONENT_TYPE_FLOAT32_KHR;
  const bool supported = std::ranges::any_of(shapes, [&](const auto& m) {
    return m.MSize == 16 && m.NSize == 16 && m.KSize == 16 && m.scope == VK_SCOPE_SUBGROUP_KHR &&
           m.AType == VK_COMPONENT_TYPE_FLOAT16_KHR && m.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
           m.CType == type && m.ResultType == type && !m.saturatingAccumulation;
  });
  require(gpu.subgroup == 32 && supported, "forme/type/sous-groupe coopmat requis absent");
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc != 9) {
    std::cerr << "Usage : coopmat_quality SHADER FIXTURE OUTPUT W H C rife|span-acc32|span-acc16 NOM_GPU\n";
    return argc == 2 && std::string_view(argv[1]) == "--help" ? 0 : 1;
  }
  const fs::path shader = argv[1], folder = argv[2], output = argv[3];
  const auto w = dimension(argv[4], 4096), h = dimension(argv[5], 4096), c = dimension(argv[6], 64);
  const std::string kind = argv[7];
  require((c == 16 || c == 48 || c == 64) && std::uint64_t(w) * h <= 4096,
          "fixture exacte de petite forme requise");
  require(
      (kind == "rife" && c == 16) || ((kind == "span-acc32" || kind == "span-acc16") && (c == 48 || c == 64)),
      "mode/canaux incohérents");
  const auto expected = kind == "rife" ? std::string("rife-c16-acc32.spv")
                                       : "span-c" + std::to_string(c) + "-" + kind.substr(5) + ".spv";
  require(shader.filename() == expected, "module différent du mode demandé");
  const auto bytes = std::uint64_t(w) * h * c * 2;
  auto x = read(folder / "x.f16");
  const auto reference = read(folder / (kind == "rife" ? "rife.ref.f16" : "span.ref.f16"));
  require(x.size() == bytes && reference.size() == bytes, "taille fixture incorrecte");
  Device gpu;
  // Helper existant strict : exige aussi la forme coopmat FP16/FP16 avant d'ajouter le contrôle acc32.
  // Convient au contrôle RTX; sur un autre GPU supportant uniquement acc32, il faut un autre hôte.
  gpu.open(false, true, false, {}, true, false);
  require(std::string_view(gpu.props.deviceName) == argv[8], "GPU différent du nom exact");
  require_shape(gpu, kind == "span-acc16");
  Plan p;
  p.views.emplace("X", View{bytes});
  p.views.emplace("W", View{c * c * 9 * 2, 0, 0, folder / "weights.f16"});
  p.views.emplace("B", View{c * 4, 0, 0, folder / "bias.f32"});
  p.views.emplace("Y", View{bytes});
  p.kernels.emplace("conv", Kernel{shader, (w * h + 15) / 16, c / 16});
  p.launches.push_back({"conv", {"X", "W", "B", "Y"}});
  Network net(gpu, p, 1, false, {w, h});
  net.initialize(Endpoints::Host, folder / "x.f16");
  Bytes actual(bytes);
  net.execute_host(x, actual);  // pas de measure ni de timestamp
  U bad = 0;
  for (std::size_t i = 0; i < actual.size(); i += 2)
    if (actual[i] != reference[i] || actual[i + 1] != reference[i + 1]) ++bad;
  std::cout << "device\t" << gpu.props.deviceName << "\nmode\t" << kind << "\ncount\t" << bytes / 2
            << "\nbad_codes\t" << bad << '\n';
  std::ofstream f(output, std::ios::binary);
  f.write(reinterpret_cast<const char*>(actual.data()), actual.size());
  f.close();
  require(f.good(), "sortie incomplète");
  require(!bad, "écarts de codes FP16 sur fixture exacte");
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
