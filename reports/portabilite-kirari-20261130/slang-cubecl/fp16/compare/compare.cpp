// Même harnais de timestamps Vulkan de Kirari pour CoopMat Slang et GLSL compilés.
#include "../../../../../src/gpu/slang/network.h"

namespace {
using namespace c64;
using namespace c64::balanced;
void require_shape(const Device& gpu, bool acc16) {
  const auto prop = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
      vkGetInstanceProcAddr(gpu.instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
  require(prop != nullptr, "matrices coopératives absentes");
  U n = 0;
  ck(prop(gpu.physical, &n, nullptr));
  std::vector<VkCooperativeMatrixPropertiesKHR> shapes(n,
                                                       {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
  ck(prop(gpu.physical, &n, shapes.data()));
  const auto type = acc16 ? VK_COMPONENT_TYPE_FLOAT16_KHR : VK_COMPONENT_TYPE_FLOAT32_KHR;
  require(gpu.subgroup == 32 && std::ranges::any_of(shapes,
                                                    [&](const auto& m) {
                                                      return m.MSize == 16 && m.NSize == 16 &&
                                                             m.KSize == 16 &&
                                                             m.scope == VK_SCOPE_SUBGROUP_KHR &&
                                                             m.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                                             m.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                                             m.CType == type && m.ResultType == type &&
                                                             !m.saturatingAccumulation;
                                                    }),
          "tuile coopmat exacte absente");
}
void write(const fs::path& out, const Bytes& v) {
  std::ofstream f(out, std::ios::binary);
  f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size()));
  f.close();
  require(f.good(), "sortie incomplète");
}
void exact(const Bytes& actual, const Bytes& wanted) {
  require(actual.size() == wanted.size(), "taille sortie");
  std::size_t diff = 0;
  for (std::size_t i = 0; i < actual.size(); i += 2)
    diff += (actual[i] != wanted[i] || actual[i + 1] != wanted[i + 1]);
  std::cout << "exact\t" << actual.size() / 2 << "\tbad_codes\t" << diff << '\n';
  require(diff == 0, "sortie hors oracle exact (ou poison non réécrit)");
}
Plan make_plan(const fs::path& shader, const fs::path& folder, U w, U h, U c, const std::string& arm) {
  const auto bytes = std::uint64_t{w} * h * c * 2;
  const bool glsl = arm.starts_with("glsl");
  const bool halo = arm.ends_with("halo");
  const bool original = arm == "slang-reference";
  Plan p;
  p.views.emplace("X", View{bytes});
  p.views.emplace("Y", View{bytes});
  p.views.emplace(
      "W", View{std::uint64_t(c) * c * 9 * 2, 0, 0, folder / (original ? "weights.f16" : "packed.f16")});
  p.views.emplace("B", View{c * 4, 0, 0, folder / "bias.f32"});
  const U gx = halo ? (w + 15) / 16 : original ? (w * h + 15) / 16 : (w * h + 127) / 128;
  const U gy = halo ? (h + 7) / 8 : original ? c / 16 : 1;
  p.kernels.emplace("conv", Kernel{shader, gx, gy});
  if (glsl)
    p.launches.push_back({"conv", {"X", "W", "B", "X", "X", "Y"}});
  else
    p.launches.push_back({"conv", {"X", "W", "B", "Y"}});
  return p;
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc != 10) {
    std::cerr << "usage compare ARM KIND SHADER FIXTURE OUTPUT W H C REPS(0=quality)\n";
    return argc == 2 && std::string_view(argv[1]) == "--help" ? 0 : 1;
  }
  const std::string arm = argv[1], kind = argv[2];
  const fs::path shader = argv[3], folder = argv[4], out = argv[5];
  const U w = dimension(argv[6], 960), h = dimension(argv[7], 540), c = dimension(argv[8], 64);
  const U reps = std::string_view(argv[9]) == "0" ? 0 : dimension(argv[9], 16);
  require((w == 17 && h == 13) || (w == 960 && h == 540), "taille de fixture inconnue");
  require(arm == "slang-reference" || arm == "slang-halo" || arm == "glsl-default" || arm == "glsl-halo",
          "bras inconnu");
  const bool rife = kind == "rife-c16-acc32", acc16 = kind.ends_with("acc16");
  require((rife && c == 16) || ((kind == "span-c48-acc32" || kind == "span-c48-acc16") && c == 48) ||
              ((kind == "span-c64-acc32" || kind == "span-c64-acc16") && c == 64),
          "mode incompatible");
  require(!fs::exists(out), "sortie déjà présente");
  auto x = read(folder / "x.f16"), wanted = read(folder / (rife ? "rife.ref.f16" : "span.ref.f16"));
  const auto bytes = std::uint64_t(w) * h * c * 2;
  require(x.size() == bytes && wanted.size() == bytes, "fixture mal dimensionnée");
  Device gpu;
  constexpr std::array<std::uint8_t, 16> uuid{0x73, 0x4b, 0x8f, 0x77, 0x02, 0x47, 0xbd, 0x1e,
                                              0x82, 0xeb, 0x5a, 0x94, 0xbb, 0x03, 0x1e, 0x31};
  gpu.open(false, true, false, uuid, true, false);
  require(std::string_view(gpu.props.deviceName) == "NVIDIA GeForce RTX 4070 Ti", "GPU exact");
  require_shape(gpu, acc16);
  require(gpu.props.limits.maxComputeSharedMemorySize >= 49152, "limite staging GLSL");
  // Le Y résident est empoisonné par Network::upload. Aucun temps si échec qualité avant la série.
  {
    auto p = make_plan(shader, folder, w, h, c, arm);
    Network net(gpu, p, 1, false, {w, h});
    net.initialize(Endpoints::Host, folder / "x.f16");
    Bytes actual(bytes);
    net.execute_host(x, actual);
    exact(actual, wanted);
    if (!reps) {
      write(out, actual);
      return 0;
    }
  }
  // Même binaire et mêmes vues. 2 fenêtres de timestamps, chaque fois 4 warmups si n>=4.
  auto p = make_plan(shader, folder, w, h, c, arm);
  Network net(gpu, p, reps, false, {w, h});
  net.execute(folder / "x.f16", out);
  exact(read(out), wanted);
  std::cout << "PASS quality before and after timestamps\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
