// Lance uniquement l’encodeur RIFE 4.25 sur le banc Vulkan résident.
#include "../slang_span/network.h"

namespace {
using namespace c64;
using namespace c64::balanced;

void require_fp32_accumulator(const Device& gpu) {
  const auto properties = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
      vkGetInstanceProcAddr(gpu.instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
  require(properties != nullptr, "query des formes de matrices coopératives absente");
  U count{};
  ck(properties(gpu.physical, &count, nullptr));
  std::vector<VkCooperativeMatrixPropertiesKHR> shapes(count,
                                                       {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
  ck(properties(gpu.physical, &count, shapes.data()));
  const bool supports_f32 = std::ranges::any_of(shapes, [](const auto& m) {
    return m.MSize == 16 && m.NSize == 16 && m.KSize == 16 && m.scope == VK_SCOPE_SUBGROUP_KHR &&
           m.AType == VK_COMPONENT_TYPE_FLOAT16_KHR && m.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
           m.CType == VK_COMPONENT_TYPE_FLOAT32_KHR && m.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
           !m.saturatingAccumulation;
  });
  require(supports_f32, "le banc exige M16N16K16 avec entrées FP16 et accumulation FP32");
}

Plan encoder_plan(const fs::path& package, U width, U height, U count) {
  Plan plan;
  const auto pixels = VkDeviceSize(width) * height;
  const auto activation_bytes = pixels * 16 * 2;
  plan.views.emplace("X", View{pixels * 4 * 3 * 2});
  plan.views.emplace("Y", View{activation_bytes});
  if (count > 1) plan.views.emplace("a", View{activation_bytes});
  if (count > 2) plan.views.emplace("b", View{activation_bytes});

  const std::array<const char*, 4> keys = {"rgb", "middle", "middle", "head"};
  const std::array<const char*, 5> storage = {"X", "a", "b", "a", "Y"};
  for (U index = 0; index < count; ++index) {
    const std::string suffix = std::to_string(index);
    const std::string weight = "w" + suffix, bias = "b" + suffix;
    const std::string key = keys[index];
    const auto filter = package / (weight + ".f16");
    const auto weight_bytes = fs::file_size(filter);
    require(weight_bytes == 9 * 16 * 16 * 2 || (index == 0 && weight_bytes == 32 * 16 * 2),
            "poids d’encodeur de taille incompatible");
    plan.views.emplace(weight, View{weight_bytes, 0, 0, filter});
    plan.views.emplace(bias, View{16 * 4, 0, 0, package / (bias + ".f32")});
    plan.kernels.try_emplace(key, Kernel{package / (key + ".spv"), (width + 31) / 32, (height + 3) / 4});
    plan.launches.push_back(
        {key, {storage[index], weight, bias, index + 1 == count ? "Y" : storage[index + 1]}});
  }
  return plan;
}

Plan residual_plan(const fs::path& package, U width, U height) {
  constexpr U channels = 192;
  const auto bytes = VkDeviceSize(width) * height * channels * 2;
  Plan plan;
  plan.views.emplace("X", View{bytes});
  plan.views.emplace("Y", View{bytes});
  plan.views.emplace("w", View{9 * channels * channels * 2, 0, 0, package / "w.f16"});
  plan.views.emplace("b", View{channels * 4, 0, 0, package / "b.f32"});
  plan.views.emplace("slope", View{channels * 4, 0, 0, package / "slope.f32"});
  plan.kernels.emplace("residual", Kernel{package / "residual.spv", 2 * ((width + 15) / 16), height});
  plan.launches.push_back({"residual", {"X", "w", "b", "slope", "Y"}});
  return plan;
}

void execute(Plan& plan, std::array<U, 2> extent, const fs::path& input, const fs::path& output, U iterations,
             bool profile_stages = false) {
  Device gpu;
  gpu.open(false, true, false, {}, true, false);
  require_fp32_accumulator(gpu);
  Network network(gpu, plan, iterations, profile_stages, extent);
  network.execute(input, output);
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc == 8 && std::string_view(argv[1]) == "--residual") {
    const U width = dimension(argv[5], 4096), height = dimension(argv[6], 4096);
    auto plan = residual_plan(argv[2], width, height);
    execute(plan, {width, height}, argv[3], argv[4], dimension(argv[7], 200));
    return 0;
  }
  const bool profile_stages = argc == 9 && std::string_view(argv[8]) == "--stages";
  require(argc == 8 || profile_stages,
          "Usage : banc-rife PAQUET RGB SORTIE LARGEUR HAUTEUR ITERATIONS ETAPES [--stages]\n"
          "ou banc-rife --residual PAQUET HWC192 SORTIE LARGEUR HAUTEUR ITERATIONS");
  const U width = dimension(argv[4], 4096), height = dimension(argv[5], 4096);
  require(width % 2 == 0 && height % 2 == 0, "dimensions RGB paires requises");
  const U count = dimension(argv[7], 4);
  auto plan = encoder_plan(argv[1], width / 2, height / 2, count);
  execute(plan, {width / 2, height / 2}, argv[2], argv[3], dimension(argv[6], 200), profile_stages);
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
