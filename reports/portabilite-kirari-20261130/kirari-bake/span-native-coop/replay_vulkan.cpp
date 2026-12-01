#include "graph_experimental.h"

#include <charconv>
#include <iomanip>

namespace {
using namespace kirari::bake::span_native::detail;

constexpr vk::DeviceUuid rtx4070ti{0x73, 0x4b, 0x8f, 0x77, 0x02, 0x47, 0xbd, 0x1e,
                                  0x82, 0xeb, 0x5a, 0x94, 0xbb, 0x03, 0x1e, 0x31};

unsigned module_tile(const fs::path& package) {
  const auto tag = package / "relu-tile.txt";
  unsigned tile = 0;
  if (fs::exists(tag)) {
    std::ifstream file(tag);
    require(static_cast<bool>(file >> tile) && (tile == 8 || tile == 16), "tuile ReLU inconnue");
    file >> std::ws;
    require(file.eof(), "données inattendues après la tuile ReLU");
  }
  const auto words = load<std::uint32_t>(package / "shaders" / "relu.spv");
  constexpr std::uint32_t op_capability = 17, op_constant = 43, op_coop_type = 4456;
  constexpr std::uint32_t cap_coop = 6022;
  bool coop = false;
  std::map<std::uint32_t, std::uint32_t> constants;
  std::vector<std::array<std::uint32_t, 4>> dimensions;
  for (std::size_t i = 5; i < words.size();) {
    const auto count = words[i] >> 16;
    require(count && count <= words.size() - i, "instruction SPIR-V tronquée");
    const auto op = words[i] & 0xffffu;
    if (op == op_capability && count == 2 && words[i + 1] == cap_coop) coop = true;
    if (op == op_constant && count == 4) constants.emplace(words[i + 2], words[i + 3]);
    if (op == op_coop_type && count == 7)
      dimensions.push_back({words[i + 3], words[i + 4], words[i + 5], words[i + 6]});
    i += count;
  }
  require(coop == (tile != 0), "indication de tuile incompatible avec le shader ReLU");
  if (coop) {
    for (auto& matrix : dimensions)
      for (auto& operand : matrix) operand = constants.at(operand);
    std::ranges::sort(dimensions);
    const std::vector<std::array<std::uint32_t, 4>> expected{{3, 16, tile, 1},
                                                          {3, 16, tile, 2},
                                                          {3, 16, 16, 0}};
    auto ordered = expected;
    std::ranges::sort(ordered);
    require(dimensions == ordered, "forme de matrice SPIR-V différente de celle du paquet");
  }
  return tile;
}

class Shapes {
 public:
  explicit Shapes(const vk::VkContext& context) {
    const auto& caps = context.caps();
    const auto& enabled = caps.enabled;
    if (!enabled.cooperative_matrix || !enabled.vulkan_memory_model ||
        !enabled.vulkan_memory_model_device_scope || !enabled.shader_float16 ||
        !enabled.storage_buffer_16bit || !enabled.subgroup_size_control ||
        !enabled.compute_full_subgroups || caps.min_subgroup_size > 32 ||
        caps.max_subgroup_size < 32 || caps.max_workgroup_invocations < 32)
      return;
    VkPhysicalDeviceCooperativeMatrixPropertiesKHR matrix{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR};
    VkPhysicalDeviceSubgroupSizeControlProperties subgroup{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES, .pNext = &matrix};
    VkPhysicalDeviceProperties2 properties{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                                          .pNext = &subgroup};
    context.instance_functions().vkGetPhysicalDeviceProperties2(context.physical_device(), &properties);
    if (!(matrix.cooperativeMatrixSupportedStages & VK_SHADER_STAGE_COMPUTE_BIT) ||
        !(subgroup.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) ||
        properties.properties.limits.maxComputeWorkGroupSize[0] < 32)
      return;
    const auto query = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
        context.get_instance_proc_addr()(context.instance(), "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
    require(query != nullptr, "requête des formes de matrices KHR indisponible");
    std::uint32_t count = 0;
    require(query(context.physical_device(), &count, nullptr) == VK_SUCCESS, "nombre de formes KHR indisponible");
    std::vector<VkCooperativeMatrixPropertiesKHR> options(count,
        {.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
    if (count != 0)
      require(query(context.physical_device(), &count, options.data()) == VK_SUCCESS, "formes KHR indisponibles");
    for (const auto& option : options) {
      if (option.MSize != 16 || option.KSize != 16 || option.scope != VK_SCOPE_SUBGROUP_KHR ||
          option.saturatingAccumulation != VK_FALSE || option.AType != VK_COMPONENT_TYPE_FLOAT16_KHR ||
          option.BType != VK_COMPONENT_TYPE_FLOAT16_KHR || option.CType != VK_COMPONENT_TYPE_FLOAT16_KHR ||
          option.ResultType != VK_COMPONENT_TYPE_FLOAT16_KHR)
        continue;
      if (option.NSize == 8 && caps.max_shared_memory >= 26624) n8 = true;
      if (option.NSize == 16 && caps.max_shared_memory >= 28672) n16 = true;
    }
  }
  bool n8 = false;
  bool n16 = false;
};

class Timestamp {
 public:
  explicit Timestamp(const vk::VkContext& context) : context_(context), device_(context.device()) {
    const auto& instance = context.instance_functions();
    auto physical_device = context.physical_device();
    VkPhysicalDeviceProperties properties{};
    instance.vkGetPhysicalDeviceProperties(physical_device, &properties);
    period_ = properties.limits.timestampPeriod;
    std::uint32_t size = 0;
    instance.vkGetPhysicalDeviceQueueFamilyProperties(physical_device, &size, nullptr);
    std::vector<VkQueueFamilyProperties> families(size);
    instance.vkGetPhysicalDeviceQueueFamilyProperties(physical_device, &size, families.data());
    valid_bits_ = families.at(context.queue_family()).timestampValidBits;
    require(valid_bits_ > 0 && valid_bits_ <= 64 && period_ > 0, "horodatage GPU indisponible sur cette file");
    auto proc = [&](const char* name) { return instance.vkGetDeviceProcAddr(device_, name); };
    const auto create = reinterpret_cast<PFN_vkCreateQueryPool>(proc("vkCreateQueryPool"));
    destroy_ = reinterpret_cast<PFN_vkDestroyQueryPool>(proc("vkDestroyQueryPool"));
    reset_ = reinterpret_cast<PFN_vkCmdResetQueryPool>(proc("vkCmdResetQueryPool"));
    write_ = reinterpret_cast<PFN_vkCmdWriteTimestamp>(proc("vkCmdWriteTimestamp"));
    read_ = reinterpret_cast<PFN_vkGetQueryPoolResults>(proc("vkGetQueryPoolResults"));
    require(create && destroy_ && reset_ && write_ && read_, "fonctions d'horodatage GPU indisponibles");
    const VkQueryPoolCreateInfo info{.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                                     .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2};
    require(create(device_, &info, nullptr, &pool_) == VK_SUCCESS, "création du compteur GPU refusée");
  }
  Timestamp(const Timestamp&) = delete;
  Timestamp& operator=(const Timestamp&) = delete;
  ~Timestamp() {
    // L'enregistrement est détruit d'abord et appelle settle. Si la file reste bloquée,
    // le pool reste attaché au périphérique tant que ses commandes peuvent l'utiliser.
    if (!context_.stalled()) destroy_(device_, pool_, nullptr);
  }

  void begin(VkCommandBuffer cmd) const {
    reset_(cmd, pool_, 0, 2);
    write_(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, pool_, 0);
  }
  void end(VkCommandBuffer cmd) const { write_(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pool_, 1); }
  double milliseconds() const {
    std::array<std::uint64_t, 2> ticks{};
    require(read_(device_, pool_, 0, 2, sizeof(ticks), ticks.data(), sizeof(ticks[0]), VK_QUERY_RESULT_64_BIT) ==
                VK_SUCCESS,
            "lecture des deux horodatages GPU refusée");
    const auto mask = valid_bits_ == 64 ? ~std::uint64_t{0} : (std::uint64_t{1} << valid_bits_) - 1;
    return static_cast<double>((ticks[1] - ticks[0]) & mask) * period_ / 1e6;
  }

 private:
  const vk::VkContext& context_;
  VkDevice device_;
  VkQueryPool pool_ = VK_NULL_HANDLE;
  PFN_vkDestroyQueryPool destroy_ = nullptr;
  PFN_vkCmdResetQueryPool reset_ = nullptr;
  PFN_vkCmdWriteTimestamp write_ = nullptr;
  PFN_vkGetQueryPoolResults read_ = nullptr;
  std::uint32_t valid_bits_ = 0;
  double period_ = 0;
};

unsigned samples_arg(std::string_view input) {
  unsigned n = 0;
  const auto result = std::from_chars(input.data(), input.data() + input.size(), n);
  require(result.ec == std::errc{} && result.ptr == input.data() + input.size() && n >= 1 && n <= 16,
          "nombre de mesures attendu entre 1 et 16");
  return n;
}
}  // namespace

int main(int argc, char** argv) try {
  static_assert(std::endian::native == std::endian::little);
  const bool query = argc == 2 && std::string_view(argv[1]) == "--query-local-authorized";
  require(query || argc == 4 || argc == 6,
          "usage : span_coop_vulkan --query-local-authorized | PAQUET PROFIL --verify | "
          "PAQUET PROFIL --local-authorized SORTIE MESURES");
  fs::path package, view;
  Plan plan{};
  unsigned tile = 0;
  unsigned samples = 0;
  if (!query) {
    package = argv[1];
    const std::string_view profile(argv[2]);
    require(profile == "captured" || profile == "small" || profile == "small-unbanded", "profil inconnu");
    view = package / profile;
    plan = load_plan(view / "graph.txt");
    preflight(package, view, plan);
    tile = module_tile(package);
    std::cout << "relu_tile=" << tile << '\n';
    if (argc == 4 && std::string_view(argv[3]) == "--verify") return 0;
    const auto wanted = profile == "captured" ? "--captured-local-authorized" : "--local-authorized";
    require(argc == 6 && std::string_view(argv[3]) == wanted && !fs::exists(argv[4]),
            "mode explicite et nouvelle sortie requis");
    samples = samples_arg(argv[5]);
  }
  auto context = checked(vk::VkContext::create(
      {.device = rtx4070ti, .cooperative_matrix = true, .settle_floor = std::chrono::seconds(30)}));
  require(context->caps().uuid == rtx4070ti && context->caps().enabled.storage_buffer_16bit,
          "RTX 4070 Ti Vulkan et stockage FP16 attendus");
  const Shapes shapes(*context);
  std::cout << "KHR_M16N8K16_FP16=" << shapes.n8 << " KHR_M16N16K16_FP16=" << shapes.n16 << '\n';
  if (query) return 0;
  require(tile == 0 || (tile == 8 ? shapes.n8 : shapes.n16),
          "forme KHR ou sous-groupe 32 indisponible : sélectionner explicitement le paquet scalaire v2");
  std::cout << std::setprecision(9);
  const Timestamp timestamp(*context);
  Graph graph(package, plan, *context, tile);
  graph.replay(view / "input.f16", argv[4], timestamp, 2, samples);
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
