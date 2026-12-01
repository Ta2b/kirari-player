#include "graph_recording.h"

namespace {
using namespace kirari::bake::span_native::detail;
constexpr vk::DeviceUuid rtx4070ti{0x73, 0x4b, 0x8f, 0x77, 0x02, 0x47, 0xbd, 0x1e,
                                   0x82, 0xeb, 0x5a, 0x94, 0xbb, 0x03, 0x1e, 0x31};
}  // namespace

int main(int argc, char** argv) try {
  static_assert(std::endian::native == std::endian::little);
  require(argc == 4 || argc == 5,
          "usage : span_native_vulkan PAQUET PROFIL --verify | PAQUET PROFIL --local-authorized SORTIE");
  const fs::path package(argv[1]);
  const std::string_view profile(argv[2]);
  require(profile == "captured" || profile == "small" || profile == "small-unbanded", "profil inconnu");
  const auto view = package / profile;
  const auto plan = load_plan(view / "graph.txt");
  preflight(package, view, plan);
  if (argc == 4 && std::string_view(argv[3]) == "--verify") return 0;
  const auto wanted = profile == "captured" ? "--captured-local-authorized" : "--local-authorized";
  require(argc == 5 && std::string_view(argv[3]) == wanted && !fs::exists(argv[4]),
          "mode explicite et nouvelle sortie requis");
  auto context =
      checked(vk::VkContext::create({.device = rtx4070ti, .settle_floor = std::chrono::seconds(30)}));
  require(context->caps().uuid == rtx4070ti && context->caps().enabled.storage_buffer_16bit,
          "RTX 4070 Ti Vulkan et stockage FP16 attendus");
  Graph graph(package, plan, *context);
  graph.replay(view / "input.f16", argv[4]);
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
