// Rejoue l'arène de bandes via le recorder Vulkan existant de Kirari.
#include "gpu/slang/network.h"

namespace {
using namespace c64;
using namespace c64::balanced;

Plan read_replay(const fs::path& folder, const fs::path& shader, U& width, U& height) {
  std::ifstream input(folder / "replay.txt");
  std::string kind;
  require(bool(input >> kind >> width >> height) && kind == "span-bands-f32" && width && height,
          "en-tête SPAN invalide");
  Plan plan;
  while (input >> kind) {
    if (kind == "view") {
      std::string name, file;
      VkDeviceSize bytes = 0;
      require(bool(input >> name >> bytes >> file) && bytes && bytes % 4 == 0, "vue SPAN invalide");
      const auto path = file == "-" ? fs::path{} : folder / file;
      require(plan.views.emplace(name, View{bytes, 0, 0, path}).second, "vue SPAN dupliquée");
    } else if (kind == "dispatch") {
      U gx = 0, gy = 0;
      require(bool(input >> gx >> gy) && gx && gy, "grille SPAN invalide");
      const auto name = std::to_string(gx) + "x" + std::to_string(gy);
      plan.kernels.try_emplace(name, Kernel{shader, gx, gy});
      Launch launch{name, std::vector<std::string>(8)};
      for (auto& view : launch.args)
        require(bool(input >> view) && plan.views.contains(view), "liaison SPAN inconnue");
      plan.launches.push_back(std::move(launch));
    } else {
      throw std::runtime_error("enregistrement SPAN inconnu");
    }
  }
  require(input.eof() && plan.views.contains("X") && plan.views.contains("Y") && !plan.launches.empty(),
          "recette SPAN incomplète");
  return plan;
}
}  // namespace

int main(int argc, char** argv) try {
  const bool measure = argc == 5 && std::string_view(argv[4]) == "--measure";
  require(argc == 4 || measure, "span_replay_gpu DOSSIER SHADER SORTIE [--measure]");
  const fs::path folder(argv[1]), shader(argv[2]), output(argv[3]);
  require(!fs::exists(output), "sortie déjà présente");
  U width = 0, height = 0;
  auto plan = read_replay(folder, shader, width, height);
  constexpr std::array<std::uint8_t, 16> uuid{0x73, 0x4b, 0x8f, 0x77, 0x02, 0x47, 0xbd, 0x1e,
                                              0x82, 0xeb, 0x5a, 0x94, 0xbb, 0x03, 0x1e, 0x31};
  Device gpu;
  gpu.open(true, false, false, uuid, false, false);
  const auto source = plan.views.at("X").file;
  if (measure) {
    Network net(gpu, plan, 3, true, {width, height});
    net.execute(source, output);
    return 0;
  }
  const auto input = read(source);
  Bytes result(plan.views.at("Y").bytes);
  Network net(gpu, plan, 1, false, {width, height});
  net.initialize(Endpoints::Host, source);
  net.execute_host(input, result);
  std::ofstream file(output, std::ios::binary);
  file.write(reinterpret_cast<const char*>(result.data()), static_cast<std::streamsize>(result.size()));
  file.close();
  require(bool(file), "écriture SPAN incomplète");
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
