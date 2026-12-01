// Réutilise le banc de tampons résidents de Kirari, sans modifier le lecteur.
#include <bit>
#include <cmath>
#include <limits>

#include "../../../src/gpu/slang/network.h"

namespace {
using namespace c64;
using namespace c64::balanced;

constexpr std::array<const char*, 4> ops{"conv", "warp", "fused", "split"};

struct Fixture {
  fs::path dir;
  Bytes input;
  std::array<U, 7> shape{};
  U count{};
  explicit Fixture(const fs::path& p) : dir(p), input(read(p / "input.f32")) {
    static_assert(std::endian::native == std::endian::little);
    const auto s = read(p / "shape.u32");
    require(s.size() == sizeof(shape), "taille shape invalide");
    std::memcpy(shape.data(), s.data(), s.size());
    const auto w = shape[0], h = shape[1], c = shape[2];
    require(w && h && c && w <= 4096 && h <= 4096 && c <= 64, "dimensions invalides");
    const auto pixels = std::uint64_t{w} * h;
    const auto n = pixels * c;
    require(n <= 16000000, "fixture au-delà de la borne");
    count = static_cast<U>(n);
    require(shape[3] == n && shape[4] == n + 2 * pixels && shape[5] == shape[4] + 9 * c * c &&
                shape[6] == shape[5] + c && input.size() == (shape[6] + pixels) * sizeof(float),
            "offsets ou taille de fixture invalides");
  }

  Plan plan(const fs::path& shaders, const std::string& op, U batch = 1) const {
    Plan result;
    result.views.emplace("X", View{input.size()});
    result.views.emplace("shape", View{sizeof(shape), 0, 0, dir / "shape.u32"});
    result.views.emplace("Y", View{count * sizeof(float)});
    const U total = (count + 63) / 64, gx = std::min(total, 32768u), gy = (total + gx - 1) / gx;
    auto add_kernel = [&](const std::string& name) {
      result.kernels.emplace(name, Kernel{shaders / (name + ".spv"), gx, gy});
    };
    if (op == "split") {
      result.views.emplace("C", View{count * sizeof(float)});
      result.views.emplace("W", View{count * sizeof(float)});
      for (const auto* name : {"conv", "warp", "mix"}) add_kernel(name);
      for (U i = 0; i < batch; ++i) {
        result.launches.push_back({"conv", {"X", "shape", "C"}});
        result.launches.push_back({"warp", {"X", "shape", "W"}});
        result.launches.push_back({"mix", {"X", "shape", "Y", "C", "W"}});
      }
    } else {
      add_kernel(op);
      for (U i = 0; i < batch; ++i) result.launches.push_back({op, {"X", "shape", "Y"}});
    }
    return result;
  }
};

float element(const Bytes& b, U i) {
  float f{};
  std::memcpy(&f, b.data() + i * sizeof(float), sizeof(float));
  return f;
}

void check(const Fixture& fixture, const std::string& op, const Bytes& actual) {
  const auto ref = read(fixture.dir / ((op == "split" ? "fused" : op) + std::string(".ref.f32")));
  require(ref.size() == actual.size() && ref.size() == fixture.count * sizeof(float),
          "taille de sortie inattendue");
  double max_abs = 0;
  U bad = 0;
  for (U i = 0; i < fixture.count; ++i) {
    const double a = element(actual, i), r = element(ref, i);
    const auto error = std::abs(a - r);
    if (!std::isfinite(a) || !std::isfinite(r) || error > 1e-5 + 2e-5 * std::abs(r)) ++bad;
    if (std::isfinite(error)) max_abs = std::max(max_abs, error);
  }
  std::cout << "parity\t" << op << "\tcount\t" << fixture.count << "\tbad\t" << bad << "\tmax_abs\t"
            << max_abs << '\n';
  require(bad == 0, "échec de parité avec l'oracle indépendant");
}

void write(const fs::path& path, const Bytes& values) {
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(values.size()));
  require(out.good(), "écriture de sortie incomplète");
}
}  // namespace

int main(int argc, char** argv) try {
  // Pas de création de périphérique pour --help ni paramètre absent.
  if (argc < 5 || argc > 8) {
    std::cerr << "Usage : vulkan_probe SHADERS FIXTURE OUTPUT check|ITERATIONS [BATCH [OP [NOM_GPU]]]\n";
    return argc == 2 && std::string_view(argv[1]) == "--help" ? 0 : 1;
  }
  const auto mode = std::string_view(argv[4]);
  const auto iterations = mode == "check" ? 1u : dimension(argv[4], 200);
  const auto batch = argc >= 6 ? dimension(argv[5], 32) : 1u;
  const auto chosen = argc >= 7 ? std::string_view(argv[6]) : std::string_view{};
  require(chosen.empty() || std::ranges::any_of(ops, [&](const char* name) { return name == chosen; }),
          "opérateur inconnu");
  require(mode != "check" || batch == 1, "pas de batch en qualification");
  const Fixture fixture(argv[2]);
  fs::create_directories(argv[3]);
  Device gpu;
  gpu.open(true, false,
           false);  // chemin scalaire, aucune extension de matrices coopératives ni de partage FD.
  if (argc == 8) require(std::string_view(gpu.props.deviceName) == argv[7], "GPU différent du nom exact");
  std::cout << "device\t" << gpu.props.deviceName << "\tdriverVersion\t" << gpu.props.driverVersion
            << "\tapiVersion\t" << gpu.props.apiVersion << '\n';
  for (const auto* name : ops) {
    const std::string op(name);
    if ((!chosen.empty() && op != chosen) || (chosen.empty() && mode == "check" && op == "split")) continue;
    const auto destination = fs::path(argv[3]) / (op + ".out.f32");
    auto p = fixture.plan(argv[1], op);
    // Le contrôle de sortie intégral précède les passages chronométrés.
    {
      Network net(gpu, p, 1);
      net.initialize(Endpoints::Host, fixture.dir / "input.f32");
      Bytes output(fixture.count * sizeof(float));
      net.execute_host(fixture.input, output);
      check(fixture, op, output);
      write(destination, output);
    }
    if (mode != "check") {
      // Nouveau plan : le lanceur existant a détruit ses handles dans le bloc précédent.
      auto timed = fixture.plan(argv[1], op, batch);
      std::cout << "measure\t" << op << "\tbatch\t" << batch << '\n';
      Network net(gpu, timed, iterations);
      net.execute(fixture.dir / "input.f32", destination);
      check(fixture, op, read(destination));
    }
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
