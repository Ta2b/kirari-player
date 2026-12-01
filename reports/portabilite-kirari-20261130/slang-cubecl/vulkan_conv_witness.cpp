// Témoin réel net_conv.comp, FP32, 540p HWC16, QUADS=4 et PIX/WG du moteur courant.
#include <cmath>

#include "../../../src/gpu/slang/network.h"

namespace {
using namespace c64;
using namespace c64::balanced;
constexpr U width = 960, height = 540, channels = 16, count = width * height * channels;
constexpr auto bytes = std::uint64_t{count} * sizeof(float);
Plan plan(const fs::path& pack, U wg, U pix, U batch) {
  Plan p;
  p.views.emplace("X", View{bytes});
  p.views.emplace("Y", View{bytes});
  p.views.emplace("W", View{channels * channels * 9 * sizeof(float), 0, 0, pack / "weights.f32"});
  p.views.emplace("B", View{channels * sizeof(float), 0, 0, pack / "bias.f32"});
  const auto name = "net_conv_540p_q4_wg" + std::to_string(wg) + "_pix" + std::to_string(pix) + ".spv";
  p.kernels.emplace("conv", Kernel{pack / name, (width + wg * pix - 1) / (wg * pix), height});
  // Bindings 3/4/6 non utilisés pour ACT=RESIDUAL=0, SPLIT=1 ; toujours des buffers valides.
  for (U i = 0; i < batch; ++i) p.launches.push_back({"conv", {"X", "W", "B", "X", "X", "Y", "X"}});
  return p;
}

void verify(const Bytes& output, const fs::path& reference) {
  const auto ref = read(reference);
  require(output.size() == bytes && ref.size() == bytes, "forme de sortie incorrecte");
  U bad = 0;
  double max_abs = 0;
  for (U i = 0; i < count; ++i) {
    float a{}, b{};
    std::memcpy(&a, output.data() + 4 * i, 4);
    std::memcpy(&b, ref.data() + 4 * i, 4);
    const auto error = std::abs(double(a) - b);
    if (!std::isfinite(a) || !std::isfinite(b) || error > 1e-5 + 2e-5 * std::abs(double(b))) ++bad;
    if (std::isfinite(error)) max_abs = std::max(max_abs, error);
  }
  std::cout << "parity\tconv\tcount\t" << count << "\tbad\t" << bad << "\tmax_abs\t" << max_abs << '\n';
  require(!bad, "témoin Vulkan hors oracle");
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc != 9) {
    std::cerr << "Usage : vulkan_conv_witness PACK FIXTURE OUTPUT WG PIX check|ITERATIONS BATCH NOM_GPU\n";
    return argc == 2 && std::string_view(argv[1]) == "--help" ? 0 : 1;
  }
  const fs::path pack = argv[1], fixture = argv[2], output = argv[3];
  const auto wg = dimension(argv[4], 128), pix = dimension(argv[5], 4), batch = dimension(argv[7], 32);
  require((wg == 64 || wg == 128) && (pix == 1 || pix == 2 || pix == 4),
          "configuration non listée par le moteur");
  const bool quality = std::string_view(argv[6]) == "check";
  require(!quality || batch == 1, "qualification sans batch");
  const auto iterations = quality ? 1u : dimension(argv[6], 200);
  const auto x = read(pack / "x.f32");
  require(x.size() == bytes, "input HWC16 540p requis");
  fs::create_directories(output);
  Device gpu;
  gpu.open(true, false, false);
  require(std::string_view(gpu.props.deviceName) == argv[8], "GPU différent du nom exact");
  std::cout << "device\t" << gpu.props.deviceName << "\twg\t" << wg << "\tpix\t" << pix << '\n';
  {
    auto p = plan(pack, wg, pix, 1);
    Network net(gpu, p, 1);
    net.initialize(Endpoints::Host, pack / "x.f32");
    Bytes actual(bytes);
    net.execute_host(x, actual);
    verify(actual, fixture / "conv.ref.f32");
    std::ofstream file(output / "conv.out.f32", std::ios::binary);
    file.write(reinterpret_cast<const char*>(actual.data()), actual.size());
    require(file.good(), "écriture incomplète");
  }
  if (!quality) {
    auto p = plan(pack, wg, pix, batch);
    Network net(gpu, p, iterations);
    std::cout << "measure\tconv\tbatch\t" << batch << '\n';
    net.execute(pack / "x.f32", output / "conv.out.f32");
    verify(read(output / "conv.out.f32"), fixture / "conv.ref.f32");
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
