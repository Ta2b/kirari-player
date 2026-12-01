#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <span>
#include <string_view>

#include "fixture.h"

#ifndef RIFE_PARITY_CPU_ONLY
#include "gpu/cuda/backend/rife_native_plan.h"
#endif

namespace {

using namespace micro;

struct Case {
  int w, h, bank;
  bool activation;
};
constexpr Case cases[]{
    {64, 16, 0, false}, {64, 16, 1, false}, {71, 23, 0, true}, {71, 23, 1, true}, {71, 23, -1, true}};

const char* label(int bank) {
  if (bank == 0) return " X[0:16]";
  if (bank == 1) return " X[16:32]";
  return " dense";
}

std::uint64_t fingerprint(const Words& data) {
  std::uint64_t hash = 14695981039346656037ULL;
  for (auto word : data)
    for (int shift : {0, 8}) {
      hash ^= (word >> shift) & 0xff;
      hash *= 1099511628211ULL;
    }
  return hash;
}

void valid_fixture(const Fixture& f) {
  const auto& [flow, conv] = f.expected;
  if (flow.size() != static_cast<std::size_t>(f.w * f.h * kFlow) ||
      conv.size() != static_cast<std::size_t>(f.bank < 0 ? 0 : f.ow * f.oh * kOut) ||
      !(value(flow[0]) > 0 && value(flow[1]) < 0 && value(flow[2]) < 0 && value(flow[3]) > 0) ||
      std::equal(flow.begin(), flow.begin() + kFlow, flow.end() - kFlow))
    throw std::runtime_error("oracle ou géométrie incohérents");
  // Vérification indépendante du clamp en (0,0), où chaque échelle lit Z[0,0].
  constexpr double edge = (1 * 8 + 3 * 8 + 5 * 4 + 7 * 2) / 64.0;
  constexpr std::array corner{edge, -edge, -edge, edge};
  for (int c = 0; c < kFlow; ++c)
    if (flow[c] != bits(corner[c])) throw std::runtime_error("flot du premier pixel incohérent");
}

#ifndef RIFE_PARITY_CPU_ONLY

namespace nr = kirari::gpu::cuda::rife_native;
namespace cu = kirari::gpu::cuda;

void check(cudaError_t result, const char* action) {
  if (result != cudaSuccess)
    throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(result));
}

template <class T>
class Buffer {
 public:
  Buffer() = default;
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer() {
    if (ptr_ != nullptr) cudaFree(ptr_);
  }
  void upload(std::span<const T> host) {
    if (ptr_ != nullptr) throw std::runtime_error("double allocation");
    count_ = host.size();
    check(cudaMalloc(reinterpret_cast<void**>(&ptr_), host.size_bytes()), "allocation CUDA");
    check(cudaMemcpy(ptr_, host.data(), host.size_bytes(), cudaMemcpyHostToDevice), "copie vers la carte");
  }
  std::vector<T> download() const {
    std::vector<T> host(count_);
    check(cudaMemcpy(host.data(), ptr_, count_ * sizeof(T), cudaMemcpyDeviceToHost), "copie vers l’hôte");
    return host;
  }
  T* get() const { return ptr_; }

 private:
  T* ptr_ = nullptr;
  std::size_t count_ = 0;
};

constexpr std::size_t kGuard = 16;

Words unguard(const Words& words) {
  const auto poison = [](Word w) { return w == kPoison; };
  if (!std::all_of(words.begin(), words.begin() + kGuard, poison) ||
      !std::all_of(words.end() - kGuard, words.end(), poison))
    throw std::runtime_error("garde de sortie écrasée");
  return {words.begin() + kGuard, words.end() - kGuard};
}

Result launch(const Fixture& f) {
  static_assert(sizeof(__half) == sizeof(Word));
  Buffer<Word> rgb, ea, eb, flow, conv;
  std::array<Buffer<Word>, 4> ys;
  Buffer<std::uint32_t> weights;
  Buffer<float> bias, slope;
  rgb.upload(f.rgb_t);
  ea.upload(f.ea);
  eb.upload(f.eb);
  flow.upload(Words(f.w * f.h * kFlow + 2 * kGuard, kPoison));
  conv.upload(Words(f.ow * f.oh * kOut + 2 * kGuard, kPoison));
  nr::Dense dense;
  dense.cin = kIn;
  dense.cout = kOut;
  dense.w.reserve(f.weights.size());
  for (auto word : f.weights) dense.w.push_back(__ushort_as_half(word));
  weights.upload(nr::packed_weights(dense, kOut));
  bias.upload(f.bias);
  if (f.activation) slope.upload(f.slope);

  cu::FusedGlueParams g;
  g.height = g.out_height = f.h;
  g.width = g.out_width = f.w;
  g.flows = static_cast<int>(kScales.size());
  g.input = rgb.get();
  g.encode = ea.get();
  g.encode_b = eb.get();
  g.x = flow.get() + kGuard;
  g.x_pitch = cu::kRifeCompactFlowPitch;
  g.encode_hwc4 = true;
  for (std::size_t j = 0; j < ys.size(); ++j) {
    const auto& y = f.source[j];
    ys[j].upload(y.data);
    g.source[j] = {ys[j].get(), y.h, y.w, kScales[j], kY};
  }

  nr::Params p;
  p.cin = p.in_ld = kIn;
  p.iw = f.w;
  p.ih = f.h;
  p.ow = f.ow;
  p.oh = f.oh;
  p.out_ch = p.out_ld = kOut;
  p.out = reinterpret_cast<__half*>(conv.get() + kGuard);
  p.w = reinterpret_cast<const uint4*>(weights.get());
  p.bias = bias.get();
  p.slope = slope.get();
  const dim3 grid(ceildiv(f.ow, nr::kStagedGlueWidth), ceildiv(f.oh, nr::kWarps), 1);
  const auto kernel = nr::pick_staged_glue(kScales);
  const int shared = nr::staged_glue_smem(kScales);
  if (!kernel || shared != 19824) throw std::runtime_error("le lanceur D1 étroit a changé");
  kernel(grid, shared, nullptr, p, g);
  check(cudaGetLastError(), "lancement D1 étroit");
  check(cudaDeviceSynchronize(), "exécution D1 étroit");
  return {unguard(flow.download()), unguard(conv.download())};
}

bool inspect(std::string_view tensor, const Words& actual, const Words& expected, int width, int channels) {
  if (!expected.empty() && actual.size() != expected.size()) throw std::runtime_error("taille différente");
  std::size_t different = 0;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    const bool finite = (actual[i] & 0x7c00) != 0x7c00;
    if (finite && (expected.empty() || actual[i] == expected[i])) continue;
    if (different++ == 0) {
      const auto p = i / channels;
      std::cerr << tensor << " premier écart x=" << p % width << " y=" << p / width << " c=" << i % channels
                << " reçu=0x" << std::hex << actual[i];
      if (!expected.empty()) std::cerr << " attendu=0x" << expected[i];
      std::cerr << std::dec << '\n';
    }
  }
  std::cout << ' ' << tensor << '=' << actual.size() << " écarts=" << different << " fnv=0x" << std::hex
            << fingerprint(actual) << std::dec;
  return different == 0;
}

#endif

}  // namespace

int main(int argc, char** argv) try {
  if (argc != 2) throw std::runtime_error("usage : probe --cpu | SORTIE.bin");
  if (std::string_view(argv[1]) == "--cpu") {
    for (const auto& c : cases) {
      Fixture f(c.w, c.h, c.bank, c.activation);
      valid_fixture(f);
      std::cout << "CPU " << c.w << 'x' << c.h << label(c.bank) << " flot=" << f.expected.flow.size()
                << " conv=" << f.expected.conv.size() << " fnv=0x" << std::hex << fingerprint(f.expected.flow)
                << "/0x" << fingerprint(f.expected.conv) << std::dec << '\n';
    }
    return EXIT_SUCCESS;
  }
#ifdef RIFE_PARITY_CPU_ONLY
  throw std::runtime_error("cette construction ne contient que l’oracle CPU");
#else
  cudaDeviceProp props{};
  check(cudaGetDeviceProperties(&props, 0), "lecture de la carte CUDA 0");
  if (props.major != 8 || props.minor != 9) throw std::runtime_error("SM89 requis");
  std::cout << props.name << " SM" << props.major << props.minor << '\n';
  std::ofstream dump(argv[1], std::ios::binary);
  if (!dump) throw std::runtime_error("impossible d’ouvrir le dump");
  bool pass = true;
  for (const auto& c : cases) {
    Fixture f(c.w, c.h, c.bank, c.activation);
    valid_fixture(f);
    const Result r = launch(f);
    std::cout << c.w << 'x' << c.h << label(c.bank);
    pass &= inspect("flot", r.flow, f.expected.flow, f.w, kFlow);
    pass &= inspect("conv", r.conv, f.expected.conv, f.ow, kOut);
    std::cout << '\n';
    for (const auto* data : {&r.flow, &r.conv})
      dump.write(reinterpret_cast<const char*>(data->data()), data->size() * sizeof(Word));
  }
  dump.close();
  if (!dump) throw std::runtime_error("écriture du dump incomplète");
  return pass ? EXIT_SUCCESS : EXIT_FAILURE;
#endif
} catch (const std::exception& exc) {
  std::cerr << exc.what() << '\n';
  return EXIT_FAILURE;
}
