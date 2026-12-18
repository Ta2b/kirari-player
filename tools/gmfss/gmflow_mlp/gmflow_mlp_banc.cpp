// Bench of native GMFlow's MLP: the player's reading of the ONNX pair, the nets/gmflow/mlp_net.cu kernel, and
// two measurements.
//
// --check FOLDER: the real inputs gmflow_mlp_emule.py --banc FOLDER writes (FP16 x and message of a real
// pair, the output of the FP32 graph and that of the emulated kernel) run on the card. Holds if the PSNR
// against FP32 is the emulation's within 0.1 dB and if at most 0.1 % of the values are more than one FP16 ulp
// from the emulation (the order of the mma's f32 sums changes a rounding now and then, nothing more);
// otherwise the bench returns 1: a wrong kernel is not timed.
//
// The times: for each token count (--tokens, otherwise those of the 1280x768 and 1920x1152 pairs, full flow
// and half flow, at the eighth and the quarter), one launch captured in a CUDA graph replayed --iterations
// times, each between two events (like trtexec --useCudaGraph): median and minimum. --check without --tokens
// times nothing.
//
//   gmflow_mlp_banc PAIR.onnx [--block 64|128] [--layer N] [--iterations N] [--tokens T ...]
//                   [--check FOLDER]
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cuda_runtime_api.h>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "gpu/nvidia/nets/gmflow/net.h"
#include "kernels/ref/half.h"
#include "onnx/gmflow_mlp.h"

namespace {

namespace cu = kirari::gpu::cuda;
namespace half = kirari::kernels::ref;
constexpr int kChannels = kirari::onnx::kGmflowMlpChannels;

// The tokens of a launch (batch × height × width): 1280x768 pair (GMFlow on 640x384) then 1920x1152, full
// flow then half flow, the eighth (batch 2) then the quarter (batch 4).
const std::vector<long> kDefaultTokens{2 * 3840, 4 * 15360, 2 * 960,  4 * 3840,
                                       2 * 8640, 4 * 34560, 2 * 2160, 4 * 8640};

struct Options {
  std::filesystem::path pair;
  cu::GmflowMlpBlock block = cu::GmflowMlpBlock::k64;
  int layer = 0;
  int iterations = 300;
  std::vector<long> tokens;
  std::filesystem::path check;
};

// An integer, all of the text read (from_chars, like src/).
bool number(const char* text, long& out) {
  const char* end = text + std::strlen(text);
  const auto [at, error] = std::from_chars(text, end, out);
  return error == std::errc() && at == end;
}

bool parse(int argc, char** argv, Options& o) {
  if (argc < 2) return false;
  o.pair = argv[1];
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    const bool more = i + 1 < argc;
    if (a == "--block" && more) {
      o.block = std::strcmp(argv[++i], "128") == 0 ? cu::GmflowMlpBlock::k128 : cu::GmflowMlpBlock::k64;
    } else if ((a == "--layer" || a == "--iterations" || a == "--tokens") && more) {
      long v = 0;
      if (!number(argv[++i], v) || v < 0) return false;
      if (a == "--layer") o.layer = static_cast<int>(v);
      if (a == "--iterations") o.iterations = std::max(1, static_cast<int>(v));
      if (a == "--tokens") o.tokens.push_back(v);
    } else if (a == "--check" && more) {
      o.check = argv[++i];
    } else {
      return false;
    }
  }
  if (o.tokens.empty() && o.check.empty()) o.tokens = kDefaultTokens;  // --check alone: no times
  return true;
}

bool ok(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return true;
  std::fprintf(stderr, "%s : %s\n", what, cudaGetErrorString(e));
  return false;
}

template <class T>
std::vector<T> read_raw(const std::filesystem::path& path, std::size_t count) {
  std::vector<T> out(count);
  std::ifstream in(path, std::ios::binary);
  in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(count * sizeof(T)));
  if (!in) out.clear();
  return out;
}

// Device memory for the time of a measurement.
struct Device {
  void* p = nullptr;
  explicit Device(std::size_t bytes) {
    if (cudaMalloc(&p, bytes) != cudaSuccess) p = nullptr;
  }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  ~Device() {
    if (p != nullptr) static_cast<void>(cudaFree(p));
  }
};

// A --check input: FOLDER/banc.txt, one line "scale layer tokens prefix".
struct Case {
  int scale = 0;
  int layer = 0;
  long tokens = 0;
  std::string prefix;
};

std::vector<Case> read_cases(const std::filesystem::path& dir) {
  std::vector<Case> out;
  std::ifstream in(dir / "banc.txt");
  for (std::string line; std::getline(in, line);) {
    std::istringstream s(line);
    Case c;
    if (s >> c.scale >> c.layer >> c.tokens >> c.prefix) out.push_back(c);
  }
  return out;
}

// PSNR of y (FP16) against ref, on the reference's peak.
double psnr(const std::vector<std::uint16_t>& y, const std::vector<float>& ref) {
  double se = 0.0, peak = 0.0;
  for (std::size_t i = 0; i < y.size(); ++i) {
    const double d = static_cast<double>(half::half_to_float(y[i])) - ref[i];
    se += d * d;
    peak = std::max(peak, std::abs(static_cast<double>(ref[i])));
  }
  const double mse = se / static_cast<double>(y.size());
  return mse > 0.0 ? 10.0 * std::log10(peak * peak / mse) : 999.0;
}

// The card's output against the kernel's emulation (values more than one FP16 ulp apart, largest difference)
// and against the FP32 graph (PSNR, compared with the emulation's). Returns true if the input holds.
bool compare(const Case& c, const std::vector<std::uint16_t>& got, const std::vector<float>& ref,
             const std::vector<std::uint16_t>& emulated) {
  const auto ordered = [](std::uint16_t h) {
    return (h & 0x8000U) != 0 ? -static_cast<int>(h & 0x7fffU) : static_cast<int>(h);
  };
  double worst = 0.0;
  long off = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    worst = std::max(
        worst, std::abs(static_cast<double>(half::half_to_float(got[i])) - half::half_to_float(emulated[i])));
    if (std::abs(ordered(got[i]) - ordered(emulated[i])) > 1) ++off;
  }
  const double card = psnr(got, ref), emu = psnr(emulated, ref);
  const bool held =
      static_cast<double>(off) <= 1e-3 * static_cast<double>(got.size()) && std::abs(card - emu) <= 0.1;
  std::printf("| %s | %d | %d | %ld | %.2f | %.2f | %ld (%.4f %%) | %.3e | %s |\n", c.prefix.c_str(), c.scale,
              c.layer, c.tokens, card, emu, off,
              100.0 * static_cast<double>(off) / static_cast<double>(got.size()), worst,
              held ? "oui" : "NON");
  return held;
}

bool check(const cu::GmflowMlpNet& net, const std::filesystem::path& dir) {
  std::printf("Contrôle sur la carte (%s)\n", dir.string().c_str());
  std::printf(
      "| entrée | échelle | couche | jetons | PSNR carte / FP32 (dB) | PSNR émulation / FP32 (dB) "
      "| à plus d'un ulp de l'émulation | plus grand écart à l'émulation | tenu |\n"
      "|---|---|---|---|---:|---:|---:|---:|---|\n");
  const std::vector<Case> cases = read_cases(dir);
  bool all = !cases.empty();
  for (const Case& c : cases) {
    const auto n = static_cast<std::size_t>(c.tokens) * kChannels;
    const auto x = read_raw<std::uint16_t>(dir / (c.prefix + ".x.f16"), n);
    const auto m = read_raw<std::uint16_t>(dir / (c.prefix + ".message.f16"), n);
    const auto ref = read_raw<float>(dir / (c.prefix + ".ref.f32"), n);
    const auto emu = read_raw<std::uint16_t>(dir / (c.prefix + ".natif.f16"), n);
    if (x.empty() || m.empty() || ref.empty() || emu.empty()) {
      std::fprintf(stderr, "%s : fichiers incomplets\n", c.prefix.c_str());
      return false;
    }
    Device dx(n * 2), dm(n * 2), dout(n * 2);
    std::vector<std::uint16_t> got(n);
    if (!ok(cudaMemcpy(dx.p, x.data(), n * 2, cudaMemcpyHostToDevice), "copie") ||
        !ok(cudaMemcpy(dm.p, m.data(), n * 2, cudaMemcpyHostToDevice), "copie") ||
        !ok(net.run(nullptr, c.layer, dx.p, dm.p, dout.p, c.tokens), "lancement") ||
        !ok(cudaMemcpy(got.data(), dout.p, n * 2, cudaMemcpyDeviceToHost), "retour"))
      return false;
    all = compare(c, got, ref, emu) && all;
  }
  std::printf("%s\n",
              all ? "contrôle tenu" : "contrôle NON tenu : le noyau est faux, ses temps ne valent rien");
  return all;
}

// Median and minimum of a launch of tokens tokens (CUDA graph replayed, one replay between two events).
bool time_one(const cu::GmflowMlpNet& net, int layer, long tokens, int iterations, int hidden) {
  const auto n = static_cast<std::size_t>(tokens) * kChannels;
  std::vector<std::uint16_t> host(n);
  std::uint32_t seed = 12345U;
  for (std::uint16_t& h : host) {
    seed = seed * 1664525U + 1013904223U;
    h = half::float_to_half(static_cast<float>(seed >> 8U) / 8388608.0F - 1.0F);
  }
  Device x(n * 2), m(n * 2), out(n * 2);
  cudaStream_t stream = nullptr;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  cudaEvent_t start = nullptr, stop = nullptr;
  bool fine = ok(cudaMemcpy(x.p, host.data(), n * 2, cudaMemcpyHostToDevice), "copie") &&
              ok(cudaMemcpy(m.p, host.data(), n * 2, cudaMemcpyHostToDevice), "copie") &&
              ok(cudaStreamCreate(&stream), "flux") && ok(cudaEventCreate(&start), "événement") &&
              ok(cudaEventCreate(&stop), "événement");
  for (int i = 0; fine && i < 20; ++i) fine = ok(net.run(stream, layer, x.p, m.p, out.p, tokens), "chauffe");
  fine = fine && ok(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "capture") &&
         ok(net.run(stream, layer, x.p, m.p, out.p, tokens), "capture") &&
         ok(cudaStreamEndCapture(stream, &graph), "capture") &&
         ok(cudaGraphInstantiate(&exec, graph, 0), "graphe");
  std::vector<float> ms;
  for (int i = 0; fine && i < iterations; ++i) {
    float t = 0.F;
    fine = ok(cudaEventRecord(start, stream), "événement") && ok(cudaGraphLaunch(exec, stream), "rejeu") &&
           ok(cudaEventRecord(stop, stream), "événement") && ok(cudaEventSynchronize(stop), "attente") &&
           ok(cudaEventElapsedTime(&t, start, stop), "temps");
    ms.push_back(t);
  }
  if (exec != nullptr) static_cast<void>(cudaGraphExecDestroy(exec));
  if (graph != nullptr) static_cast<void>(cudaGraphDestroy(graph));
  if (start != nullptr) static_cast<void>(cudaEventDestroy(start));
  if (stop != nullptr) static_cast<void>(cudaEventDestroy(stop));
  if (stream != nullptr) static_cast<void>(cudaStreamDestroy(stream));
  if (!fine || ms.empty()) return false;
  std::ranges::sort(ms);
  const double median = ms[ms.size() / 2];
  const double flops = 2.0 * static_cast<double>(tokens) * 3.0 * kChannels * hidden;  // 256 · h + h · 128
  std::printf("| %ld | %.4f | %.4f | %.1f |\n", tokens, median, static_cast<double>(ms.front()),
              flops / (median * 1e-3) / 1e12);
  std::printf("temps %ld %.4f %.4f\n", tokens, median, static_cast<double>(ms.front()));
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  Options o;
  if (!parse(argc, argv, o)) {
    std::fprintf(stderr,
                 "usage : gmflow_mlp_banc PAIRE.onnx [--block 64|128] [--layer N] [--iterations N] "
                 "[--tokens T ...] [--check DOSSIER]\n");
    return 2;
  }
  std::ifstream in(o.pair, std::ios::binary);
  const std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  const auto mlp = kirari::onnx::gmflow_mlp({reinterpret_cast<const std::byte*>(bytes.data()), bytes.size()});
  if (!mlp) {
    std::fprintf(stderr, "refusé : %s\n", mlp.error().detail.c_str());
    return 1;
  }
  long most = o.tokens.empty() ? 1 : *std::ranges::max_element(o.tokens);
  if (!o.check.empty())
    for (const Case& c : read_cases(o.check)) most = std::max(most, c.tokens);
  std::string error;
  const auto net = cu::GmflowMlpNet::create(*mlp, most, o.block, error);
  if (net == nullptr) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return 1;
  }
  cudaDeviceProp prop{};
  static_cast<void>(cudaGetDeviceProperties(&prop, 0));
  std::printf("MLP de GMFlow natif, %s, bloc de %d jetons, couche %d, sommes f32\n", prop.name,
              o.block == cu::GmflowMlpBlock::k128 ? 128 : 64, o.layer);
  if (!o.check.empty() && !check(*net, o.check)) return 1;
  if (o.tokens.empty()) return 0;
  std::printf("| jetons | médiane (ms) | min (ms) | TFLOPS à la médiane |\n|---|---|---|---|\n");
  for (const long t : o.tokens) {
    if (!time_one(*net, o.layer, t, o.iterations, mlp->hidden)) return 1;
  }
  return 0;
}
