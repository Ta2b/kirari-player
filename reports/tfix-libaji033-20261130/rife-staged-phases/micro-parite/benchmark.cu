#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <openssl/evp.h>
#include <span>
#include <string>
#include <string_view>

#include "fixture.h"
#include "gpu/cuda/backend/rife_native_plan.h"

namespace {

namespace rn = kirari::gpu::cuda::rife_native;
namespace cu = kirari::gpu::cuda;
using namespace micro;

constexpr int kWidth = 1920, kHeight = 1088, kPixels = kWidth * kHeight;
constexpr int kQuarter = 32, kHead = 64, kWarpRows = 1;
constexpr int kBatch = 8, kSamples = 12, kWarm = 4;
constexpr auto kSums = cu::RifeNativeSums::kF16;

void check(cudaError_t rc, const char* op) {
  if (rc != cudaSuccess) throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(rc));
}

template <class T, cudaError_t (*Destroy)(T)>
struct Handle {
  Handle() = default;
  Handle(const Handle&) = delete;
  Handle& operator=(const Handle&) = delete;
  ~Handle() {
    if (get != nullptr) Destroy(get);
  }
  T get = nullptr;
};

template <class T>
struct Buffer {
  Buffer() = default;
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer() {
    if (data != nullptr) cudaFree(data);
  }

  void allocate(std::size_t count) {
    size = count;
    check(cudaMalloc(reinterpret_cast<void**>(&data), size * sizeof(T)), "allocation");
  }
  void upload(std::span<const T> input) {
    allocate(input.size());
    check(cudaMemcpy(data, input.data(), input.size_bytes(), cudaMemcpyHostToDevice), "copie vers GPU");
  }
  void poison() { check(cudaMemset(data, 0xff, size * sizeof(T)), "poison de sortie"); }
  T* data = nullptr;
  std::size_t size = 0;
};

void signature(std::string_view name, const Buffer<Word>& buffer) {
  Words host(buffer.size);
  check(cudaMemcpy(host.data(), buffer.data, host.size() * sizeof(Word), cudaMemcpyDeviceToHost),
        "copie vers CPU pour SHA-256");
  const auto bad = std::find_if(host.begin(), host.end(), [](Word w) { return (w & 0x7c00) == 0x7c00; });
  if (bad != host.end())
    throw std::runtime_error(std::string(name) + " : mot non fini à l'indice " +
                             std::to_string(bad - host.begin()));
  std::array<unsigned char, 32> sha{};
  std::size_t count = 0;
  if (EVP_Q_digest(nullptr, "SHA256", nullptr, host.data(), host.size() * sizeof(Word), sha.data(), &count) !=
          1 ||
      count != sha.size())
    throw std::runtime_error("SHA-256 indisponible");
  std::cout << name << '\t' << host.size() << '\t' << std::hex << std::setfill('0');
  for (unsigned char v : sha) std::cout << std::setw(2) << static_cast<unsigned>(v);
  std::cout << std::dec << '\n';
}

struct Weights {
  Buffer<std::uint32_t> packed;
  Buffer<float> bias, slope;

  void attach(rn::Params& p, const rn::Dense& dense, int tile, std::span<const float> slopes = {}) {
    packed.upload(rn::packed_weights(dense, tile));
    bias.upload(dense.bias);
    if (!slopes.empty()) slope.upload(slopes);
    p.w = reinterpret_cast<const uint4*>(packed.data);
    p.bias = bias.data;
    p.slope = slope.data;
  }
};

rn::Dense synthetic(int phases, int taps, int cin, int cout, int seed) {
  rn::Dense d;
  d.phases = phases;
  d.taps = taps;
  d.cin = cin;
  d.cout = cout;
  for (int ph = 0; ph < phases; ++ph)
    for (int o = 0; o < cout; ++o) {
      d.bias.push_back((1 + ((7 * o + 31 * ph + seed) % 17)) / 128.0F);
      for (int tap = 0; tap < taps; ++tap)
        for (int c = 0; c < cin; ++c)
          d.w.push_back(__ushort_as_half(bits(
              ((7 * (ph + 1) * (c + 1) + 11 * o + 5 * tap + 13 * seed + 3 * (c + 1) * (tap + 1)) % 19 - 9) /
              256.0)));
    }
  return d;
}

struct Bench {
  Bench() {
    static_assert(sizeof(__half) == sizeof(Word));
    check(cudaStreamCreateWithFlags(&stream.get, cudaStreamNonBlocking), "création stream");
    const Fixture f(kWidth, kHeight, -1, true, false);
    rgb.upload(f.rgb_t);
    ea.upload(f.ea);
    eb.upload(f.eb);
    g.height = g.out_height = kHeight;
    g.width = g.out_width = kWidth;
    g.flows = static_cast<int>(kScales.size());
    g.input = rgb.data;
    g.encode = ea.data;
    g.encode_b = eb.data;
    g.x_pitch = cu::kRifeCompactFlowPitch;
    g.encode_hwc4 = true;
    for (std::size_t j = 0; j < ys.size(); ++j) {
      const auto& y = f.source[j];
      ys[j].upload(y.data);
      g.source[j] = {ys[j].data, y.h, y.w, kScales[j], kY};
    }
    flow.allocate(kPixels * kFlow);
    conv0.allocate(kPixels / 4 * kOut);
    conv1.allocate(kPixels / 16 * kQuarter);
    image.allocate(kPixels * 3);
    g.x = flow.data;

    p0.cin = p0.in_ld = kIn;
    p0.ih = kHeight;
    p0.iw = kWidth;
    p0.oh = kHeight / 2;
    p0.ow = kWidth / 2;
    p0.out_ch = p0.out_ld = kOut;
    p0.out = reinterpret_cast<__half*>(conv0.data);
    rn::Dense d;
    d.cin = kIn;
    d.cout = kOut;
    d.bias.assign(f.bias.begin(), f.bias.end());
    d.w.reserve(f.weights.size());
    for (Word w : f.weights) d.w.push_back(__ushort_as_half(w));
    weights0.attach(p0, d, kOut, f.slope);

    p1.cin = p1.in_ld = kOut;
    p1.ih = kHeight / 2;
    p1.iw = kWidth / 2;
    p1.in = p0.out;
    p1.oh = kHeight / 4;
    p1.ow = kWidth / 4;
    p1.out_ch = p1.out_ld = kQuarter;
    p1.out = reinterpret_cast<__half*>(conv1.data);
    std::array<float, kQuarter> slopes{};
    for (int i = 0; i < kQuarter; ++i) slopes[i] = (1 + i % 4) / 8.0F;
    weights1.attach(p1, synthetic(1, 9, kOut, kQuarter, 23), kQuarter, slopes);

    pt.cin = pt.in_ld = kQuarter;
    pt.ih = pt.oh = kHeight / 4;
    pt.iw = pt.ow = kWidth / 4;
    pt.in = p1.out;
    pt.out_ch = pt.out_ld = 56;  // pas de Y réel, non écrit dans l’épilogue fusionné.
    pt.tiles = kHead / 32;
    weights_tail.attach(pt, synthetic(4, 4, kQuarter, kHead, 31), 32);

    f_end.height = f_end.window_height = kHeight;
    f_end.width = f_end.window_width = kWidth;
    f_end.input = rgb.data;
    f_end.x_last = flow.data;
    f_end.x_pitch = cu::kRifeCompactFlowPitch;
    f_end.image = image.data;

    glue = rn::pick_staged_glue(kScales);
    glue_bytes = rn::staged_glue_smem(kScales);
    next = rn::pick_for(kSums, rn::Kind::kHalf, kOut, kQuarter, kWarpRows);
    tail = rn::pick_finish(kSums, kQuarter, kWarpRows, true);
    if (!glue || !next || !tail || glue_bytes != 19824)
      throw std::runtime_error("lancement D1 / conv1 / finish indisponible");
  }

  void enqueue(bool joined) {
    const dim3 g0(ceildiv(p0.ow, rn::kStagedGlueWidth), ceildiv(p0.oh, rn::kWarps), 1);
    glue(g0, glue_bytes, stream.get, p0, g);
    check(cudaGetLastError(), "D1 étroit");
    if (!joined) return;
    const dim3 g1(ceildiv(p1.ow, rn::kTW), ceildiv(p1.oh, rn::kWarps * kWarpRows), 1);
    next(g1, rn::smem_bytes(kOut, kQuarter, 3, 2, kWarpRows), stream.get, p1);
    check(cudaGetLastError(), "conv1");
    const dim3 gt(ceildiv(pt.ow, rn::kTW), ceildiv(pt.oh, rn::kWarps * kWarpRows), 4);
    tail(gt, rn::smem_bytes(kQuarter, 32, 2, 1, kWarpRows), stream.get, pt, f_end);
    check(cudaGetLastError(), "tête et finish fusionnés");
  }

  void verify() {
    flow.poison();
    conv0.poison();
    conv1.poison();
    image.poison();
    check(cudaDeviceSynchronize(), "poison avant vérification");
    enqueue(true);
    check(cudaStreamSynchronize(stream.get), "vérification");
    signature("flow", flow);
    signature("conv0", conv0);
    signature("conv1", conv1);
    signature("image", image);
  }

  void time(bool joined) {
    Handle<cudaGraph_t, cudaGraphDestroy> graph;
    Handle<cudaGraphExec_t, cudaGraphExecDestroy> executable;
    Handle<cudaEvent_t, cudaEventDestroy> start, end;
    check(cudaEventCreate(&start.get), "événement départ");
    check(cudaEventCreate(&end.get), "événement arrivée");
    check(cudaStreamBeginCapture(stream.get, cudaStreamCaptureModeThreadLocal), "capture début");
    for (int i = 0; i < kBatch; ++i) enqueue(joined);
    check(cudaStreamEndCapture(stream.get, &graph.get), "capture fin");
    check(cudaGraphInstantiate(&executable.get, graph.get, 0), "instanciation du graphe");
    for (int i = 0; i < kWarm; ++i) check(cudaGraphLaunch(executable.get, stream.get), "chauffe");
    check(cudaStreamSynchronize(stream.get), "chauffe terminée");
    for (int i = 0; i < kSamples; ++i) {
      check(cudaEventRecord(start.get, stream.get), "chrono départ");
      check(cudaGraphLaunch(executable.get, stream.get), "rejeu mesuré");
      check(cudaEventRecord(end.get, stream.get), "chrono arrivée");
      check(cudaEventSynchronize(end.get), "attente du rejeu");
      float ms = 0;
      check(cudaEventElapsedTime(&ms, start.get, end.get), "lecture du chrono");
      std::cout << (joined ? "joined" : "glue") << ',' << i << ',' << std::fixed << std::setprecision(3)
                << ms * 1000.0 / kBatch << '\n';
    }
  }

  rn::GlueLaunch glue = nullptr;
  rn::Launch next = nullptr;
  rn::FinishLaunch tail = nullptr;
  int glue_bytes = 0;
  rn::Params p0, p1, pt;
  cu::FusedGlueParams g;
  cu::FusedFinishParams f_end;
  Handle<cudaStream_t, cudaStreamDestroy> stream;
  Buffer<Word> rgb, ea, eb, flow, conv0, conv1, image;
  std::array<Buffer<Word>, 4> ys;
  Weights weights0, weights1, weights_tail;
};

}  // namespace

int main(int argc, char** argv) try {
  const std::string_view mode = argc == 2 ? argv[1] : "";
  if (mode == "--plan") {
    std::cout << "1920x1088, glue 60x136, glue+conv1+finish, batch=" << kBatch << ", chauffe=" << kWarm
              << ", répétitions=" << kSamples << '\n';
    return EXIT_SUCCESS;
  }
  if (mode != "--verify" && mode != "--time") throw std::runtime_error("usage : A|B --plan|--verify|--time");
  cudaDeviceProp props{};
  check(cudaGetDeviceProperties(&props, 0), "lecture CUDA 0");
  if (props.major != 8 || props.minor != 9) throw std::runtime_error("SM89 requis");
  std::cerr << props.name << " SM" << props.major << props.minor << '\n';
  Bench bench;
  if (mode == "--verify") {
    bench.verify();
  } else {
    std::cout << "scope,sample,us_per_frame\n";
    bench.time(false);
    bench.time(true);
  }
  return EXIT_SUCCESS;
} catch (const std::exception& exc) {
  std::cerr << exc.what() << '\n';
  return EXIT_FAILURE;
}
