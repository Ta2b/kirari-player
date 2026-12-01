#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string_view>
#include <vector>

#include "span_vertical_reverse.cuh"

namespace sn = kirari::gpu::cuda::span_native;
using span_cta::Rows;
constexpr int C = 64, kWidth = 960, kHeight = 540;
constexpr int kThreads = sn::vertical::kWorkers<C>, kShared = sn::vertical::kShared<C>;
static_assert(kThreads == 128 && kShared == 29376);
static_assert(sn::vertical::kWidth == span_cta::kWidth && sn::vertical::kHeight == span_cta::kHeight);

void require(cudaError_t status) {
  if (status == cudaSuccess) return;
  std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
  std::exit(2);
}

template <class T> struct Device {
  T* ptr = nullptr;
  explicit Device(std::size_t count) { require(cudaMalloc(&ptr, count * sizeof(T))); }
  explicit Device(const std::vector<T>& host) : Device(host.size()) {
    require(cudaMemcpy(ptr, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
  }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  ~Device() { require(cudaFree(ptr)); }
};

template <class T> std::vector<T> read(std::istream& stream, std::size_t count) {
  std::vector<T> out(count);
  stream.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size() * sizeof(T)));
  if (!stream) { std::fputs("Données manquantes/tronquées\n", stderr); std::exit(3); }
  return out;
}

struct Layer {
  std::vector<std::uint16_t> w;
  std::vector<float> b;
  Device<std::uint32_t> packed;
  Device<float> bias;
  explicit Layer(std::istream& model)
      : w(read<std::uint16_t>(model, 9 * C * C)), b(read<float>(model, C)),
        packed(sn::vertical::pack<C>(w.data())), bias(b) {}
};

struct Pair {
  sn::Params c1, c2;
  Device<__half> in, middle, out;
  Pair(int width, int height, const std::vector<__half>& src, const Layer& a, const Layer& b)
      : in(src), middle(src.size()), out(src.size()) {
    c1.fw = c2.fw = width;
    c1.fh = c2.fh = height;
    c1.in[0] = in.ptr;
    c1.out = middle.ptr;
    c1.w = reinterpret_cast<const uint4*>(a.packed.ptr);
    c1.bias = a.bias.ptr;
    c2.in[0] = middle.ptr;
    c2.out = out.ptr;
    c2.w = reinterpret_cast<const uint4*>(b.packed.ptr);
    c2.bias = b.bias.ptr;
  }
};

template <bool Reverse> void launch(sn::Params p, Rows rows, cudaStream_t stream) {
  if (rows.begin == rows.end) return;
  p.y0 = rows.begin;
  p.y1 = rows.end;
  const auto grid = span_cta::grid(p.fw, rows);
  const dim3 blocks(grid.x, grid.y);
  if constexpr (Reverse)
    sn::vertical::convolution_reverse<C, false, true, true><<<blocks, kThreads, kShared, stream>>>(p);
  else
    sn::vertical::convolution<C, false, true, true><<<blocks, kThreads, kShared, stream>>>(p);
  require(cudaGetLastError());
}

void invoke(const Pair& p, int band, cudaStream_t stream, bool reverse, bool first_only = false) {
  bool first = true;
  span_cta::for_each_wave(p.c1.fh, band, [&](Rows c1, Rows c2) {
    if (first_only && !first) return;
    launch<false>(p.c1, c1, stream);
    if (reverse) launch<true>(p.c2, c2, stream);
    else launch<false>(p.c2, c2, stream);
    first = false;
  });
}

// Oracle indépendant : convolution spatiale directe FP32, sans Winograd ni packing CUDA.
std::vector<float> oracle(const std::vector<float>& input, int width, int height, const Layer& l) {
  std::vector<float> weight(l.w.size()), out(input.size());
  std::transform(l.w.begin(), l.w.end(), weight.begin(), [](auto v) { return __half2float(__ushort_as_half(v)); });
  for (int y = 0; y < height; ++y)
    for (int x = 0; x < width; ++x)
      for (int o = 0; o < C; ++o) {
        float sum = l.b[o];
        for (int dy = -1; dy <= 1; ++dy)
          for (int dx = -1; dx <= 1; ++dx) {
            if (y + dy < 0 || y + dy >= height || x + dx < 0 || x + dx >= width) continue;
            for (int c = 0; c < C; ++c)
              sum += input[((y + dy) * width + x + dx) * C + c] * weight[(o * 9 + (dy + 1) * 3 + dx + 1) * C + c];
          }
        out[(y * width + x) * C + o] = std::max(sum, 0.F);
      }
  return out;
}

bool check(const std::vector<std::uint16_t>& a, const std::vector<std::uint16_t>& b,
           const std::vector<float>& ref, int layer, int width, int height) {
  std::size_t mismatch = 0, nonfinite = 0;
  double error = 0., norm = 0.;
  for (std::size_t i = 0; i < a.size(); ++i) {
    mismatch += a[i] != b[i];
    nonfinite += (a[i] & 0x7c00) == 0x7c00 || (b[i] & 0x7c00) == 0x7c00;
    if (ref.empty()) continue;
    const double expected = ref[i], delta = __half2float(__ushort_as_half(a[i])) - expected;
    error += delta * delta;
    norm += expected * expected;
  }
  const double relative = ref.empty() ? -1. : std::sqrt(error / norm);
  std::printf("parite,C%d,%dx%d,mots=%zu,diff=%zu,nonfinis=%zu,rmse_relative=%.8g\n",
              layer, width, height, a.size(), mismatch, nonfinite, relative);
  return mismatch == 0 && nonfinite == 0 && (ref.empty() || (std::isfinite(relative) && relative <= .03));
}

bool parity(const Pair& p, cudaStream_t stream, int band, const std::vector<__half>& crop,
            const Layer& l1, const Layer& l2) {
  const std::size_t bytes = crop.size() * sizeof(__half);
  using Words = std::vector<std::uint16_t>;
  std::array<Words, 2> middle{Words(crop.size()), Words(crop.size())}, out = middle;
  for (int i = 0; i < 2; ++i) {
    require(cudaMemsetAsync(p.middle.ptr, 0xff, bytes, stream));
    require(cudaMemsetAsync(p.out.ptr, 0xff, bytes, stream));
    invoke(p, band, stream, i != 0);
    require(cudaStreamSynchronize(stream));
    require(cudaMemcpy(middle[i].data(), p.middle.ptr, bytes, cudaMemcpyDeviceToHost));
    require(cudaMemcpy(out[i].data(), p.out.ptr, bytes, cudaMemcpyDeviceToHost));
  }
  std::vector<float> r1, r2;
  if (p.c1.fw != kWidth) {
    std::vector<float> input(crop.size());
    std::transform(crop.begin(), crop.end(), input.begin(), [](__half v) { return __half2float(v); });
    r1 = oracle(input, p.c1.fw, p.c1.fh, l1);
    r2 = oracle(r1, p.c2.fw, p.c2.fh, l2);
  }
  const bool c1 = check(middle[0], middle[1], r1, 1, p.c1.fw, p.c1.fh);
  const bool c2 = check(out[0], out[1], r2, 2, p.c2.fw, p.c2.fh);
  return c1 && c2;
}

void benchmark(const Pair& p, int band, cudaStream_t stream) {
  constexpr std::string_view order = "ABBABAAB";
  cudaGraph_t graphs[2]{};
  cudaGraphExec_t execs[2]{};
  cudaEvent_t start{}, end{};
  require(cudaEventCreate(&start));
  require(cudaEventCreate(&end));
  for (int i = 0; i < 2; ++i) {
    require(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    invoke(p, band, stream, i != 0);
    require(cudaStreamEndCapture(stream, &graphs[i]));
    require(cudaGraphInstantiateWithFlags(&execs[i], graphs[i], 0));
  }
  for (std::size_t window = 0; window < order.size(); ++window) {
    const char arm = order[window];
    const auto graph = execs[arm == 'B'];
    for (int i = 0; i < 8; ++i) require(cudaGraphLaunch(graph, stream));
    require(cudaStreamSynchronize(stream));
    for (int i = 0; i < 24; ++i) {
      require(cudaEventRecord(start, stream));
      require(cudaGraphLaunch(graph, stream));
      require(cudaEventRecord(end, stream));
      require(cudaEventSynchronize(end));
      float ms = 0;
      require(cudaEventElapsedTime(&ms, start, end));
      std::printf("sample,block,%c,%zu,%d,%.9g\n", arm, window, i, ms);
    }
    std::fflush(stdout);
  }
  for (int i = 0; i < 2; ++i) {
    require(cudaGraphExecDestroy(execs[i]));
    require(cudaGraphDestroy(graphs[i]));
  }
  require(cudaEventDestroy(start));
  require(cudaEventDestroy(end));
}

int main(int argc, char** argv) {
  const std::string_view mode = argc == 4 ? argv[3] : "";
  if (argc != 4 || (mode != "--parity" && mode != "--odd-only" && mode != "--bench" &&
                    mode != "--profile-A" && mode != "--profile-B")) {
    std::fputs("Usage : bench poids activations --parity|--odd-only|--bench|--profile-A|--profile-B\n", stderr);
    return 64;
  }
  const bool profile = mode == "--profile-A" || mode == "--profile-B";
  std::ifstream model(argv[1], std::ios::binary), activations(argv[2], std::ios::binary);
  const Layer l1(model), l2(model);
  const auto activation = read<__half>(activations, kWidth * kHeight * C);
  if (model.peek() != EOF || activations.peek() != EOF) return 3;
  cudaStream_t stream{};
  require(cudaStreamCreate(&stream));
  for (const auto& [w, h, band, x0, y0] : {std::array{35, 17, 7, 7, 11}, std::array{kWidth, kHeight, 128, 0, 0}}) {
    if ((profile && w != kWidth) || (mode == "--odd-only" && w == kWidth)) continue;
    std::printf("abi=1,f16_nhwc,C=%d,cta=32x4x1,threads=%d,shared=%d,Params=%zu/%zu,shape=%dx%d,band=%d,crop=%d:%d\n",
                C, kThreads, kShared, sizeof(sn::Params), alignof(sn::Params), w, h, band, x0, y0);
    std::vector<__half> crop(static_cast<std::size_t>(w) * h * C);
    for (int y = 0; y < h; ++y)
      std::copy_n(activation.data() + ((y + y0) * kWidth + x0) * C, w * C, crop.data() + y * w * C);
    const Pair pair(w, h, crop, l1, l2);
    if (profile) {
      invoke(pair, band, stream, mode == "--profile-B", true);
      require(cudaStreamSynchronize(stream));
    } else {
      if (!parity(pair, stream, band, crop, l1, l2)) return 1;
      if (mode == "--bench" && w == kWidth) benchmark(pair, band, stream);
    }
  }
  require(cudaStreamDestroy(stream));
}
