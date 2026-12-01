#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

#include "vertical_rows.cuh"

namespace sn = kirari::gpu::cuda::span_native;
constexpr int C = 64, src_w = 960, src_h = 540;
constexpr int kThreads = sn::vertical::kWorkers<C>;
constexpr int kShared = sn::vertical::kShared<C>;
static_assert(kShared == 29376 && kThreads == 128);

void require(cudaError_t status) {
  if (status == cudaSuccess) return;
  std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
  std::exit(2);
}
template <class T> T* device_buffer(std::size_t count) {
  T* data = nullptr;
  require(cudaMalloc(&data, count * sizeof(T)));
  return data;
}
template <class T> T* upload(const std::vector<T>& host) {
  auto* data = device_buffer<T>(host.size());
  require(cudaMemcpy(data, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
  return data;
}
template <class T> void read_exact(std::istream& input, std::vector<T>& data) {
  input.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(T)));
  if (!input) { std::fprintf(stderr, "données tronquées\n"); std::exit(3); }
}

// 960x540 produit la voie dense Ada, Flat=true, L1Input=true. Les crops exercent le même noyau.
void invoke(sn::Params p, cudaStream_t stream, int band, int kind) {
  for (int row = 0; row < p.fh; row += band) {
    p.y0 = row;
    p.y1 = std::min(p.fh, row + band);
    const int first = row & ~(sn::vertical::kHeight - 1);
    const dim3 grid((p.fw + sn::kTW - 1) / sn::kTW,
                    (p.y1 - first + sn::vertical::kHeight - 1) / sn::vertical::kHeight);
    if (kind == 0)
      sn::vertical::convolution<C, false, true, true><<<grid, kThreads, kShared, stream>>>(p);
    else
      sn::vertical::convolution_rows<C, false, true, true><<<grid, kThreads, kShared, stream>>>(p);
    require(cudaGetLastError());
  }
}

bool parity(sn::Params p, cudaStream_t stream, int band, int layer, std::size_t count) {
  std::vector<std::uint16_t> a(count), b(count);
  for (int kind : {0, 1}) {
    require(cudaMemsetAsync(p.out, 0xff, count * sizeof(__half), stream));
    invoke(p, stream, band, kind);
    require(cudaStreamSynchronize(stream));
    require(cudaMemcpy((kind == 0 ? a : b).data(), p.out, count * sizeof(__half), cudaMemcpyDeviceToHost));
  }
  std::size_t mismatch = 0, nonfinite_a = 0, nonfinite_b = 0;
  for (std::size_t i = 0; i < count; ++i) {
    mismatch += a[i] != b[i];
    nonfinite_a += (a[i] & 0x7c00) == 0x7c00;
    nonfinite_b += (b[i] & 0x7c00) == 0x7c00;
  }
  std::printf("parite,%d,%d,%d,%d,%zu,%zu,%zu,%zu\n", layer, p.fw, p.fh, band,
              count, mismatch, nonfinite_a, nonfinite_b);
  std::fflush(stdout);
  return mismatch == 0 && nonfinite_a == 0 && nonfinite_b == 0;
}

void benchmark(sn::Params p, cudaStream_t stream, int band, int layer, bool pair, sn::Params next = {}) {
  constexpr int reps = 12, rounds = 5;
  cudaGraph_t graphs[2]{};
  cudaGraphExec_t execs[2]{};
  cudaEvent_t start{}, end{};
  require(cudaEventCreate(&start));
  require(cudaEventCreate(&end));
  for (int i : {0,1}) {
    require(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    for (int repetition = 0; repetition < reps; ++repetition) {
      invoke(p, stream, band, i);
      if (pair) invoke(next, stream, band, i);
    }
    require(cudaStreamEndCapture(stream, &graphs[i]));
    require(cudaGraphInstantiateWithFlags(&execs[i], graphs[i], 0));
    require(cudaGraphLaunch(execs[i], stream));
    require(cudaStreamSynchronize(stream));
  }
  for (int round = 0; round < rounds; ++round) {
    int position = 0;
    for (int kind : {0,1,1,0}) {
      require(cudaEventRecord(start, stream));
      require(cudaGraphLaunch(execs[kind], stream));
      require(cudaEventRecord(end, stream));
      require(cudaEventSynchronize(end));
      float duration = 0;
      require(cudaEventElapsedTime(&duration, start, end));
      std::printf("temps,%d,%d,%d,%d,%.4f\n", layer, round, position++, kind, duration * 1000.F / reps);
      std::fflush(stdout);
    }
  }
  for (int i : {0,1}) {
    require(cudaGraphExecDestroy(execs[i]));
    require(cudaGraphDestroy(graphs[i]));
  }
  require(cudaEventDestroy(start));
  require(cudaEventDestroy(end));
}

int main(int argc, char** argv) {
  if (argc != 3 && argc != 4) return 3;
  const bool parity_only = argc == 4 && std::strcmp(argv[3], "--parity-only") == 0;
  if (argc == 4 && !parity_only) return 3;
  std::ifstream model(argv[1], std::ios::binary), activations(argv[2], std::ios::binary);
  std::array<std::uint32_t*, 2> weights{};
  std::array<float*, 2> bias{};
  for (int k : {0,1}) {
    std::vector<std::uint16_t> w(9 * C * C);
    std::vector<float> b(C);
    read_exact(model, w);
    read_exact(model, b);
    weights[k] = upload(sn::vertical::pack<C>(w.data()));
    bias[k] = upload(b);
  }
  std::vector<__half> activation(static_cast<std::size_t>(src_w) * src_h * C);
  read_exact(activations, activation);
  cudaStream_t stream{};
  require(cudaStreamCreate(&stream));
  for (const auto& [width,height,band] : {std::array{31,17,3}, std::array{913,145,31}, std::array{src_w,src_h,128}}) {
    const std::size_t count = static_cast<std::size_t>(width) * height * C;
    std::vector<__half> crop(count);
    for (int y = 0; y < height; ++y)
      std::copy_n(activation.data() + static_cast<std::size_t>(y)*src_w*C, width*C,
                  crop.data() + static_cast<std::size_t>(y)*width*C);
    auto* in = upload(crop);
    auto* middle = device_buffer<__half>(count);
    auto* out = device_buffer<__half>(count);
    sn::Params p, next;
    p.fw = next.fw = width;
    p.fh = next.fh = height;
    p.in[0] = in;
    p.out = middle;
    p.w = reinterpret_cast<const uint4*>(weights[0]);
    p.bias = bias[0];
    next.in[0] = middle;
    next.out = out;
    next.w = reinterpret_cast<const uint4*>(weights[1]);
    next.bias = bias[1];
    if (!parity(p, stream, band, 1, count)) return 1;
    // L'entrée de la seconde couche est identique au bit près pour les deux noyaux.
    if (!parity(next, stream, band, 2, count)) return 1;
    if (!parity_only && width == src_w) {
      benchmark(p, stream, band, 1, false);
      benchmark(next, stream, band, 2, false);
      benchmark(p, stream, band, 3, true, next);
    }
    require(cudaFree(in));
    require(cudaFree(middle));
    require(cudaFree(out));
  }
  for (int k : {0,1}) { require(cudaFree(weights[k])); require(cudaFree(bias[k])); }
  require(cudaStreamDestroy(stream));
  return 0;
}
