#include <algorithm>
#include <array>
#include <iostream>
#include <string_view>

#include "fixture.h"
#include "gpu/cuda/backend/span_native_wino_vertical.cuh"

namespace {
namespace sn = kirari::gpu::cuda::span_native;
using namespace kirari::bake::span::c1;

void check(cudaError_t status) {
  require(status == cudaSuccess, cudaGetErrorString(status));
}

template <class T>
class Buffer {
 public:
  explicit Buffer(const std::vector<T>& host) {
    check(cudaMalloc(&data_, host.size() * sizeof(T)));
    check(cudaMemcpy(data_, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
  }
  ~Buffer() { (void)cudaFree(data_); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  T* data() const { return data_; }

 private:
  T* data_{};
};
}  // namespace

int main(int argc, char** argv) try {
  require(argc == 3 || argc == 4,
          "usage : replay_cuda FIXTURE --verify-pack | FIXTURE --local-authorized SORTIE");
  const auto f = fixture(argv[1]);
#ifdef SPAN_STEM
  const auto source = load<std::uint16_t>(fs::path(argv[1]) / "weight-cuda-source.f16", 64 * 9 * 16);
  require(sn::pack(source.data(), 64, 9, 16) == f.weights, "le paquet diffère de span_native::pack");
#else
  const auto source = load<std::uint16_t>(fs::path(argv[1]) / "weight-cuda-source.f16", 64 * 9 * 64);
  require(sn::vertical::pack<64>(source.data()) == f.weights, "le paquet diffère de vertical::pack<64>");
#endif
#ifdef SPAN_GATE
  const auto att = load<std::uint16_t>(fs::path(argv[1]) / "attention-source.f16", 64 * 64);
  require(sn::pack(att.data(), 64, 1, 64) == f.attention,
          "le paquet de la porte diffère de span_native::pack");
#endif
  if (argc == 3 && std::string_view(argv[2]) == "--verify-pack") {
    std::cout << "mots_poids_cuda_exacts=" << f.weights.size();
#ifdef SPAN_GATE
    std::cout << " mots_porte_cuda_exacts=" << f.attention.size();
#endif
    std::cout << '\n';
    return 0;
  }
  require(argc == 4 && std::string_view(argv[2]) == "--local-authorized" && !fs::exists(argv[3]),
          "mode explicite et nouvelle sortie requis");
  cudaDeviceProp properties{};
  check(cudaGetDeviceProperties(&properties, 0));
  constexpr std::array<unsigned char, 16> uuid{0x73, 0x4b, 0x8f, 0x77, 0x02, 0x47, 0xbd, 0x1e,
                                               0x82, 0xeb, 0x5a, 0x94, 0xbb, 0x03, 0x1e, 0x31};
  require(
      properties.major == 8 && properties.minor == 9 &&
          std::equal(uuid.begin(), uuid.end(), reinterpret_cast<const unsigned char*>(properties.uuid.bytes)),
      "RTX 4070 Ti du banc attendue");

  Buffer<std::uint16_t> stem(f.source), output(f.seed);
  Buffer<std::uint32_t> weights(f.weights), mask(f.mask);
  Buffer<float> bias(f.bias);
  const auto& p = f.params;
  sn::Params layer;
  layer.in[0] = reinterpret_cast<const __half*>(stem.data());
  layer.out = reinterpret_cast<__half*>(output.data());
  layer.w = reinterpret_cast<const uint4*>(weights.data());
  layer.bias = bias.data();
#ifdef SPAN_GATE
  Buffer<std::uint16_t> skip(f.skip);
  Buffer<std::uint32_t> attention(f.attention);
  Buffer<float> attention_bias(f.attention_bias);
  layer.skip = reinterpret_cast<const __half*>(skip.data());
  layer.w1 = reinterpret_cast<const uint4*>(attention.data());
  layer.b1 = attention_bias.data();
#endif
  layer.fw = static_cast<int>(p.width);
  layer.fh = static_cast<int>(p.height);
  layer.y0 = static_cast<int>(p.row_begin);
  layer.y1 = static_cast<int>(p.row_end);
  layer.mask = p.use_mask ? mask.data() : nullptr;
  // clang-format off
#ifdef SPAN_STEM
  const dim3 grid{(p.width + sn::kTW - 1) / sn::kTW, 1 + (p.row_end - 1 - p.row_begin) / sn::kTH};
  const auto shared = sn::smem_bytes(16, 64, 9);
  sn::conv_kernel<16, 64, 9, 1, sn::Src::kImage, sn::Mode::kPlain, false, sn::Acc::kF16>
      <<<grid, sn::kThreads, shared>>>(layer);
#else
  constexpr int tile_width = sn::vertical::kWidth, tile_height = sn::vertical::kHeight;
  const auto first = p.row_begin & ~static_cast<unsigned>(tile_height - 1);
  const dim3 grid{(p.width + tile_width - 1) / tile_width, 1 + (p.row_end - 1 - first) / tile_height};
  constexpr auto threads = sn::vertical::kWorkers<64>;
  constexpr auto shared = sn::vertical::kShared<64>;
#ifdef SPAN_GATE
  sn::vertical::convolution<64, true, true, true, false><<<grid, threads, shared>>>(layer);
#elif defined(SPAN_CAPTURE_ARCHIVE)
  sn::vertical::convolution<64, false, true, true, false><<<grid, threads, shared>>>(layer);
#else
  sn::vertical::convolution<64, false, true><<<grid, threads, shared>>>(layer);
#endif
#endif
  // clang-format on
  check(cudaGetLastError());
  auto result = f.seed;
  const auto bytes = result.size() * sizeof(result[0]);
  check(cudaMemcpy(result.data(), output.data(), bytes, cudaMemcpyDeviceToHost));
  save(argv[3], result.data(), bytes);
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
