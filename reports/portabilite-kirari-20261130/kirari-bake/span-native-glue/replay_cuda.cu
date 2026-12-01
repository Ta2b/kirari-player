// Exécute directement le noyau CUDA capturé, avec les mêmes vues que la sonde Slang.
#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "gate_cat_abi.h"
#include "gpu/cuda/backend/span_native_wino_vertical.cuh"

namespace {
namespace fs = std::filesystem;
namespace sn = kirari::gpu::cuda::span_native;
using namespace kirari::bake::span;
constexpr int channels = 64;

void require(bool ok, std::string_view message) {
  if (!ok) throw std::runtime_error(std::string(message));
}

void check(cudaError_t status) {
  require(status == cudaSuccess, cudaGetErrorString(status));
}

template <class T>
std::vector<T> load(const fs::path& path, std::uint64_t entries) {
  const auto bytes = entries * sizeof(T);
  require(fs::file_size(path) == bytes, path.string() + " : taille incorrecte");
  std::vector<T> data(entries);
  std::ifstream input(path, std::ios::binary);
  require(static_cast<bool>(
              input.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(bytes))),
          path.string() + " : lecture incomplète");
  return data;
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

// La fixture Slang a [tap][CI][CO] ; l'empaqueteur CUDA prend [CO][tap][CI].
std::vector<std::uint32_t> repack(const std::uint16_t* source, int taps) {
  const auto w = static_cast<std::size_t>(channels);
  std::vector<std::uint16_t> unpacked(static_cast<std::size_t>(taps) * w * w);
  for (std::size_t co = 0; co < w; ++co)
    for (std::size_t tap = 0; tap < static_cast<std::size_t>(taps); ++tap)
      for (std::size_t ci = 0; ci < w; ++ci)
        unpacked[(co * static_cast<std::size_t>(taps) + tap) * w + ci] = source[(tap * w + ci) * w + co];
  return sn::pack(unpacked.data(), channels, taps, channels);
}
}  // namespace

int main(int argc, char** argv) try {
  require(argc == 3 || argc == 4,
          "usage : replay_cuda FIXTURE --verify-fixture | replay_cuda FIXTURE --local-authorized SORTIE");
  const fs::path folder(argv[1]);
  const auto p = load<GateCatParams>(folder / "params.bin", 1).front();
  const auto span = ranges(p);
  require(span.has_value(), "géométrie ou bande invalide");
  const auto words = span->image_elements;
  const auto c2 = load<__half>(folder / "c2.f16", words);
  const auto skip = load<__half>(folder / "skip.f16", words);
  auto stem = load<__half>(folder / "stem.f16", words);
  const auto first = load<__half>(folder / "first_gate.f16", words);
  const auto relu = load<__half>(folder / "last_relu.f16", words);
  const auto mask = load<std::uint32_t>(folder / "mask.u32", span->mask_words);
  const auto weights = load<std::uint16_t>(folder / "weights.f16", kWeightElements);
  const auto biases = load<float>(folder / "bias.f32", kBiasElements);
  constexpr std::size_t square = channels * channels;
  const auto packed_c3 = repack(weights.data(), 12);
  const auto packed_gate = repack(weights.data() + 12 * square, 1);
  const auto packed_cat = repack(weights.data() + 13 * square, 4);
  require(
      packed_c3.size() == 6 * square && packed_gate.size() == square / 2 && packed_cat.size() == 2 * square,
      "tailles compactes CUDA inattendues");
  if (argc == 3 && std::string_view(argv[2]) == "--verify-fixture") {
    std::cout << "mots=" << words << " poids_c3/gate/cat=" << packed_c3.size() << '/' << packed_gate.size()
              << '/' << packed_cat.size() << '\n';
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

  Buffer<__half> x(c2), residual(skip), s0(stem), k1(first), t1(relu);
  Buffer<std::uint32_t> wc3(packed_c3), wg(packed_gate), wcat(packed_cat), tile_mask(mask);
  Buffer<float> bias(biases);
  sn::Params gate;
  gate.in[0] = x.data();
  gate.skip = residual.data();
  gate.w = reinterpret_cast<const uint4*>(wc3.data());
  gate.w1 = reinterpret_cast<const uint4*>(wg.data());
  gate.bias = bias.data();
  gate.b1 = bias.data() + channels;
  gate.fh = static_cast<int>(p.height);
  gate.fw = static_cast<int>(p.width);
  gate.y0 = static_cast<int>(p.row_begin);
  gate.y1 = static_cast<int>(p.row_end == 0 ? p.height : p.row_end);
  gate.mask = p.use_mask ? tile_mask.data() : nullptr;

  sn::Params cat;
  cat.in[0] = s0.data();
  cat.in[2] = k1.data();
  cat.in[3] = t1.data();
  cat.out = s0.data();
  cat.w = reinterpret_cast<const uint4*>(wcat.data());
  cat.bias = bias.data() + 2 * channels;
  cat.fh = gate.fh;
  cat.fw = gate.fw;
  cat.y0 = gate.y0;
  cat.y1 = gate.y1;

  const int first_row = gate.y0 & ~(sn::vertical::kHeight - 1);
  const dim3 grid{(p.width + sn::vertical::kWidth - 1) / sn::vertical::kWidth,
                  static_cast<unsigned>(1 + (gate.y1 - 1 - first_row) / sn::vertical::kHeight)};
  constexpr auto threads = sn::vertical::kWorkers<channels>;
  constexpr auto shared = sn::vertical::kShared<channels>;
  // clang-format off
  sn::vertical::gate_cat<channels><<<grid, threads, shared>>>(gate, cat);
  // clang-format on
  check(cudaGetLastError());
  check(cudaMemcpy(stem.data(), s0.data(), stem.size() * sizeof(__half), cudaMemcpyDeviceToHost));
  std::ofstream out(argv[3], std::ios::binary);
  require(static_cast<bool>(out.write(reinterpret_cast<const char*>(stem.data()),
                                      static_cast<std::streamsize>(stem.size() * sizeof(__half)))),
          "écriture du résultat incomplète");
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
