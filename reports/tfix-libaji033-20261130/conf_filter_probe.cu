// Banc de correction isolé (pas le noyau produit complet). Entrée/sortie : [appui][6][H][W].
#include "conf_filter_tile.cuh"

#include <cstddef>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace kr = kirari::tfix_research;

namespace {

__global__ void __launch_bounds__(kr::kThreads) probe(const __half* in, float* out, int h, int w) {
  __shared__ kr::FilterTile tile;
  const int lx = static_cast<int>(threadIdx.x);
  const int ly = static_cast<int>(threadIdx.y);
  const int tid = ly * kr::kSize + lx;
  const int x0 = static_cast<int>(blockIdx.x) * kr::kSize;
  const int y0 = static_cast<int>(blockIdx.y) * kr::kSize;
  const int support = static_cast<int>(blockIdx.z);
  const auto plane = static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
  for (int pos = tid; pos < kr::kSide * kr::kSide; pos += kr::kThreads) {
    const int row = pos / kr::kSide;
    const int col = pos % kr::kSide;
    const int y = 2 * y0 - 2 + row;
    const int x = 2 * x0 - 2 + col;
    const bool inside = y >= 0 && x >= 0 && y < h && x < w;
#pragma unroll
    for (int ch = 0; ch < kr::kChannels; ++ch) {
      tile.full[ch][row][col] = inside
          ? in[(static_cast<std::size_t>(support * kr::kChannels + ch) * plane) +
               static_cast<std::size_t>(y) * static_cast<std::size_t>(w) + static_cast<std::size_t>(x)]
          : __float2half_rn(0.0F);
    }
  }
  __syncthreads();
  kr::filter_horizontal(tile, tid, kr::kThreads);
  __syncthreads();
  const int x = x0 + lx, y = y0 + ly;
  const int oh = h / 2, ow = w / 2;
  if (x >= ow || y >= oh) return;  // aucune sortie anticipée avant les barrières
  float down[kr::kChannels];
  kr::filter_vertical(tile, lx, ly, down);
  const auto lower_plane = static_cast<std::size_t>(oh) * static_cast<std::size_t>(ow);
#pragma unroll
  for (int ch = 0; ch < kr::kChannels; ++ch) {
    out[static_cast<std::size_t>(support * kr::kChannels + ch) * lower_plane +
        static_cast<std::size_t>(y) * static_cast<std::size_t>(ow) + static_cast<std::size_t>(x)] = down[ch];
  }
}

void checked(cudaError_t rc, const char* what) {
  if (rc != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(rc));
}

template<class T>
class Device {
 public:
  explicit Device(std::size_t count) {
    checked(cudaMalloc(reinterpret_cast<void**>(&data_), count * sizeof(T)), "cudaMalloc");
  }
  ~Device() { cudaFree(data_); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  T* get() const { return data_; }
 private:
  T* data_ = nullptr;
};

bool valid(int support, int h, int w) {
  return support >= 1 && support <= 6 && h >= 16 && w >= 16 && h <= 16384 && w <= 16384 &&
         h % 2 == 0 && w % 2 == 0;
}

}  // namespace

int main(int argc, char** argv) try {
  if (argc != 6) throw std::runtime_error("usage: conf-filter-probe supports height width input.f16 output.f32");
  const int support = std::stoi(argv[1]), h = std::stoi(argv[2]), w = std::stoi(argv[3]);
  if (!valid(support, h, w)) throw std::runtime_error("forme hors domaine");
  const auto n = static_cast<std::size_t>(support * kr::kChannels) * static_cast<std::size_t>(h) *
                 static_cast<std::size_t>(w);
  std::vector<__half> input(n);
  std::vector<float> output(n / 4);
  std::ifstream source(argv[4], std::ios::binary | std::ios::ate);
  if (!source || source.tellg() != static_cast<std::streamoff>(n * sizeof(__half)))
    throw std::runtime_error("taille source inattendue");
  source.seekg(0);
  if (!source.read(reinterpret_cast<char*>(input.data()), static_cast<std::streamsize>(n * sizeof(__half))))
    throw std::runtime_error("lecture source incomplète");
  Device<__half> device_in(n);
  Device<float> device_out(n / 4);
  checked(cudaMemcpy(device_in.get(), input.data(), n * sizeof(__half), cudaMemcpyHostToDevice), "H2D");
  const auto gx = static_cast<unsigned>((w / 2 + kr::kSize - 1) / kr::kSize);
  const auto gy = static_cast<unsigned>((h / 2 + kr::kSize - 1) / kr::kSize);
  probe<<<dim3(gx, gy, static_cast<unsigned>(support)), dim3(kr::kSize, kr::kSize)>>>(device_in.get(),
                                                                                     device_out.get(), h, w);
  checked(cudaGetLastError(), "launch");
  checked(cudaDeviceSynchronize(), "synchronize");
  checked(cudaMemcpy(output.data(), device_out.get(), output.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H");
  std::ofstream dst(argv[5], std::ios::binary | std::ios::trunc);
  if (!dst.write(reinterpret_cast<const char*>(output.data()), static_cast<std::streamsize>(output.size() * sizeof(float))))
    throw std::runtime_error("écriture sortie incomplète");
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
