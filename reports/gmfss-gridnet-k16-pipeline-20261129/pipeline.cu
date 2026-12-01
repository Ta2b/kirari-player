#include <cuda_runtime.h>
#include "gpu/cuda/backend/rife_native_kernels.cuh"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace rn = kirari::gpu::cuda::rife_native;
using G = rn::Geometry<3, 1, 1>;
constexpr int kSlice = G::kIR * G::kIC * (16 + 8); // eléments half
constexpr int kShared = 2 * kSlice * sizeof(__half);
static_assert(kShared == 19584);
static_assert(kShared >= rn::smem_bytes(16, 64, 3, 1, 1));

// À SM89 uniquement dans ce banc. L'ordre K/tap, les pentes, le biais,
// la disposition et l'arrondi sont les mêmes. Seule l'anticipation change.
__device__ __forceinline__ void commit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}
__device__ __forceinline__ void wait() {
  asm volatile("cp.async.wait_group 0;" ::: "memory");
}

__global__ void __launch_bounds__(rn::kThreads, 2) head1_pipeline(rn::Params p) {
  constexpr auto A = rn::Acc::kF16;
  extern __shared__ __align__(16) unsigned char raw[];
  auto* s = reinterpret_cast<__half*>(raw);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int y = blockIdx.y * rn::kWarps, x = blockIdx.x * rn::kTW;
  rn::Frag<A> acc[2][8];
#pragma unroll
  for (int f = 0; f < 2; ++f)
#pragma unroll
    for (int n = 0; n < 8; ++n) acc[f][n].clear();

  rn::load_nhwc<16, 1, G::kIR, G::kIC>(s, p, 0, y - 1, x - 1);
  commit();
#pragma unroll 1
  for (int q = 0; q < 8; ++q) {
    auto* current = s + (q & 1) * kSlice;
    auto* next = s + ((q + 1) & 1) * kSlice;
    wait();
    // Toutes les copies sont visibles et la tranche q-1 n'est plus lue
    // par aucun warp : on peut la réutiliser pour q+1.
    __syncthreads();
    if (q + 1 < 8) {
      rn::load_nhwc<16, 1, G::kIR, G::kIC>(next, p, (q + 1) * 16, y - 1, x - 1);
      commit();
    }
    // PReLU strictement stock, calculé sur le tampon courant seulement.
    rn::prelu_tile<16, G::kIR * G::kIC>(current, p.in_slope);
    __syncthreads();
    rn::accumulate<16, 64, 3, 1, 1, A, false>(acc, current, p.w, q, 8, 0, 9, warp, lane);
  }
  __syncthreads(); // aucun lecteur; toutes les copies ont été attendues
  rn::stage<64, 1, A>(acc, s, p.bias, warp, lane);
  __syncthreads();
  rn::store<64, 1, rn::Out::kNhwc>(s, p, y, x, 0, 0);
}

void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
template <class T> std::vector<T> read(std::size_t n) {
  std::vector<T> a(n);
  if (!std::cin.read(reinterpret_cast<char*>(a.data()), n * sizeof(T)))
    throw std::runtime_error("flux oracle tronqué");
  return a;
}
template <class T> struct Device {
  T* p{}; std::size_t n;
  explicit Device(std::size_t count) : n(count) { ck(cudaMalloc(&p, n * sizeof(T))); }
  ~Device() { cudaFree(p); }
  void put(const std::vector<T>& v) {
    if (v.size() != n) throw std::runtime_error("taille oracle");
    ck(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice));
  }
  std::vector<T> get() const {
    std::vector<T> a(n);
    ck(cudaMemcpy(a.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return a;
  }
};

template<int KC> void stock(rn::Params p, cudaStream_t stream) {
  const dim3 g((p.ow + 31) / 32, (p.oh + 3) / 4, 1);
  rn::conv_kernel<KC, 64, 3, 1, 1, rn::In::kNhwc, rn::Out::kNhwc, rn::Acc::kF16>
      <<<g, rn::kThreads, rn::smem_bytes(KC, 64, 3, 1, 1), stream>>>(p);
  ck(cudaGetLastError());
}
void candidate(rn::Params p, cudaStream_t stream) {
  head1_pipeline<<<dim3((p.ow + 31) / 32, (p.oh + 3) / 4, 1), rn::kThreads, kShared, stream>>>(p);
  ck(cudaGetLastError());
}

void parity(const std::vector<__half>& a, const std::vector<__half>& b,
            const std::vector<__half>& cpu, std::string_view name) {
  if (a.size() != b.size() || a.size() != cpu.size()) throw std::runtime_error("taille sortie");
  if (std::memcmp(a.data(), b.data(), a.size() * sizeof(__half)) != 0)
    throw std::runtime_error("différence bit à bit");
  double err = 0, energy = 0, maxerr = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double x = __half2float(a[i]), y = __half2float(cpu[i]);
    if (!std::isfinite(x) || !std::isfinite(y)) throw std::runtime_error("non fini");
    err += (x - y) * (x - y); energy += y * y; maxerr = std::max(maxerr, std::abs(x - y));
  }
  const double rmse = std::sqrt(err / std::max(energy, 1e-20));
  std::cout << name << " n=" << a.size() << " bit_exact=1 rel_rmse_CPU=" << rmse << " max_abs=" << maxerr << '\n';
  if (rmse > 0.03) throw std::runtime_error("oracle CPU >3% erreur relative");
}

int main(int argc, char** argv) try {
  const bool bench = argc == 2 && std::string_view(argv[1]) == "--bench";
  if (argc > 2 || (argc == 2 && !bench)) throw std::runtime_error("usage: runner [--bench] < oracle");
  const auto dims = read<int>(2); const int h = dims[0], w = dims[1];
  if (!((h == 576 && w == 960) || (h == 13 && w == 19))) throw std::runtime_error("forme non prévue");
  const auto slopes = read<float>(2);
  if (!(slopes[0] > 0.F && slopes[0] != 1.F && slopes[1] > 0.F)) throw std::runtime_error("pentes inattendues");
  const std::size_t pixels = std::size_t(h) * w;
  Device<std::uint32_t> weights1(64 * 128 * 9 / 2), weights2(64 * 64 * 9 / 2);
  Device<float> bias1(64), bias2(64), slope(64);
  Device<__half> input(pixels * 128), a(pixels * 64), b(pixels * 64), ac(pixels * 64), bc(pixels * 64);
  weights1.put(read<std::uint32_t>(weights1.n)); bias1.put(read<float>(64));
  weights2.put(read<std::uint32_t>(weights2.n)); bias2.put(read<float>(64));
  slope.put(std::vector<float>(64, slopes[1])); input.put(read<__half>(input.n));
  const auto cpu1 = read<__half>(a.n), cpu2 = read<__half>(a.n);
  if (std::cin.peek() != EOF) throw std::runtime_error("flux oracle excédentaire");
  rn::Params first{.in=input.p, .in_ld=128, .ih=h, .iw=w, .out=a.p, .out_ld=64,
    .out_ch=64, .oh=h, .ow=w, .w=reinterpret_cast<const uint4*>(weights1.p),
    .bias=bias1.p, .slope=slope.p, .cin=128, .in_slope=slopes[0]};
  rn::Params second{.in=a.p, .in_ld=64, .ih=h, .iw=w, .out=ac.p, .out_ld=64,
    .out_ch=64, .oh=h, .ow=w, .w=reinterpret_cast<const uint4*>(weights2.p), .bias=bias2.p, .cin=64};
  cudaStream_t stream{}; ck(cudaStreamCreate(&stream));
  const auto run = [&](bool cand, bool block) {
    first.out = cand ? b.p : a.p;
    if (cand) candidate(first, stream); else stock<16>(first, stream);
    if (block) {
      second.in = first.out; second.out = cand ? bc.p : ac.p;
      stock<32>(second, stream); // forme enregistrée head1.3, consommateur inchangé
    }
  };
  for (auto* dst : {a.p, b.p, ac.p, bc.p}) ck(cudaMemsetAsync(dst, 0xff, a.n*sizeof(__half), stream));
  run(false, true); run(true, true); ck(cudaStreamSynchronize(stream));
  parity(a.get(), b.get(), cpu1, "head1.1"); parity(ac.get(), bc.get(), cpu2, "head1 bloc");
  if (bench) {
    cudaEvent_t start{}, end{}; ck(cudaEventCreate(&start)); ck(cudaEventCreate(&end));
    for (bool block : {false, true}) {
      for (int n=0; n<100; ++n) run((n&1)!=0, block);
      ck(cudaStreamSynchronize(stream));
      const bool order[]{false,true,true,false,true,false,false,true};
      for (int window=0; window<8; ++window) {
        const bool cand=order[window];
        for (int n=0; n<8; ++n) run(cand, block);
        ck(cudaStreamSynchronize(stream));
        std::vector<float> values;
        for (int n=0; n<24; ++n) {
          ck(cudaEventRecord(start, stream)); run(cand, block); ck(cudaEventRecord(end, stream));
          ck(cudaEventSynchronize(end)); float ms=0; ck(cudaEventElapsedTime(&ms,start,end)); values.push_back(ms);
          std::cout << "sample," << (block?"block":"layer") << ',' << (cand?'B':'A') << ',' << window << ',' << n << ',' << ms << '\n';
        }
        std::sort(values.begin(),values.end());
        std::cout << "window," << (block?"block":"layer") << ',' << (cand?'B':'A') << ',' << window
                  << ",p50=" << (values[11]+values[12])/2 << ",p95=" << values[22] << ",p99=" << values.back() << '\n';
      }
    }
    ck(cudaEventDestroy(start)); ck(cudaEventDestroy(end));
  }
  ck(cudaStreamDestroy(stream)); return 0;
} catch(const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
