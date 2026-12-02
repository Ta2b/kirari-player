// Le contrôle du Winograd (wino_check.h) : la convolution directe et le Winograd sur les mêmes données, et
// la référence en double sur l'hôte.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

#include "gpu/nvidia/kernels/conv/plan.h"
#include "gpu/nvidia/kernels/conv/wino.cuh"
#include "gpu/nvidia/kernels/conv/wino_check.h"

namespace kirari::gpu::cuda::rife_native {
namespace {

constexpr int kC = wino::kC;

// Une allocation de l'appareil, libérée en sortie.
struct Device {
  void* p = nullptr;
  ~Device() { cudaFree(p); }
  template <class T>
  cudaError_t put(const std::vector<T>& host) {
    const std::size_t bytes = host.size() * sizeof(T);
    const cudaError_t e = cudaMalloc(&p, bytes);
    return e != cudaSuccess ? e : cudaMemcpy(p, host.data(), bytes, cudaMemcpyHostToDevice);
  }
};

// La convolution en double : PReLU de l'entrée (arrondi FP16 comme la tuile), biais, arrondi FP16, LeakyRelu.
std::vector<double> reference(const std::vector<__half>& in, const Dense& d, const std::vector<float>& slope,
                              int h, int w, float in_slope) {
  std::vector<double> x(in.size());
  for (std::size_t i = 0; i < in.size(); ++i) {
    const float v = __half2float(in[i]);
    x[i] = __half2float(__float2half_rn(v < 0.F ? v * in_slope : v));
  }
  std::vector<double> out(static_cast<std::size_t>(h) * w * kC);
  for (int y = 0; y < h; ++y)
    for (int xx = 0; xx < w; ++xx)
      for (int o = 0; o < kC; ++o) {
        double sum = 0.0;
        for (int tap = 0; tap < 9; ++tap) {
          const int sy = y + tap / 3 - 1, sx = xx + tap % 3 - 1;
          if (sy < 0 || sy >= h || sx < 0 || sx >= w) continue;
          const double* px = &x[(static_cast<std::size_t>(sy) * w + sx) * kC];
          const __half* wt = &d.w[(static_cast<std::size_t>(o) * 9 + tap) * kC];
          for (int c = 0; c < kC; ++c) sum += px[c] * __half2float(wt[c]);
        }
        const double v = __half2float(__float2half_rn(static_cast<float>(sum + d.bias[o])));
        out[(static_cast<std::size_t>(y) * w + xx) * kC + o] = v < 0.0 ? v * slope[o] : v;
      }
  return out;
}

}  // namespace

std::optional<WinoGap> wino_gap(int h, int w, int rows, float in_slope, unsigned seed, std::string& error) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> unit(-1.F, 1.F);
  std::vector<__half> in(static_cast<std::size_t>(h) * w * kC);
  for (auto& v : in) v = __float2half_rn(unit(rng));
  Dense d;
  d.cout = kC;
  d.cin = kC;
  d.w.resize(static_cast<std::size_t>(kC) * 9 * kC);
  for (auto& v : d.w) v = __float2half_rn(unit(rng) / 12.F);  // ≈ 1/√576 : des sorties de l'ordre de l'unité
  std::vector<float> slope(kC);
  for (int o = 0; o < kC; ++o) d.bias.push_back(0.2F * unit(rng)), slope[static_cast<std::size_t>(o)] = 0.1F;

  Device din, dout_direct, dout_wino, dw_direct, dw_wino, dbias, dslope;
  const std::vector<__half> zeros(in.size(), __float2half_rn(0.F));
  cudaError_t e = din.put(in);
  if (e == cudaSuccess) e = dout_direct.put(zeros);
  if (e == cudaSuccess) e = dout_wino.put(zeros);
  if (e == cudaSuccess) e = dw_direct.put(packed_weights(d, kC));
  if (e == cudaSuccess) e = dw_wino.put(packed_weights(wino_dense(d), kC));
  if (e == cudaSuccess) e = dbias.put(d.bias);
  if (e == cudaSuccess) e = dslope.put(slope);
  Params p;
  p.in = static_cast<const __half*>(din.p);
  p.in_ld = p.out_ld = p.out_ch = p.cin = kC;
  p.ih = p.oh = h;
  p.iw = p.ow = w;
  p.bias = static_cast<const float*>(dbias.p);
  p.slope = static_cast<const float*>(dslope.p);
  p.in_slope = in_slope;
  const dim3 grid((w + kTW - 1) / kTW, (h + kWarps * rows - 1) / (kWarps * rows), 1);
  if (e == cudaSuccess) {
    p.out = static_cast<__half*>(dout_direct.p);
    p.w = static_cast<const uint4*>(dw_direct.p);
    pick_for(RifeNativeSums::kF16, Kind::kSame, kC, kC, rows)(grid, smem_bytes(kC, kC, 3, 1, rows), nullptr,
                                                              p);
    p.out = static_cast<__half*>(dout_wino.p);
    p.w = static_cast<const uint4*>(dw_wino.p);
    const auto smem = static_cast<std::size_t>(wino::smem_bytes(rows));
    if (rows == 1)
      wino::wino_kernel<1><<<grid, kThreads, smem>>>(p);
    else
      wino::wino_kernel<2><<<grid, kThreads, smem>>>(p);
    e = cudaGetLastError();
  }
  if (e == cudaSuccess) e = cudaDeviceSynchronize();
  std::vector<__half> direct(in.size()), wino(in.size());
  if (e == cudaSuccess) e = cudaMemcpy(direct.data(), dout_direct.p, in.size() * 2, cudaMemcpyDeviceToHost);
  if (e == cudaSuccess) e = cudaMemcpy(wino.data(), dout_wino.p, in.size() * 2, cudaMemcpyDeviceToHost);
  if (e != cudaSuccess) {
    error = cudaGetErrorString(e);
    return std::nullopt;
  }
  const std::vector<double> want = reference(in, d, slope, h, w, in_slope);
  WinoGap gap;
  double energy = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double a = __half2float(direct[i]) - want[i], b = __half2float(wino[i]) - want[i];
    energy += want[i] * want[i];
    gap.direct_nmse += a * a;
    gap.wino_nmse += b * b;
    gap.wino_worst = std::isfinite(b) ? std::max(gap.wino_worst, std::abs(b)) : INFINITY;
    gap.peak = std::max(gap.peak, std::abs(want[i]));
  }
  gap.direct_nmse /= energy;
  gap.wino_nmse /= energy;
  return gap;
}

}  // namespace kirari::gpu::cuda::rife_native
