// Les deux dernières convolutions du GridNet sont linéaires. Après PixelShuffle(2), chaque phase RGB
// se calcule directement par une convolution 4 × 4 au niveau 0. On supprime l'arrondi intermédiaire
// en FP16 et on range le filtre combiné en FP16. La somme des produits reste en FP32. Les quatre bords
// prennent des filtres distincts au bord de l'image haute résolution, avec leurs biais propres.
// Les deux phases horizontales partagent une empreinte de 4 × 5 : leurs six sorties RGB occupent
// six colonnes d'un seul fragment MMA. Chaque sortie retrouve ses 16 prises dans le même ordre.
#pragma once

#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include <array>
#include <vector>

#include "gpu/cuda/backend/gmfss_grid_rgb.dp.hpp"
#include "prepare/gmfss_grid.h"

namespace kirari::gpu::cuda::gmfss_grid_folded {
namespace rn = rife_native;

constexpr int kC = 64, kTaps = 16, kSteps = 4;
constexpr int kChannels = 3, kPhases = 4, kBorders = 4;
constexpr int kChannelSlice = 32, kPhasePair = 2, kRowsPerWarp = 2;
constexpr int kInteriorCols = 5, kInteriorTaps = 4 * kInteriorCols;
constexpr int kInteriorOutputs = kPhasePair * kChannels;
constexpr int kWeightPhase = kInteriorTaps * kSteps * 32;

// Les poids des deux convolutions proviennent du même ONNX que le plan de repli. Les sommes de la
// composition se font en FP64 avant le rangement des fragments B du MMA m16n8k16, puis en FP32
// pour les bords. Le zéro au-delà du PixelShuffle exclut aussi le biais de la première convolution.
struct Packed {
  std::vector<sycl::uint2> interior;
  std::vector<float> edges;
  std::array<float, kPhases * kBorders * kChannels> bias{};
};

inline Packed pack(const prepare::GmfssGridConv& up, const prepare::GmfssGridConv& rgb) {
  const auto row = [](int phase, int border, int channel) {
    return (phase * kBorders + border) * kChannels + channel;
  };
  const auto input = [](int out, int tap, int in) { return (out * 9 + tap) * kC + in; };
  std::vector<double> combined(kPhases * kBorders * kChannels * kTaps * kC, 0.);
  Packed result;
  for (int phase = 0; phase < kPhases; ++phase) {
    const int py = phase / 2, px = phase % 2;
    for (int border = 0; border < kBorders; ++border) {
      for (int c = 0; c < kChannels; ++c) {
        const auto at = row(phase, border, c);
        double bias = rgb.bias[c];
        for (int dy = -1; dy <= 1; ++dy) {
          if ((border & 1) != 0 && dy == 2 * py - 1) continue;
          const int y = py + dy + 2;
          for (int dx = -1; dx <= 1; ++dx) {
            if ((border & 2) != 0 && dx == 2 * px - 1) continue;
            const int x = px + dx + 2, subphase = 2 * (y % 2) + x % 2;
            const int tap = (dy + 1) * 3 + dx + 1;
            for (int feature = 0; feature < kC; ++feature) {
              const int shuffled = feature * kPhases + subphase;
              const double gain = rgb.weights[input(c, tap, feature)];
              bias += gain * up.bias[shuffled];
              for (int ky = 0; ky < 3; ++ky) {
                for (int kx = 0; kx < 3; ++kx) {
                  const int out_tap = (y / 2 + ky - py) * 4 + x / 2 + kx - px;
                  double* target = combined.data() + (at * kTaps + out_tap) * kC;
                  const float* source = up.weights.data() + input(shuffled, ky * 3 + kx, 0);
                  for (int ch = 0; ch < kC; ++ch) target[ch] += gain * source[ch];
                }
              }
            }
          }
        }
        result.bias[at] = static_cast<float>(bias);
      }
    }
  }
  result.edges.assign(combined.begin(), combined.end());
  result.interior.reserve((kPhases / kPhasePair) * kWeightPhase);
  for (int py = 0; py < kPhases / kPhasePair; ++py) {
    for (int tap = 0; tap < kInteriorTaps; ++tap) {
      for (int step = 0; step < kSteps; ++step) {
        for (int lane = 0; lane < 32; ++lane) {
          const int out = lane / 4, first = step * 16 + 2 * (lane % 4);
          const auto half_bits = [&](int channel) {
            const int px = out / kChannels;
            const int x = tap % kInteriorCols - px;
            if (out >= kInteriorOutputs || x < 0 || x >= 4) return 0U;
            const int rgb_channel = out % kChannels;
            const int at = row(py * kPhasePair + px, 0, rgb_channel);
            const int own_tap = (tap / kInteriorCols) * 4 + x;
            const double v = combined[(at * kTaps + own_tap) * kC + channel];
            return static_cast<unsigned>(sycl::bit_cast<unsigned short, sycl::half>(
                sycl::vec<float, 1>(static_cast<float>(v))
                    .convert<sycl::half, sycl::rounding_mode::rte>()[0]));
          };
          result.interior.push_back(sycl::uint2(half_bits(first) | (half_bits(first + 1) << 16),
                                                half_bits(first + 8) | (half_bits(first + 9) << 16)));
        }
      }
    }
  }
  return result;
}

struct Params {
  const sycl::half* input;
  sycl::half* output;
  const sycl::uint2* weights;
  const float* bias;
  const float* edges;
  int height, width;
};

/*
DPCT1110:16: The total declared local variable size in device function conv exceeds 128 bytes and may cause
high register pressure. Consult with your hardware vendor to find the total register size available and adjust
the code, or use smaller sub-group size to avoid high register pressure.
*/
void conv(Params p, uint8_t* dpct_local) {
  auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  constexpr int tile_rows = rn::kWarps * kRowsPerWarp, load_rows = tile_rows + 3;
  constexpr int load_cols = rn::kTW + 4, pitch = kChannelSlice + 8;
  constexpr int fragments = 2 * kRowsPerWarp, kSub = kChannelSlice / 16;
  constexpr auto precision = rn::Acc::kF32;
  auto bytes = (unsigned char*)dpct_local;
  auto* storage = reinterpret_cast<sycl::half*>(bytes);
  const int thread = static_cast<int>(item_ct1.get_local_id(2)), warp = thread / 32, lane = thread % 32;
  // Les deux phases verticales du même pavé sont voisines dans la grille et partagent les lectures L2.
  const int bx = static_cast<int>(item_ct1.get_group(2));
  const int x0 = (bx / 2) * rn::kTW, y0 = static_cast<int>(item_ct1.get_group(1)) * tile_rows;
  const int py = bx % 2;
  const rn::Params source{.in = p.input, .in_ld = kC, .ih = p.height, .iw = p.width};
  rn::Frag<precision> acc[fragments];
#pragma unroll
  for (int f = 0; f < fragments; ++f) acc[f].clear();

  const auto base =
      rn::smem_u32(storage) + static_cast<unsigned>(((lane & 15) * pitch + (lane >> 4) * 8) * 2);
#pragma unroll 1
  for (int slice = 0; slice < kC / kChannelSlice; ++slice) {
    /*
    DPCT1118:18: SYCL group functions and algorithms must be encountered in converged control flow. You may
    need to adjust the code.
    */
    /*
    DPCT1065:47: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no
    access to global memory.
    */
    if (slice != 0) item_ct1.barrier();
    rn::load_nhwc<kChannelSlice, 1, load_rows, load_cols>(storage, source, slice * kChannelSlice, y0 - 2 + py,
                                                          x0 - 2);
    rn::cp_async_wait_all();
    /*
    DPCT1118:17: SYCL group functions and algorithms must be encountered in converged control flow. You may
    need to adjust the code.
    */
    /*
    DPCT1065:46: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no
    access to global memory.
    */
    item_ct1.barrier();
    const sycl::uint2* w = p.weights + py * kWeightPhase + slice * kSub * 32 + lane;
#pragma unroll 1
    for (int tap = 0; tap < kInteriorTaps; ++tap) {
      const int dy = tap / kInteriorCols, dx = tap % kInteriorCols;
#pragma unroll
      for (int sub = 0; sub < kSub; ++sub) {
        const int weight_at = (tap * kSteps + sub) * 32;
        /*
        DPCT1098:48: The '*' expression is used instead of the __ldg call. These two expressions do not
        provide the exact same functionality. Check the generated code for potential precision and/or
        performance issues.
        */
        const sycl::uint2 weight = *(w + weight_at);
#pragma unroll
        for (int f = 0; f < fragments; ++f) {
          const int row = warp * kRowsPerWarp + f / 2 + dy, col = 16 * (f & 1) + dx;
          const auto addr = base + static_cast<unsigned>(((row * load_cols + col) * pitch + sub * 16) * 2);
          std::uint32_t a[4];
          rn::ldmatrix4(a, addr);
          acc[f].mma(a, weight.x(), weight.y());
        }
      }
    }
  }
  const int o = 2 * (lane & 3);
  if (o >= kInteriorOutputs) return;
  const int px0 = o / kChannels, px1 = (o + 1) / kChannels;
  const int c0 = o % kChannels, c1 = (o + 1) % kChannels;
  /*
  DPCT1098:49: The '*' expression is used instead of the __ldg call. These two expressions do not provide the
  exact same functionality. Check the generated code for potential precision and/or performance issues.
  */
  const float bias0 = *(p.bias + (py * kPhasePair + px0) * kBorders * kChannels + c0);
  /*
  DPCT1098:50: The '*' expression is used instead of the __ldg call. These two expressions do not provide the
  exact same functionality. Check the generated code for potential precision and/or performance issues.
  */
  const float bias1 = *(p.bias + (py * kPhasePair + px1) * kBorders * kChannels + c1);
  const int full_width = 2 * p.width;
  const long out_plane = static_cast<long>(2 * p.height) * full_width;
#pragma unroll
  for (int f = 0; f < fragments; ++f) {
    const int y = y0 + warp * kRowsPerWarp + f / 2, x_base = x0 + 16 * (f & 1) + (lane >> 2);
    if (y >= p.height) continue;
    const long out_row = static_cast<long>(2 * y + py) * full_width;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int x = x_base + 8 * h;
      if (x >= p.width) continue;
      const long at = out_row + 2 * x;
      const sycl::float2 v = acc[f].pair(h);
      p.output[c0 * out_plane + at + px0] = gmfss_grid_rgb::clamp_half(
          sycl::vec<float, 1>(v.x() + bias0).convert<sycl::half, sycl::rounding_mode::rte>()[0]);
      p.output[c1 * out_plane + at + px1] = gmfss_grid_rgb::clamp_half(
          sycl::vec<float, 1>(v.y() + bias1).convert<sycl::half, sycl::rounding_mode::rte>()[0]);
    }
  }
}

// L'intérieur résulte de la composition sans couper la première convolution aux bords.
// Ici les échantillons au-delà de l'image haute résolution ont déjà été exclus des coefficients.
/*
DPCT1110:19: The total declared local variable size in device function edges exceeds 128 bytes and may cause
high register pressure. Consult with your hardware vendor to find the total register size available and adjust
the code, or use smaller sub-group size to avoid high register pressure.
*/
void edges(Params p) {
  auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  const int lane = static_cast<int>(item_ct1.get_local_id(2)) & 31;
  const int point =
      static_cast<int>(item_ct1.get_group(2)) * 4 + static_cast<int>(item_ct1.get_local_id(2)) / 32;
  const int w = 2 * p.width, h = 2 * p.height;
  if (point >= 2 * w + 2 * (h - 2)) return;
  const bool horizontal = point < 2 * w;
  const int x = horizontal ? point % w : ((point - 2 * w) & 1) * (w - 1);
  const int y = horizontal ? (point / w) * (h - 1) : (point - 2 * w) / 2 + 1;
  const int py = y & 1, px = x & 1, phase = 2 * py + px;
  const int border = (y == 0 || y + 1 == h ? 1 : 0) | (x == 0 || x + 1 == w ? 2 : 0);
  float acc[3]{};
#pragma unroll 1
  for (int tap = 0; tap < kTaps; ++tap) {
    const int yy = y / 2 + tap / 4 - 2 + py, xx = x / 2 + tap % 4 - 2 + px;
    if (yy < 0 || yy >= p.height || xx < 0 || xx >= p.width) continue;
    const auto* a = p.input + (static_cast<long>(yy) * p.width + xx) * kC;
    const auto* b = p.edges + ((phase * kBorders + border) * kChannels * kTaps + tap) * kC;
    const float a0 = sycl::vec<sycl::half, 1>(a[lane]).convert<float, sycl::rounding_mode::automatic>()[0],
                a1 = sycl::vec<sycl::half, 1>(a[lane + 32])
                         .convert<float, sycl::rounding_mode::automatic>()[0];
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      const auto* weight = b + c * kTaps * kC;
      acc[c] = sycl::fma((float)a0, (float)(weight[lane]), acc[c]);
      acc[c] = sycl::fma((float)a1, (float)(weight[lane + 32]), acc[c]);
    }
  }
#pragma unroll
  for (int step = 16; step > 0; step /= 2)
#pragma unroll
    for (int c = 0; c < 3; ++c) acc[c] +=
        dpct::shift_sub_group_left(sycl::ext::oneapi::this_work_item::get_sub_group(), acc[c], step);
  if (lane == 0) {
    const long plane = static_cast<long>(h) * w, at = static_cast<long>(y) * w + x;
#pragma unroll
    for (int c = 0; c < 3; ++c)
      p.output[c * plane + at] = gmfss_grid_rgb::clamp_half(
          sycl::vec<float, 1>(acc[c] + p.bias[(phase * kBorders + border) * kChannels + c])
              .convert<sycl::half, sycl::rounding_mode::rte>()[0]);
  }
}

inline void enqueue(const Params& p, dpct::queue_ptr stream) {
  constexpr int tile_rows = rn::kWarps * kRowsPerWarp;
  constexpr int smem = (tile_rows + 3) * (rn::kTW + 4) * (kChannelSlice + 8) * 2;
  static_assert(smem <= 48 * 1024);
  const int cols = (p.width + rn::kTW - 1) / rn::kTW;
  const dpct::dim3 grid(2 * cols, (p.height + tile_rows - 1) / tile_rows);
  {
    dpct::has_capability_or_fail(stream->get_device(), {sycl::aspect::fp16});

    stream->submit([&](sycl::handler& cgh) {
      sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(sycl::range<1>(smem), cgh);

      cgh.parallel_for(
          sycl::nd_range<3>(grid * sycl::range<3>(1, 1, rn::kThreads), sycl::range<3>(1, 1, rn::kThreads)),
          [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            conv(p, dpct_local_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get());
          });
    });
  }
  const int boundary = 4 * p.width + 4 * p.height - 4;
  {
    dpct::has_capability_or_fail(stream->get_device(), {sycl::aspect::fp16});

    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, (boundary + 3) / 4) * sycl::range<3>(1, 1, 128),
                          sycl::range<3>(1, 1, 128)),
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
          edges(p);
        });
  }
}
}  // namespace kirari::gpu::cuda::gmfss_grid_folded
