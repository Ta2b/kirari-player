// La dernière couche du dernier bloc du RIFE natif, fin comprise (rife_native_plan.h, pick_finish). Cette
// couche, la transposée 4 × 4 de pas 2, écrivait Y (52 canaux, 56 rangés, à la moitié de la pleine
// résolution : 58 Mo en 1920 × 1088), dont la fin (fused_finish) ne relisait que les 20 premiers : le flot
// du bloc et son masque, en quatre parités. Ici la couche ne calcule que sa première tuile de 32 canaux et
// fait la fin dans son épilogue, depuis la mémoire partagée où stage l'a rangée : les sommes de conv_kernel
// (même tuile, même ordre), le même arrondi FP16 qu'à l'écriture de Y, puis les fonctions de la fin
// (rife_finish.cuh). La sortie est donc celle de la couche suivie de fused_finish, au bit près ; Y n'est pas
// écrit.
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include <cstddef>

#include "gpu/cuda/backend/rife_finish.dp.hpp"
#include "gpu/cuda/backend/rife_native_plan.h"

namespace kirari::gpu::cuda::rife_native {
namespace {

constexpr int kCT = 32;  // une tuile : les canaux 0 à 19 de Y y sont, 4c + parité pour c < 5

// La fin sur la tuile de sortie (o : la mémoire partagée de stage, pas kCT + 8). Le pixel (y, x) de la
// grille, à la phase (py, px), est le pixel (2y + py, 2x + px) de Y ; son canal 4c + 2a + b est le canal c de
// Z au point pleine résolution (2(2y + py) + a, 2(2x + px) + b). Un fil par point ; deux fils voisins font
// deux points voisins d'une ligne.
template <int Rows>
__dpct_inline__ void finish_tile(const sycl::half* o, const Params& p, const FusedFinishParams& f, int ty0,
                                 int tx0, int phase, const sycl::nd_item<3>& item_ct1) {
  constexpr int kTH = kWarps * Rows, kLdo = kCT + 8;
  const int py = phase >> 1, px = phase & 1;
  const std::size_t plane = static_cast<std::size_t>(f.height) * static_cast<std::size_t>(f.width);
  for (int i = static_cast<int>(item_ct1.get_local_id(2)); i < kTH * kTW * 4; i += kThreads) {
    const int b = i & 1, col = (i >> 1) % kTW, rest = (i >> 1) / kTW;
    const int a = rest & 1, row = rest >> 1;
    const int gy = ty0 + row, gx = tx0 + col;
    if (gy >= p.oh || gx >= p.ow) continue;
    const int x = 2 * (2 * gx + px) + b, y = 2 * (2 * gy + py) + a;
    const sycl::half* v = o + (row * kTW + col) * kLdo + 2 * a + b;
    float z[5];
#pragma unroll
    for (int c = 0; c < 5; ++c)
        z[c] = sycl::vec<sycl::half, 1>(v[4 * c]).convert<float, sycl::rounding_mode::automatic>()[0];
    const std::size_t pixel =
        static_cast<std::size_t>(y) * static_cast<std::size_t>(f.width) + static_cast<std::size_t>(x);
    float acc[4];
    finish::accumulated(f, pixel, plane, acc);
    finish::at(f, x, y, pixel, plane, acc, z);
  }
}

// La couche : la phase blockIdx.z, sa première tuile de kCT canaux (poids rangés pour kCT, p.tiles tuiles
// par phase), K entier.
template <int Kc, int Rows, Acc A>
/*
DPCT1110:9: The total declared local variable size in device function finish_conv_kernel exceeds 128 bytes and
may cause high register pressure. Consult with your hardware vendor to find the total register size available
and adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
void finish_conv_kernel(Params p, FusedFinishParams f, const sycl::nd_item<3>& item_ct1,
                        uint8_t* dpct_local) {
  auto smem_raw = (unsigned char*)dpct_local;
  auto* s = reinterpret_cast<sycl::half*>(smem_raw);
  const int warp = static_cast<int>(item_ct1.get_local_id(2)) >> 5,
            lane = static_cast<int>(item_ct1.get_local_id(2)) & 31;
  const int ty0 = static_cast<int>(item_ct1.get_group(1)) * kWarps * Rows,
            tx0 = static_cast<int>(item_ct1.get_group(2)) * kTW;
  const int phase = static_cast<int>(item_ct1.get_group(0));
  Frag<A> acc[Rows * 2][kCT / 8];
  conv_sums<Kc, kCT, 2, 1, Rows, In::kNhwc, A, false>(acc, s, p, ty0, tx0, phase * p.tiles, 0, warp, lane,
                                                      item_ct1);
  /*
  DPCT1065:24: Consider replacing sycl::nd_item::barrier() with
  sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access
  to global memory.
  */
  item_ct1.barrier();  // la tuile d'entrée n'est plus lue : la mémoire partagée reçoit la sortie
  stage<kCT, Rows, A>(acc, s, p.bias + static_cast<long>(phase) * p.tiles * kCT, warp, lane);
  /*
  DPCT1065:25: Consider replacing sycl::nd_item::barrier() with
  sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access
  to global memory.
  */
  item_ct1.barrier();
  finish_tile<Rows>(s, p, f, ty0, tx0, phase, item_ct1);
}

template <int Kc, int Rows, Acc A>
void finish_one(dpct::dim3 grid, int smem, dpct::queue_ptr stream, const Params& p,
                const FusedFinishParams& f) {
  dpct::has_capability_or_fail(stream->get_device(), {sycl::aspect::fp16});

  stream->submit([&](sycl::handler& cgh) {
    sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(sycl::range<1>(static_cast<std::size_t>(smem)), cgh);

    cgh.parallel_for(sycl::nd_range<3>(grid * sycl::range<3>(1, 1, kThreads), sycl::range<3>(1, 1, kThreads)),
                     [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                       finish_conv_kernel<Kc, Rows, A>(
                           p, f, item_ct1,
                           dpct_local_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get());
                     });
  });
}

template <int Rows, Acc A>
FinishLaunch by_slice(int kc) {
  if (kc == 16) return finish_one<16, Rows, A>;
  if (kc == 32) return finish_one<32, Rows, A>;
  if (kc == 64) return finish_one<64, Rows, A>;
  return nullptr;
}

// RIFE Lite en 1080p : les quatre phases partagent l’entrée, gardée jusqu’au dernier warp.
/*
DPCT1110:10: The total declared local variable size in device function finish_four exceeds 128 bytes and may
cause high register pressure. Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
void finish_four(Params p, FusedFinishParams f, const sycl::nd_item<3>& item_ct1, uint8_t* dpct_local) {
  constexpr int kK = 32, kLd = kK + 8;
  constexpr int kRowsIn = kWarps + 2;
  constexpr int kColsIn = kTW + 2;
  auto raw = (unsigned char*)dpct_local;
  auto* input = reinterpret_cast<sycl::half*>(raw);
  auto* output = input + kRowsIn * kColsIn * kLd;
  const int warp = static_cast<int>(item_ct1.get_local_id(2)) / 32,
            lane = static_cast<int>(item_ct1.get_local_id(2)) % 32;
  const int y = static_cast<int>(item_ct1.get_group(1)) * kWarps;
  const int x = static_cast<int>(item_ct1.get_group(2)) * kTW;
  load_nhwc<kK, 1, kRowsIn, kColsIn>(input, p, 0, y - 1, x - 1, item_ct1);
  cp_async_wait_all();
  /*
  DPCT1065:26: Consider replacing sycl::nd_item::barrier() with
  sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access
  to global memory.
  */
  item_ct1.barrier();
  const auto base = smem_u32(input) + static_cast<std::uint32_t>(((lane & 15) * kLd + (lane >> 4) * 8) * 2);
#pragma unroll 1
  for (int phase = 0; phase < 4; ++phase) {
    const int z = phase * p.tiles;
    const auto* weights = p.w + static_cast<long>(z) * 4 * 2 * 2 * 32 + lane;
    Frag<Acc::kF16> acc[2][4];
#pragma unroll
    for (int frag = 0; frag < 2; ++frag)
#pragma unroll
      for (int n = 0; n < 4; ++n) acc[frag][n].clear();
#pragma unroll 1
    for (int tap = 0; tap < 4; ++tap) {
      const int row = warp + (phase >> 1) + (tap >> 1);
      const int col = (phase & 1) + (tap & 1);
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const auto* at = weights + (tap * 2 + sub) * 64;
        /*
        DPCT1098:28: The '*' expression is used instead of the __ldg call. These two expressions do not
        provide the exact same functionality. Check the generated code for potential precision and/or
        performance issues.
        */
        const sycl::uint4 lo = *at, hi = *(at + 32);
#pragma unroll
        for (int frag = 0; frag < 2; ++frag) {
          std::uint32_t a[4];
          ldmatrix4(
              a, base + static_cast<std::uint32_t>(((row * kColsIn + col + 16 * frag) * kLd + sub * 16) * 2),
              item_ct1);
          acc[frag][0].mma(a, lo.x(), lo.y(), item_ct1);
          acc[frag][1].mma(a, lo.z(), lo.w(), item_ct1);
          acc[frag][2].mma(a, hi.x(), hi.y(), item_ct1);
          acc[frag][3].mma(a, hi.z(), hi.w(), item_ct1);
        }
      }
    }
    /*
    DPCT1118:12: SYCL group functions and algorithms must be encountered in converged control flow. You may
    need to adjust the code.
    */
    /*
    DPCT1065:29: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no
    access to global memory.
    */
    if (phase != 0) item_ct1.barrier();  // la fin précédente a fini de lire output
    stage<kCT, 1, Acc::kF16>(acc, output, p.bias + static_cast<long>(z) * kCT, warp, lane);
    /*
    DPCT1118:11: SYCL group functions and algorithms must be encountered in converged control flow. You may
    need to adjust the code.
    */
    /*
    DPCT1065:27: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no
    access to global memory.
    */
    item_ct1.barrier();
    finish_tile<1>(output, p, f, y, x, phase, item_ct1);
  }
}
void finish_four_phases(dpct::dim3 grid, int, dpct::queue_ptr stream, const Params& p,
                        const FusedFinishParams& f) {
  constexpr int kHeight = kWarps + 2;
  constexpr int kBytes = (kHeight * (kTW + 2) + kWarps * kTW) * (kCT + 8) * 2;
  grid.z = 1;
  {
    dpct::has_capability_or_fail(stream->get_device(), {sycl::aspect::fp16});

    stream->submit([&](sycl::handler& cgh) {
      sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(sycl::range<1>(kBytes), cgh);

      cgh.parallel_for(
          sycl::nd_range<3>(grid * sycl::range<3>(1, 1, kThreads), sycl::range<3>(1, 1, kThreads)),
          [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            finish_four(p, f, item_ct1,
                        dpct_local_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get());
          });
    });
  }
}

}  // namespace

FinishLaunch pick_finish(RifeNativeSums sums, int kc, int rows, bool shared_phases) {
  if (shared_phases && sums == RifeNativeSums::kF16 && kc == 32 && rows == 1) return finish_four_phases;
  switch (sums) {
    case RifeNativeSums::kF16:
      if (rows == 1) return by_slice<1, Acc::kF16>(kc);
      return rows == 2 ? by_slice<2, Acc::kF16>(kc) : nullptr;
    case RifeNativeSums::kF32:
      return rows == 2 ? by_slice<2, Acc::kF32>(kc) : nullptr;
    case RifeNativeSums::kMixed:
      return nullptr;  // jamais une tête
  }
  return nullptr;
}

}  // namespace kirari::gpu::cuda::rife_native
