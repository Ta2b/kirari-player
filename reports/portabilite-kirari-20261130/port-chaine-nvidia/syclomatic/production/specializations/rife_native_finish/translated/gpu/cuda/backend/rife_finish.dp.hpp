// La fin de RIFE fusionné en un point pleine résolution (rife_fused_kernels.h) : le flot du dernier bloc
// ajouté au flot accumulé, puis l'image (warp des deux images, masque sigmoïde, mélange) ou le flot final et
// le masque. Partagée par la fin (fused_finish, rife_fused_kernels.cu) et par la dernière couche du dernier
// bloc du RIFE natif, qui la fait dans son épilogue sans écrire Y (rife_native_finish.cu) : les mêmes
// fonctions, donc les mêmes arrondis.
#pragma once

#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include <cstddef>
#include <cstdint>

#include "gpu/cuda/backend/rife_fused_kernels.h"
#include "gpu/cuda/backend/warp_lib.dp.hpp"

namespace kirari::gpu::cuda::finish {

// Le flot accumulé au pixel i : une lecture groupée de 8 octets en compact ou dans les canaux 24 à 27
// du pixel de X (HWC8), ou quatre lectures dans les plans de plane éléments.
__dpct_inline__ void accumulated(const FusedFinishParams& p, std::size_t i, std::size_t plane,
                                 float (&acc)[4]) {
  const auto* last_x = static_cast<const sycl::half*>(p.x_last);
  if (p.x_pitch > 0) {
    const int first = p.x_pitch == kRifeCompactFlowPitch ? 0 : 24;
    const sycl::uint2 word =
        *reinterpret_cast<const sycl::uint2*>(last_x + i * static_cast<std::size_t>(p.x_pitch) + first);
    const sycl::float2 a = (*reinterpret_cast<const sycl::half2*>(&word.x()))
                               .template convert<float, sycl::rounding_mode::automatic>();
    const sycl::float2 b = (*reinterpret_cast<const sycl::half2*>(&word.y()))
                               .template convert<float, sycl::rounding_mode::automatic>();
    acc[0] = a.x();
    acc[1] = a.y();
    acc[2] = b.x();
    acc[3] = b.y();
  } else {
#pragma unroll
    for (int k = 0; k < 4; ++k)
        acc[k] = sycl::vec<sycl::half, 1>(last_x[static_cast<std::size_t>(24 + k) * plane + i])
                     .convert<float, sycl::rounding_mode::automatic>()[0];
  }
}

// La fin au point (x, y), pixel i d'un plan de plane éléments : acc le flot accumulé, z les cinq canaux de Z
// du dernier bloc en ce point (son flot, puis le masque avant la sigmoïde).
/*
DPCT1110:0: The total declared local variable size in device function at exceeds 128 bytes and may cause high
register pressure. Consult with your hardware vendor to find the total register size available and adjust the
code, or use smaller sub-group size to avoid high register pressure.
*/
__dpct_inline__ void at(const FusedFinishParams& p, int x, int y, std::size_t i, std::size_t plane,
                        const float (&acc)[4], const float (&z)[5]) {
  using warp::rounded;
  float fl[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) fl[k] = rounded(acc[k] + z[k]);
  const float sig = rounded(1.0F / (1.0F + sycl::native::exp(-z[4])));
  if (p.image == nullptr) {  // variante mouvement : le flot final et le masque
    auto* flow = static_cast<sycl::half*>(p.flow);
    auto* out_mask = static_cast<sycl::half*>(p.mask);
#pragma unroll
    for (int k = 0; k < 4; ++k) flow[static_cast<std::size_t>(k) * plane + i] =
        sycl::vec<float, 1>(fl[k]).convert<sycl::half, sycl::rounding_mode::rte>()[0];
    out_mask[i] = sycl::vec<float, 1>(sig).convert<sycl::half, sycl::rounding_mode::rte>()[0];
    return;
  }
  const auto* input = static_cast<const sycl::half*>(p.input);
  float warped[2][3];
  const warp::Bounds window{p.window_left, p.window_top, p.window_left + p.window_width,
                            p.window_top + p.window_height};
#pragma unroll
  for (int n = 0; n < 2; ++n) {
    const warp::Tap tap = warp::tap_at(x, y, fl[2 * n], fl[2 * n + 1], window);
#pragma unroll
    for (int ch = 0; ch < 3; ++ch) {
      const sycl::half* source = input + static_cast<std::size_t>(3 * n + ch) * plane;
      warped[n][ch] = rounded(p.cubic != 0 ? warp::catmull_rom(source, tap, p.width, window)
                                           : warp::bilinear(source, tap, p.width));
    }
  }
  const float rest = rounded(1.0F - sig);
  auto* image = static_cast<sycl::half*>(p.image);
#pragma unroll
  for (int ch = 0; ch < 3; ++ch)
    image[static_cast<std::size_t>(ch) * plane + i] =
        sycl::vec<float, 1>(rounded(warped[0][ch] * sig) + rounded(warped[1][ch] * rest))
            .convert<sycl::half, sycl::rounding_mode::rte>()[0];
}

}  // namespace kirari::gpu::cuda::finish
