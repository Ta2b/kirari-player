// Convolution C64 vue comme des produits matriciels 16×16×16 en wave32.
// Contrat du banc : HWC, filtre KRSC, biais FP32, halo zéro, ReLU.
#include <hip/hip_runtime.h>

#ifndef KIRARI_PIXELS_PER_WAVE
#define KIRARI_PIXELS_PER_WAVE 16
#endif
#ifndef KIRARI_UNROLL_K
#define KIRARI_UNROLL_K 1
#endif

namespace {
using Half8 = _Float16 __attribute__((ext_vector_type(8)));
using Fragment = _Float16 __attribute__((ext_vector_type(16)));
constexpr int kChannels = 64;
constexpr int kPixels = KIRARI_PIXELS_PER_WAVE;
constexpr int kRows = 4;
constexpr int kPitch = kChannels + 8;  // Même marge de banques que le noyau CUDA.
constexpr int kHaloWidth = kPixels + 2;
constexpr int kThreads = 32 * kRows;
static_assert(kPixels == 16 || kPixels == 32);

__device__ Fragment lire_fragment(const _Float16* source) {
  Fragment out;
  __builtin_memcpy(&out, __builtin_assume_aligned(source, 16), sizeof(out));
  return out;
}
}  // namespace

extern "C" __global__ __launch_bounds__(kThreads) void kirari_rdna_c64(const _Float16* __restrict__ input,
                                                                       const _Float16* __restrict__ weights,
                                                                       const float* __restrict__ bias,
                                                                       _Float16* __restrict__ output,
                                                                       int width, int height) {
  __shared__ __align__(16) _Float16 halo[(kRows + 2) * kHaloWidth * kPitch];
  const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
  const int origin_x = blockIdx.x * kPixels, origin_y = blockIdx.y * kRows;
  constexpr int chunks = kChannels / 8;
  for (int slot = tid; slot < (kRows + 2) * kHaloWidth * chunks; slot += kThreads) {
    const int pixel = slot / chunks, c = (slot % chunks) * 8;
    const int x = origin_x + pixel % kHaloWidth - 1, y = origin_y + pixel / kHaloWidth - 1;
    Half8 value{};
    if (x >= 0 && x < width && y >= 0 && y < height)
      __builtin_memcpy(&value, __builtin_assume_aligned(input + (y * width + x) * kChannels + c, 16),
                       sizeof(value));
    __builtin_memcpy(halo + pixel * kPitch + c, &value, sizeof(value));
  }
  __syncthreads();

  Fragment acc[kPixels / 16][kChannels / 16]{};
  const int local = lane % 16;
#pragma unroll 1
  for (int tap = 0; tap < 9; ++tap) {
    const int pixel = (wave + tap / 3) * kHaloWidth + tap % 3 + local;
#pragma clang loop unroll_count(KIRARI_UNROLL_K)
    for (int k = 0; k < kChannels; k += 16) {
      Fragment a[kPixels / 16];
#pragma unroll
      for (int m = 0; m < kPixels / 16; ++m) a[m] = lire_fragment(halo + (pixel + m * 16) * kPitch + k);
#pragma unroll
      for (int n = 0; n < kChannels / 16; ++n) {
        const int c = n * 16 + local;
        const auto b = lire_fragment(weights + (c * 9 + tap) * kChannels + k);
#pragma unroll
        for (int m = 0; m < kPixels / 16; ++m)
          acc[m][n] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a[m], b, acc[m][n], false);
      }
    }
  }

  const int y = origin_y + wave;
  if (y >= height) return;
#pragma unroll
  for (int n = 0; n < kChannels / 16; ++n) {
    const int c = n * 16 + local;
    const float offset = bias[c];
#pragma unroll
    for (int m = 0; m < kPixels / 16; ++m) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        // Deux moitiés du wave pour pixels pairs et impairs. Le résultat
        // occupe la moitié basse de chaque VGPR avec opsel=false.
        const int x = origin_x + m * 16 + 2 * i + lane / 16;
        if (x >= width) continue;
        const float value = static_cast<float>(acc[m][n][2 * i]);
        const float bounded =
            __builtin_isnan(value) ? 0.F : __builtin_fmaxf(-65504.F, __builtin_fminf(value, 65504.F));
        output[(y * width + x) * kChannels + c] =
            static_cast<_Float16>(__builtin_fminf(65504.F, __builtin_fmaxf(0.F, bounded + offset)));
      }
    }
  }
}
