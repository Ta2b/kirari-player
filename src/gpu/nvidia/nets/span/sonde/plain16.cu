// Sonde MSVC : convolutions FP16 sans Relu, kAnalytic et kOptimized, 64 colonnes par défaut.
#include <cstdint>

#include "gpu/nvidia/nets/span/fp8.cuh"
namespace sk = kirari::gpu::cuda::span_fp8_kernels;
using F16 = cutlass::half_t;
void probe_plain16(cudaStream_t s) {
  sk::Launcher<sk::Cfg<F16, 128, 32, 32, 4, float, cutlass::conv::IteratorAlgorithm::kAnalytic>, 0, false> a;
  a.launch(s);
  sk::Launcher<sk::Cfg<F16, 128, 32, 32, 4, float>, 0, false> b;
  b.launch(s);
}
