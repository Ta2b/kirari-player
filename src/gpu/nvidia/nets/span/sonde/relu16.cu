// Sonde MSVC : convolution FP16, accumulateur float, Relu.
#include <cstdint>

#include "gpu/nvidia/nets/span/fp8.cuh"
namespace sk = kirari::gpu::cuda::span_fp8_kernels;
using F16 = cutlass::half_t;
void probe_relu16(cudaStream_t s) {
  sk::Launcher<sk::Cfg<F16, 128, 32, 32, 4, float>, 0, true> l;
  l.launch(s);
}
