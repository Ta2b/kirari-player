// Le corps du SPAN FP8 à 48 canaux sans rembourrage (kKernelsVersion 4, chantier SPAN 1) : un b5f48 rangé en
// 64 dans son paquet faisait 44 % de son travail sur des zéros. À part de nets/span/fp8_64.cu pour que chaque
// unité de compilation garde ses instanciations CUTLASS et se compile en parallèle.
#include "gpu/nvidia/nets/span/fp8_body.cuh"

namespace kirari::gpu::cuda {

std::unique_ptr<SpanFp8Body> make_span_fp8_body48(int height, int width, bool flat) {
  if (flat) return std::make_unique<Body<48, Alg::kFewChannels>>(height, width);
  return std::make_unique<Body<48, Alg::kOptimized>>(height, width);
}

}  // namespace kirari::gpu::cuda
