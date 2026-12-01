// Contrôle du code candidat de génération/décompression/garde, sans création de contexte CUDA.
#include "candidate-grid-ladder/src/gpu/cuda/backend/gmfss_split_guard.cpp"

#include <iostream>

int main() {
  using namespace kirari::gpu::cuda;
  for (std::size_t i = 0; i < kInputs.size(); ++i) {
    const auto raw = make_input(static_cast<int>(i), kInputs[i]);
    if (bytes_sha(raw.data(), raw.size() * sizeof(__half)) != kInputs[i].sha) return 1;
  }
  auto ref = oracle({});
  if (!ref) return 2;
  std::vector<__half> rounded;
  rounded.reserve(ref->size());
  for (float value : *ref) rounded.push_back(__float2half_rn(value));
  auto good = compare(*ref, rounded);
  if (!good || good->maximum > 0.0005 || good->p99 > 0.0005) return 3;
  rounded[kPlane + 12] = __float2half_rn(0.F);
  if (compare(*ref, rounded)) return 4;
  rounded[kPlane + 12] = __float2half_rn(std::nanf(""));
  if (compare(*ref, rounded)) return 5;
  std::cout << "neuf entrées et oracle FP32 exacts ; positif, pic isolé et NaN contrôlés\n";
}
