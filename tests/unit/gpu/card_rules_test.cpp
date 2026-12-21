// The card rules of the CUDA backend (gpu/nvidia/card_rules.h), without a GPU: the paths tuned on the
// measurement card serve it alone, and the cards without Tensor cores go through Vulkan.
#include "gpu/nvidia/card_rules.h"

#include <catch2/catch_test_macros.hpp>

using kirari::gpu::cuda::tensor_cores;
using kirari::gpu::cuda::tuned_card;

TEST_CASE("CUDA card rules: the tuned paths serve the measurement card's traits only", "[gpu][cards]") {
  CHECK(tuned_card(8, 9, 60));         // RTX 4070 Ti
  CHECK_FALSE(tuned_card(8, 9, 24));   // RTX 4060
  CHECK_FALSE(tuned_card(8, 9, 34));   // RTX 4060 Ti
  CHECK_FALSE(tuned_card(8, 9, 66));   // RTX 4070 Ti SUPER
  CHECK_FALSE(tuned_card(8, 9, 76));   // RTX 4080
  CHECK_FALSE(tuned_card(8, 9, 128));  // RTX 4090
  CHECK_FALSE(tuned_card(8, 6, 60));
  CHECK_FALSE(tuned_card(12, 0, 60));
  CHECK_FALSE(tuned_card(7, 5, 60));
}

TEST_CASE("CUDA card rules: Turing without Tensor cores is refused", "[gpu][cards]") {
  CHECK(tensor_cores("NVIDIA GeForce RTX 2060", 7, 5));
  CHECK(tensor_cores("Quadro RTX 4000", 7, 5));
  CHECK(tensor_cores("NVIDIA TITAN RTX", 7, 5));
  CHECK(tensor_cores("Tesla T4", 7, 5));
  CHECK_FALSE(tensor_cores("NVIDIA GeForce GTX 1660 SUPER", 7, 5));
  CHECK_FALSE(tensor_cores("NVIDIA GeForce GTX 1650", 7, 5));
  CHECK_FALSE(tensor_cores("NVIDIA GeForce MX450", 7, 5));
  CHECK_FALSE(tensor_cores("NVIDIA GeForce MX550", 7, 5));
  CHECK_FALSE(tensor_cores("NVIDIA T1000 8GB", 7, 5));
  CHECK_FALSE(tensor_cores("NVIDIA T400 4GB", 7, 5));
  CHECK_FALSE(tensor_cores("NVIDIA T550 Laptop GPU", 7, 5));
  CHECK_FALSE(tensor_cores("Quadro T2000", 7, 5));
  CHECK_FALSE(tensor_cores("NVIDIA GeForce GTX 1080 Ti", 6, 1));
  CHECK(tensor_cores("NVIDIA GeForce RTX 3080", 8, 6));
  CHECK(tensor_cores("NVIDIA GeForce RTX 4070 Ti", 8, 9));
  CHECK(tensor_cores("NVIDIA GeForce RTX 5070", 12, 0));
}
