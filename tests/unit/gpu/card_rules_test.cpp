// The card rules of the CUDA backend (gpu/nvidia/card_rules.h), without a GPU: the paths tuned on the
// measurement card serve it alone, and the cards without Tensor cores go through Vulkan.
#include "gpu/nvidia/card_rules.h"

#include <string_view>

#include <catch2/catch_test_macros.hpp>

#include "chain/plan/reference_card.h"

using kirari::gpu::cuda::tensor_cores;
using kirari::gpu::cuda::tuned_card;

TEST_CASE("CUDA card rules: the tuned paths serve the measurement card's traits only", "[gpu][cards]") {
  constexpr std::string_view ti = "NVIDIA GeForce RTX 4070 Ti";
  CHECK(tuned_card(ti, 8, 9, 60));
  CHECK_FALSE(tuned_card("NVIDIA GeForce RTX 4060", 8, 9, 24));
  CHECK_FALSE(tuned_card("NVIDIA GeForce RTX 4060 Ti", 8, 9, 34));
  CHECK_FALSE(tuned_card("NVIDIA GeForce RTX 4070 Ti SUPER", 8, 9, 66));
  CHECK_FALSE(tuned_card("NVIDIA GeForce RTX 4080", 8, 9, 76));
  CHECK_FALSE(tuned_card("NVIDIA GeForce RTX 4090", 8, 9, 128));
  CHECK_FALSE(tuned_card(ti, 8, 9, 24));
  CHECK_FALSE(tuned_card(ti, 8, 6, 60));
  CHECK_FALSE(tuned_card(ti, 12, 0, 60));
  CHECK_FALSE(tuned_card(ti, 7, 5, 60));
}

// The same chip with 60 SMs at other clocks: the tuned paths were never measured there.
TEST_CASE("CUDA card rules: the RTX 4500 Ada does not take the measurement card's paths", "[gpu][cards]") {
  CHECK_FALSE(tuned_card("NVIDIA RTX 4500 Ada Generation", 8, 9, 60));
}

// The player's guard (chain/plan/reference_card.h, by the name) and the backend's (card_rules.h) give the
// same answer on the measurement card's traits.
TEST_CASE("CUDA card rules: one measurement card for the player and the backend", "[gpu][cards]") {
  for (const std::string_view name :
       {"NVIDIA GeForce RTX 4070 Ti", "NVIDIA GeForce RTX 4070 Ti SUPER", "NVIDIA RTX 4500 Ada Generation",
        "NVIDIA GeForce RTX 4070", "NVIDIA GeForce RTX 4090"}) {
    INFO(name);
    CHECK(kirari::app::play::reference_card(name) == tuned_card(name, 8, 9, 60));
  }
  CHECK(kirari::app::play::kReferenceCard == kirari::gpu::cuda::kMeasurementCard);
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
