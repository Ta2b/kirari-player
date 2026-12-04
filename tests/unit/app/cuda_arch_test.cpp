// L'architecture CUDA d'une carte d'après son nom (cuda_arch.h).
#include "app/play/engines/cuda_arch.h"

#include <catch2/catch_test_macros.hpp>

namespace {

TEST_CASE("Architecture CUDA déduite du nom de la carte", "[app][engines]") {
  CHECK(kirari::app::play::cuda_arch_from_name("NVIDIA GeForce RTX 4050 Laptop GPU") == "sm89");
  CHECK(kirari::app::play::cuda_arch_from_name("NVIDIA GeForce RTX 4070 Ti") == "sm89");
  CHECK(kirari::app::play::cuda_arch_from_name("NVIDIA GeForce RTX 3060") == "sm86");
  CHECK(kirari::app::play::cuda_arch_from_name("NVIDIA GeForce RTX 2070") == "sm75");
  CHECK(kirari::app::play::cuda_arch_from_name("NVIDIA GeForce RTX 5080") == "sm120");
  // « a100 » est un mot entier : une RTX A1000 est une Ampere sm86, pas une A100 sm80 (B06-06, B37-04).
  CHECK(kirari::app::play::cuda_arch_from_name("NVIDIA RTX A1000") == "sm86");
  CHECK(kirari::app::play::cuda_arch_from_name("NVIDIA RTX A1000 Laptop GPU") == "sm86");
  CHECK(kirari::app::play::cuda_arch_from_name("NVIDIA RTX A2000") == "sm86");
  CHECK(kirari::app::play::cuda_arch_from_name("NVIDIA A100-SXM4-80GB") == "sm80");
  CHECK(kirari::app::play::cuda_arch_from_name("NVIDIA A100") == "sm80");
  // Les exceptions à la règle par série (A37-03).
  CHECK(kirari::app::play::cuda_arch_from_name("NVIDIA GeForce RTX 2050") == "sm86");
  CHECK(kirari::app::play::cuda_arch_from_name("NVIDIA GeForce RTX 3050 A Laptop GPU") == "sm89");
  CHECK(kirari::app::play::cuda_arch_from_name("NVIDIA GeForce RTX 3050 Laptop GPU") == "sm86");
  CHECK(kirari::app::play::cuda_arch_from_name("AMD Radeon RX 7900").empty());
}

}  // namespace
