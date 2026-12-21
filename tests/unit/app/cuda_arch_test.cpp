// A card's CUDA architecture from its name (cuda_arch.h).
#include "app/play/engines/cuda_arch.h"

#include <catch2/catch_test_macros.hpp>

namespace {

TEST_CASE("CUDA architecture deduced from the card's name", "[app][engines]") {
  CHECK(kirari::app::play::cuda_arch_from_name("NVIDIA GeForce RTX 4050 Laptop GPU") == "sm89");
  CHECK(kirari::app::play::cuda_arch_from_name("NVIDIA GeForce RTX 4070 Ti") == "sm89");
  CHECK(kirari::app::play::cuda_arch_from_name("NVIDIA GeForce RTX 3060") == "sm86");
  CHECK(kirari::app::play::cuda_arch_from_name("NVIDIA GeForce RTX 2070") == "sm75");
  CHECK(kirari::app::play::cuda_arch_from_name("NVIDIA GeForce RTX 5080") == "sm120");
  // "a100" is a whole word: an RTX A1000 is an Ampere sm86, not an A100 sm80.
  CHECK(kirari::app::play::cuda_arch_from_name("NVIDIA RTX A1000") == "sm86");
  CHECK(kirari::app::play::cuda_arch_from_name("NVIDIA RTX A1000 Laptop GPU") == "sm86");
  CHECK(kirari::app::play::cuda_arch_from_name("NVIDIA RTX A2000") == "sm86");
  CHECK(kirari::app::play::cuda_arch_from_name("NVIDIA A100-SXM4-80GB") == "sm80");
  CHECK(kirari::app::play::cuda_arch_from_name("NVIDIA A100") == "sm80");
  // The exceptions to the per-series rule.
  CHECK(kirari::app::play::cuda_arch_from_name("NVIDIA GeForce RTX 2050") == "sm86");
  CHECK(kirari::app::play::cuda_arch_from_name("NVIDIA GeForce RTX 3050 A Laptop GPU") == "sm89");
  CHECK(kirari::app::play::cuda_arch_from_name("NVIDIA GeForce RTX 3050 Laptop GPU") == "sm86");
  CHECK(kirari::app::play::cuda_arch_from_name("AMD Radeon RX 7900").empty());
}

TEST_CASE("Native SPAN presumed only where the CUDA backend takes the card", "[app][engines]") {
  using kirari::app::play::span_native_presumed;
  CHECK(span_native_presumed("NVIDIA GeForce RTX 2070"));
  CHECK(span_native_presumed("NVIDIA GeForce RTX 4070 Ti"));
  // Turing without Tensor cores: refused by the backend, it goes through Vulkan.
  CHECK_FALSE(span_native_presumed("NVIDIA GeForce GTX 1660 SUPER"));
  CHECK_FALSE(span_native_presumed("NVIDIA GeForce GTX 1650"));
  CHECK_FALSE(span_native_presumed("AMD Radeon RX 7900"));
  // The native SPAN's own list (SpanFp8Net::supported_fp16_device): not sm 8.0 nor sm 10.0, but the T4.
  CHECK_FALSE(span_native_presumed("NVIDIA A100-SXM4-40GB"));
  CHECK(kirari::app::play::cuda_arch_from_name("Tesla T4") == "sm75");
  CHECK(span_native_presumed("Tesla T4"));
}

}  // namespace
