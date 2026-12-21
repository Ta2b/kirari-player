// The rules that read a CUDA card from its properties, without a device: which cards the native kernels
// serve, and which card the tuned paths were measured on (docs/engines.md, "Paths reserved for the reference
// card"). Pure functions, tested without a GPU (tests/unit/gpu/card_rules_test.cpp); tuned_device.h reads the
// device for the kernels that decide alone.
#pragma once

#include <string_view>

namespace kirari::gpu::cuda {

// The measurement card, the RTX 4070 Ti (AD104: sm 8.9 and 60 SMs), by its name as CUDA and Vulkan give it
// (chain/plan/reference_card.h, kReferenceCard: the same name, tests/unit/gpu/card_rules_test.cpp). A kernel
// choice tuned and measured on it alone (tiles, launch bounds, fusions, sum order) takes the name and the
// traits, never sm 8.9 alone nor the traits alone: an RTX 4060 (24 SMs) or an RTX 4090 (128 SMs) has not been
// measured, nor the RTX 4500 Ada Generation, the same chip with 60 SMs at other clocks. Extending a choice to
// another card takes an ABBA measurement there and a bit-identical image.
inline constexpr std::string_view kMeasurementCard = "NVIDIA GeForce RTX 4070 Ti";

constexpr bool tuned_card(std::string_view name, int major, int minor, int multiprocessors) {
  return name == kMeasurementCard && major == 8 && minor == 9 && multiprocessors == 60;
}

// Our native kernels need Tensor cores (mma). Turing (sm 7.5) is the only generation sold with and without
// them, and CUDA does not tell the chip: TU102, TU104 and TU106 have them (GeForce RTX 20, Quadro RTX, TITAN
// RTX, Tesla T4), TU116 and TU117 do not (GTX 16, MX450 and MX550, T400 to T1200, T500, T550, Quadro T1000
// and T2000), nor the GTX 1650 cut from a TU106. At sm 7.5, only an RTX name or a Tesla T4 is accepted.
// Before Turing, no Tensor cores reach our kernels (Volta, sm 7.0, is not built).
constexpr bool tensor_cores(std::string_view name, int major, int minor) {
  if (major * 10 + minor < 75) return false;
  if (major == 7 && minor == 5)
    return name.find("RTX") != std::string_view::npos || name.find("Tesla T4") != std::string_view::npos;
  return true;
}

}  // namespace kirari::gpu::cuda
