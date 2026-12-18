// A card's CUDA architecture from its name, and what the home screen presumes from it (cuda_arch.cpp).
#pragma once

#include <string>
#include <string_view>

namespace kirari::app::play {

// The architecture deduced from the card's name ("NVIDIA GeForce RTX 4050 Laptop GPU": sm89); empty if
// unknown.
std::string cuda_arch_from_name(std::string_view gpu_name);

// The home screen's presumption, without a loaded engine, read from the generations table
// (nvidia_generations.h): the native SPAN (Quality level, native FP16).
bool span_native_presumed(std::string_view gpu_name);

}  // namespace kirari::app::play
