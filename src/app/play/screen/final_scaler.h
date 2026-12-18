// The filter that stretches the chain's output to the window, and the debanding of the final composition: the
// two libplacebo settings the screen applies to each frame.
#pragma once

#include <cstdint>
#include <string_view>

namespace kirari::app::play {

enum class FinalScaler : std::uint8_t { Default, EwaLanczos, EwaLanczosSharp };
inline constexpr int kFinalScalerCount = 3;
std::string_view name(FinalScaler scaler);   // "ewa_lanczos", the play.toml key
std::string_view label(FinalScaler scaler);  // "EWA Lanczos", for the menu

}  // namespace kirari::app::play
