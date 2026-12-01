// Résultat du témoin TensorRT 11.3 de calibration-sparse-v1, explicitement rouge au plancher de 73 dB.
// Ces bornes fixées avant la construction du candidat restent inchangées ; elles ne certifient pas le témoin.
#pragma once
#include <array>
#include <string_view>
namespace gmfss_split_bounds {
inline constexpr std::string_view compressed_sha =
    "39f24411e28d4423d0d651f8ba25fba28a729b406893749a1f3009910992c135";
inline constexpr std::string_view oracle_sha =
    "9792ec509781329280af30ffe816d0a04fe82db88269c2de6ac52dfd29f6153c";
inline constexpr std::array<double, 3> psnr{69.7045104608717, 71.89993344795458, 69.53840647119793};
inline constexpr double maximum = 0.003895878791809082;
inline constexpr double p99 = 0.0006896555423736572;
}  // namespace gmfss_split_bounds
