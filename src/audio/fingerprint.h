// Empreinte audio d'un passage, pour retrouver l'opening et l'ending communs à deux épisodes (la méthode du
// plugin Intro Skipper de Jellyfin, avec une empreinte à la Haitsma et Kalker, « A Highly Robust Audio
// Fingerprinting System », ISMIR 2002) : 32 bits par trame de 32 ms, le signe des différences d'énergie
// entre 33 bandes de 300 à 2000 Hz d'une trame à la suivante. Robuste au gain, au codec et au mixage ;
// deux trames du même son diffèrent de quelques bits, deux sons différents d'environ la moitié.
#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace kirari::audio {

inline constexpr int kFingerprintRate = 8'000;  // Hz : le mono attendu par fingerprint()
inline constexpr int kFingerprintHop = 256;     // échantillons entre deux trames : 32 ms
inline constexpr double kFingerprintFrameS = static_cast<double>(kFingerprintHop) / kFingerprintRate;

struct Fingerprint {
  std::vector<std::uint32_t> bits;  // une valeur par trame
  std::vector<float> loudness;      // niveau de la trame, en dBFS (-120 : silence numérique)
};

// L'empreinte d'un signal mono à kFingerprintRate. Moins d'une fenêtre de signal : vide.
Fingerprint fingerprint(std::span<const float> mono);

}  // namespace kirari::audio
