// Où l'on parle dans un audio : une note de voix par trame de 10 ms, pour caler des sous-titres sur la parole
// (subtitle_offset.h). Sans modèle : la parole module son énergie au rythme des syllabes (2 à 8 Hz), la
// musique et les bruits tenus beaucoup moins (Scheirer et Slaney, « Construction and evaluation of a robust
// multifeature speech/music discriminator », ICASSP 1997 : la modulation à 4 Hz). Mesuré sur Sintel (Blender,
// 2010, sous-titres fr) : l'énergie seule de la bande de la voix tombait plus souvent hors des répliques que
// dedans (la musique y est plus forte que les voix), la modulation y discerne les répliques (aire sous la
// courbe ROC 0,72 contre 0,36).
#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace kirari::audio {

inline constexpr int kSpeechRate = 8'000;               // Hz : le mono attendu
inline constexpr int kSpeechFrame = kSpeechRate / 100;  // échantillons par trame : 10 ms
inline constexpr std::int64_t kSpeechFrameUs = 10'000;
inline constexpr std::size_t kSpeechBands = 8;  // de 150 à 3 800 Hz, en progression géométrique

class SpeechDetector {
 public:
  SpeechDetector();
  // Le signal à la suite, en morceaux de toute taille.
  void feed(std::span<const float> mono);
  // Une note par trame entière reçue, de −0,5 (la moins parlée du fichier) à +0,5 : son rang dans le
  // fichier, qui ne dépend ni du volume ni du mixage.
  std::vector<float> finish() const;

 private:
  struct Biquad {
    float b0 = 1.0F, b1 = 0.0F, b2 = 0.0F, a1 = 0.0F, a2 = 0.0F;
    float z1 = 0.0F, z2 = 0.0F;
    float step(float x);
  };
  std::array<Biquad, kSpeechBands> bands_;
  std::array<double, kSpeechBands> sums_{};
  int filled_ = 0;
  std::vector<std::array<float, kSpeechBands>> log_energy_;  // par trame
};

// La note d'un signal entier (les tests, un morceau court).
std::vector<float> detect_speech(std::span<const float> mono);

}  // namespace kirari::audio
