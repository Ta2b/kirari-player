// Where people speak in an audio: a voice score per 10 ms frame, to align subtitles on speech
// (subtitle_offset.h). Without a model: speech modulates its energy at the syllable rate (2 to 8 Hz), music
// and sustained noises much less (Scheirer and Slaney, "Construction and evaluation of a robust multifeature
// speech/music discriminator", ICASSP 1997: the 4 Hz modulation). Measured on Sintel (Blender, 2010, French
// subtitles): the energy of the voice band alone fell more often outside the lines than inside (the music
// there is louder than the voices), the modulation distinguishes the lines (area under the ROC curve 0.72
// against 0.36).
#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace kirari::audio {

inline constexpr int kSpeechRate = 8'000;               // Hz: the expected mono
inline constexpr int kSpeechFrame = kSpeechRate / 100;  // samples per frame: 10 ms
inline constexpr std::int64_t kSpeechFrameUs = 10'000;
inline constexpr std::size_t kSpeechBands = 8;  // from 150 to 3,800 Hz, in geometric progression

class SpeechDetector {
 public:
  SpeechDetector();
  // The signal in sequence, in chunks of any size.
  void feed(std::span<const float> mono);
  // One score per whole frame received, from −0.5 (the least spoken of the file) to +0.5: its rank in the
  // file, which depends neither on volume nor on mix.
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
  std::vector<std::array<float, kSpeechBands>> log_energy_;  // per frame
};

// The score of a whole signal (the tests, a short chunk).
std::vector<float> detect_speech(std::span<const float> mono);

}  // namespace kirari::audio
