#include "audio/subtitle_offset.h"

#include <cmath>
#include <cstdint>
#include <numbers>
#include <random>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "audio/speech.h"

using namespace kirari::audio;

namespace {

// Un épisode synthétique : un fond de basse continue (la musique), et des « voix » (un son modulé dans la
// bande de la parole) pendant chaque réplique, décalées de shift_us.
std::vector<float> episode(const std::vector<CueSpan>& cues, std::int64_t shift_us, std::int64_t length_us) {
  std::vector<float> mono(static_cast<std::size_t>(length_us * kSpeechRate / 1'000'000));
  std::mt19937 noise(7);
  std::normal_distribution<float> hiss(0.0F, 0.002F);
  for (std::size_t i = 0; i < mono.size(); ++i) {
    const double t = static_cast<double>(i) / kSpeechRate;
    mono[i] = 0.05F * static_cast<float>(std::sin(2.0 * std::numbers::pi * 110.0 * t)) + hiss(noise);
  }
  for (const CueSpan& cue : cues) {
    const auto from = static_cast<std::size_t>((cue.start_us + shift_us) * kSpeechRate / 1'000'000);
    const auto to =
        std::min(mono.size(), static_cast<std::size_t>((cue.end_us + shift_us) * kSpeechRate / 1'000'000));
    for (std::size_t i = from; i < to; ++i) {
      const double t = static_cast<double>(i) / kSpeechRate;
      const double syllables =
          0.5 + 0.5 * std::sin(2.0 * std::numbers::pi * 5.0 * t);  // 5 syllabes par seconde
      mono[i] += static_cast<float>(0.2 * syllables * std::sin(2.0 * std::numbers::pi * 700.0 * t) *
                                    (1.0 + 0.5 * std::sin(2.0 * std::numbers::pi * 1300.0 * t)));
    }
  }
  return mono;
}

std::vector<CueSpan> dialogue() {
  // Des répliques irrégulières, comme un vrai dialogue : sans période qui donnerait deux calages égaux.
  std::vector<CueSpan> cues;
  std::mt19937 pick(3);
  std::uniform_int_distribution<std::int64_t> gap(400'000, 4'000'000);
  std::uniform_int_distribution<std::int64_t> line(800'000, 3'500'000);
  for (std::int64_t at = 2'000'000; at < 170'000'000;) {
    const std::int64_t length = line(pick);
    cues.push_back({.start_us = at, .end_us = at + length});
    at += length + gap(pick);
  }
  return cues;
}

}  // namespace

TEST_CASE("calage des sous-titres : le décalage de la parole retrouvé à 50 ms près (lot 4)",
          "[subtitle_offset]") {
  const std::vector<CueSpan> cues = dialogue();
  for (const std::int64_t shift : {2'370'000LL, -11'840'000LL, 0LL}) {
    const std::vector<float> voice = detect_speech(episode(cues, shift, 180'000'000));
    const auto found = best_offset(voice, cues, 30'000'000);
    REQUIRE(found);
    CHECK(std::llabs(found->offset_us - shift) <= 50'000);
    CHECK(found->strength >= kOffsetMinStrength);
  }
}

TEST_CASE("calage des sous-titres : sans parole, rien n'est sûr", "[subtitle_offset]") {
  const std::vector<CueSpan> cues = dialogue();
  const std::vector<float> voice = detect_speech(episode({}, 0, 180'000'000));
  CHECK_FALSE(best_offset(voice, cues, 30'000'000));
  CHECK_FALSE(best_offset({}, cues, 30'000'000));
  CHECK_FALSE(best_offset(voice, {}, 30'000'000));
}
