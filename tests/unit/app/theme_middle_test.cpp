// Un opening joué tard dans un premier épisode (Komi-san, épisode 1 : à 17 min 30) et tôt dans le suivant :
// les fenêtres de début ne le trouvent pas, le milieu de l'épisode si (theme_search.h).
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "app/play/session/episode_name.h"
#include "app/play/session/theme_search.h"
#include "audio/fingerprint.h"

namespace kirari::app::play {
namespace {

std::vector<float> notes(double seconds, std::uint32_t seed) {
  std::mt19937 random(seed);
  std::uniform_real_distribution<double> pitch(200.0, 1800.0);
  const auto count = static_cast<std::size_t>(seconds * audio::kFingerprintRate);
  std::vector<float> out(count);
  const std::size_t note = audio::kFingerprintRate / 4;
  double f1 = 0.0, f2 = 0.0;
  for (std::size_t i = 0; i < count; ++i) {
    if (i % note == 0) {
      f1 = pitch(random);
      f2 = pitch(random);
    }
    const double t = static_cast<double>(i) / audio::kFingerprintRate;
    out[i] = static_cast<float>(0.3 * std::sin(2.0 * 3.14159265 * f1 * t) +
                                0.2 * std::sin(2.0 * 3.14159265 * f2 * t));
  }
  return out;
}

std::vector<float> joined(std::initializer_list<std::vector<float>> parts) {
  std::vector<float> out;
  for (const auto& part : parts) out.insert(out.end(), part.begin(), part.end());
  return out;
}

constexpr double kSecondUs = 1e6;

}  // namespace

TEST_CASE("Génériques : l'opening joué tard dans un épisode se retrouve dans son milieu",
          "[app][generiques]") {
  const std::vector<float> theme = notes(90.0, 7);
  // Le premier épisode : rien de commun au début, l'opening à 40 s dans son milieu (qui commence à 6 min).
  EpisodeAudio first{.head = audio::fingerprint(notes(120.0, 1)),
                     .tail = {},
                     .tail_from_us = 0,
                     .duration_us = 1500'000'000};
  first.tail_from_us = 1200'000'000;
  const audio::Fingerprint first_middle = audio::fingerprint(joined({notes(40.0, 2), theme, notes(40.0, 3)}));
  // Le second : l'opening à 20 s du début.
  EpisodeAudio second{.head = audio::fingerprint(joined({notes(20.0, 4), theme, notes(30.0, 5)})),
                      .tail = {},
                      .tail_from_us = 1200'000'000,
                      .duration_us = 1500'000'000};
  const audio::Fingerprint second_middle = audio::fingerprint(notes(60.0, 6));

  ThemePair pair = compare_episodes(first, second);
  CHECK_FALSE(pair.first.opening);  // les fenêtres de début seules ne le voient pas
  REQUIRE(complete_from_middle(pair, first, second, first_middle, true));
  CHECK_FALSE(complete_from_middle(pair, first, second, second_middle, false));
  REQUIRE(pair.first.opening);
  REQUIRE(pair.second.opening);
  CHECK(std::abs(static_cast<double>(pair.first.opening->start_us) / kSecondUs - (360.0 + 40.0)) < 2.0);
  CHECK(std::abs(static_cast<double>(pair.second.opening->start_us) / kSecondUs - 20.0) < 2.0);
  CHECK_FALSE(pair.first.ending);  // pas de fin commune : rien d'inventé
}

TEST_CASE("Génériques : le voisin d'un dossier mélangé n'est pas un épisode de la même série",
          "[app][generiques]") {
  CHECK(same_series("/a/[Erai-raws] Komi-san wa Komyushou Desu - 01 [1080p].mkv",
                    "/a/[Erai-raws] Komi-san wa Komyushou Desu - 02 [1080p].mkv"));
  CHECK_FALSE(same_series("/dl/[Erai-raws] Black Clover 2nd Season - 09 [1080p].mkv",
                          "/dl/Chainsaw.Man.The.Movie.Reze.Arc.2025.1080p.DS4K.DUAL.AV1-Sokudo.mkv"));
  CHECK_FALSE(same_series("/dl/[Erai-raws] Black Clover - 09 [1080p].mkv",
                          "/dl/[Erai-raws] Komi-san - 01 [1080p].mkv"));
}

}  // namespace kirari::app::play
