// An opening played late in a first episode (Komi-san, episode 1: at 17 min 30) and early in the next: the
// start windows do not find it, the middle of the episode does (theme_search.h).
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <optional>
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

TEST_CASE("Credits: the opening played late in an episode is found in its middle", "[app][credits]") {
  const std::vector<float> theme = notes(90.0, 7);
  // The first episode: nothing in common at the start, the opening 40 s into its middle (which starts at 6
  // min).
  EpisodeAudio first{.head = audio::fingerprint(notes(120.0, 1)),
                     .tail = {},
                     .tail_from_us = 0,
                     .duration_us = 1500'000'000};
  first.tail_from_us = 1200'000'000;
  const audio::Fingerprint first_middle = audio::fingerprint(joined({notes(40.0, 2), theme, notes(40.0, 3)}));
  // The second: the opening 20 s from the start.
  EpisodeAudio second{.head = audio::fingerprint(joined({notes(20.0, 4), theme, notes(30.0, 5)})),
                      .tail = {},
                      .tail_from_us = 1200'000'000,
                      .duration_us = 1500'000'000};
  const audio::Fingerprint second_middle = audio::fingerprint(notes(60.0, 6));

  ThemePair pair = compare_episodes(first, second);
  CHECK_FALSE(pair.first.opening);  // the start windows alone do not see it
  REQUIRE(complete_from_middle(pair, first, second, first_middle, true));
  CHECK_FALSE(complete_from_middle(pair, first, second, second_middle, false));
  REQUIRE(pair.first.opening);
  REQUIRE(pair.second.opening);
  CHECK(std::abs(static_cast<double>(pair.first.opening->start_us) / kSecondUs - (360.0 + 40.0)) < 2.0);
  CHECK(std::abs(static_cast<double>(pair.second.opening->start_us) / kSecondUs - 20.0) < 2.0);
  CHECK_FALSE(pair.first.ending);  // no common ending: nothing invented
}

TEST_CASE("Credits: the neighbour in a mixed folder is not an episode of the same series", "[app][credits]") {
  CHECK(same_series("/a/[Erai-raws] Komi-san wa Komyushou Desu - 01 [1080p].mkv",
                    "/a/[Erai-raws] Komi-san wa Komyushou Desu - 02 [1080p].mkv"));
  CHECK_FALSE(same_series("/dl/[Erai-raws] Black Clover 2nd Season - 09 [1080p].mkv",
                          "/dl/Chainsaw.Man.The.Movie.Reze.Arc.2025.1080p.DS4K.DUAL.AV1-Sokudo.mkv"));
  CHECK_FALSE(same_series("/dl/[Erai-raws] Black Clover - 09 [1080p].mkv",
                          "/dl/[Erai-raws] Komi-san - 01 [1080p].mkv"));
}

TEST_CASE("Credits: the last episode of a series is compared with the one before it", "[app][credits]") {
  const std::filesystem::path last = "/dl/[SubsPlease] Sousou no Frieren - 21 (1080p).mkv";
  const std::filesystem::path before = "/dl/[SubsPlease] Sousou no Frieren - 20 (1080p).mkv";
  const std::filesystem::path after = "/dl/[SubsPlease] Sousou no Frieren - 22 (1080p).mkv";
  const std::filesystem::path other = "/dl/[SubsPlease] Zom 100 - 01 (1080p).mkv";
  CHECK(theme_neighbour(last, other, before) == before);
  CHECK(theme_neighbour(last, after, before) == after);
  CHECK(theme_neighbour(last, std::nullopt, before) == before);
  CHECK_FALSE(theme_neighbour(last, other, std::nullopt));
  CHECK_FALSE(theme_neighbour(last, other, other));
}

}  // namespace kirari::app::play
