// L'opening commun à deux épisodes, retrouvé par empreinte audio : un même passage de 90 s placé à des
// instants différents, entre des sons sans rapport, avec un gain et un bruit différents dans le second.
#include "audio/common_passage.h"

#include <cstdint>
#include <random>
#include <stop_token>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

using namespace kirari::audio;

namespace {

// Un son de seconds secondes : des notes au hasard (graine seed), comme une musique sans rapport.
std::vector<float> notes(double seconds, std::uint32_t seed) {
  std::mt19937 random(seed);
  std::uniform_real_distribution<double> pitch(200.0, 1800.0);
  const auto count = static_cast<std::size_t>(seconds * kFingerprintRate);
  std::vector<float> out(count);
  const std::size_t note = kFingerprintRate / 4;  // 250 ms par note
  double f1 = 0.0, f2 = 0.0;
  for (std::size_t i = 0; i < count; ++i) {
    if (i % note == 0) {
      f1 = pitch(random);
      f2 = pitch(random);
    }
    const double t = static_cast<double>(i) / kFingerprintRate;
    out[i] = static_cast<float>(0.3 * std::sin(2.0 * 3.14159265 * f1 * t) +
                                0.2 * std::sin(2.0 * 3.14159265 * f2 * t));
  }
  return out;
}

std::vector<float> silence(double seconds) {
  return std::vector<float>(static_cast<std::size_t>(seconds * kFingerprintRate), 0.0F);
}

void append(std::vector<float>& to, const std::vector<float>& part, float gain = 1.0F) {
  for (const float s : part) to.push_back(s * gain);
}

}  // namespace

TEST_CASE("l'opening commun à deux épisodes est retrouvé, à des instants différents", "[audio][passage]") {
  const std::vector<float> theme = notes(90.0, 7);
  std::vector<float> first;
  append(first, notes(30.0, 1));
  append(first, silence(0.5));
  append(first, theme);
  append(first, silence(0.5));
  append(first, notes(60.0, 2));
  std::vector<float> second;
  append(second, notes(50.0, 3));
  append(second, silence(0.5));
  append(second, theme, 0.7F);
  append(second, silence(0.5));
  append(second, notes(40.0, 4));
  std::mt19937 random(9);
  std::normal_distribution<float> hiss(0.0F, 0.01F);
  for (float& s : second) s += hiss(random);

  const auto passage = longest_common_passage(fingerprint(first), fingerprint(second));
  REQUIRE(passage);
  CHECK(passage->a_start == Catch::Approx(30.5).margin(0.6));
  CHECK(passage->a_end == Catch::Approx(120.5).margin(0.6));
  CHECK(passage->b_start == Catch::Approx(50.5).margin(0.6));
  CHECK(passage->b_end == Catch::Approx(140.5).margin(0.6));
}

TEST_CASE("deux épisodes sans passage commun n'en donnent pas", "[audio][passage]") {
  const auto passage = longest_common_passage(fingerprint(notes(120.0, 11)), fingerprint(notes(120.0, 12)));
  CHECK_FALSE(passage);
}

TEST_CASE("un passage commun trop court n'est pas un générique", "[audio][passage]") {
  const std::vector<float> jingle = notes(8.0, 5);
  std::vector<float> first = notes(40.0, 1);
  append(first, jingle);
  append(first, notes(40.0, 2));
  std::vector<float> second = notes(20.0, 3);
  append(second, jingle);
  append(second, notes(40.0, 4));
  CHECK_FALSE(longest_common_passage(fingerprint(first), fingerprint(second)));
}

TEST_CASE("deux silences numériques ne font pas un passage commun", "[audio][passage]") {
  std::vector<float> first = notes(30.0, 21);
  append(first, silence(40.0));
  append(first, notes(30.0, 22));
  std::vector<float> second = notes(50.0, 23);
  append(second, silence(40.0));
  append(second, notes(20.0, 24));
  CHECK_FALSE(longest_common_passage(fingerprint(first), fingerprint(second)));
}

TEST_CASE("la recherche du passage commun s'arrête sur demande", "[audio][passage]") {
  const std::vector<float> theme = notes(60.0, 7);
  std::stop_source stop;
  stop.request_stop();
  CHECK_FALSE(longest_common_passage(fingerprint(theme), fingerprint(theme), {}, stop.get_token()));
}

TEST_CASE("le bord se pose sur la trame la plus silencieuse, même quand c'est le bord lui-même",
          "[audio][passage]") {
  // 60 s d'empreintes opposées bit à bit, sauf 30 s communes : le passage finit juste sur une trame à
  // -100 dBFS, suivie à 5 trames d'une autre à -50 dBFS, plus bruyante, qui ne doit pas la remplacer.
  std::mt19937 random(7);
  const auto frames = static_cast<long>(60.0 / kFingerprintFrameS);
  const auto first = static_cast<long>(15.0 / kFingerprintFrameS);
  const auto last = static_cast<long>(45.0 / kFingerprintFrameS);
  Fingerprint a;
  Fingerprint b;
  for (long i = 0; i < frames; ++i) {
    const auto bits = static_cast<std::uint32_t>(random());
    a.bits.push_back(bits);
    b.bits.push_back(i >= first && i < last ? bits : ~bits);
  }
  a.loudness.assign(static_cast<std::size_t>(frames), -20.0F);
  b.loudness = a.loudness;
  a.loudness[static_cast<std::size_t>(last)] = -100.0F;
  a.loudness[static_cast<std::size_t>(last + 5)] = -50.0F;
  const auto passage = longest_common_passage(a, b, {}, {});
  REQUIRE(passage);
  CHECK(passage->a_start == Catch::Approx(static_cast<double>(first) * kFingerprintFrameS));
  CHECK(passage->a_end == Catch::Approx(static_cast<double>(last) * kFingerprintFrameS));
}
