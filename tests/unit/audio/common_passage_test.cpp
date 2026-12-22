// The opening common to two episodes, found by audio fingerprint: the same 90 s passage placed at different
// instants, between unrelated sounds, with a different gain and noise in the second.
#include "audio/common_passage.h"

#include <cstdint>
#include <random>
#include <stop_token>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

using namespace kirari::audio;

namespace {

// A sound of seconds seconds: random notes (seed seed), like unrelated music.
std::vector<float> notes(double seconds, std::uint32_t seed) {
  std::mt19937 random(seed);
  std::uniform_real_distribution<double> pitch(200.0, 1800.0);
  const auto count = static_cast<std::size_t>(seconds * kFingerprintRate);
  std::vector<float> out(count);
  const std::size_t note = kFingerprintRate / 4;  // 250 ms per note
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

TEST_CASE("the opening shared by two episodes is found, at different instants", "[audio][passage]") {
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

TEST_CASE("two episodes without a common passage give none", "[audio][passage]") {
  const auto passage = longest_common_passage(fingerprint(notes(120.0, 11)), fingerprint(notes(120.0, 12)));
  CHECK_FALSE(passage);
}

TEST_CASE("a common passage that is too short is not a credits sequence", "[audio][passage]") {
  const std::vector<float> jingle = notes(8.0, 5);
  std::vector<float> first = notes(40.0, 1);
  append(first, jingle);
  append(first, notes(40.0, 2));
  std::vector<float> second = notes(20.0, 3);
  append(second, jingle);
  append(second, notes(40.0, 4));
  CHECK_FALSE(longest_common_passage(fingerprint(first), fingerprint(second)));
}

TEST_CASE("two digital silences do not make a common passage", "[audio][passage]") {
  std::vector<float> first = notes(30.0, 21);
  append(first, silence(40.0));
  append(first, notes(30.0, 22));
  std::vector<float> second = notes(50.0, 23);
  append(second, silence(40.0));
  append(second, notes(20.0, 24));
  CHECK_FALSE(longest_common_passage(fingerprint(first), fingerprint(second)));
}

TEST_CASE("the search for the common passage stops on request", "[audio][passage]") {
  const std::vector<float> theme = notes(60.0, 7);
  std::stop_source stop;
  stop.request_stop();
  CHECK_FALSE(longest_common_passage(fingerprint(theme), fingerprint(theme), {}, stop.get_token()));
}

TEST_CASE("the edge lands on the quietest frame, even when it is the edge itself", "[audio][passage]") {
  // 60 s of bitwise opposite fingerprints, except 30 shared seconds: the passage ends right on a frame at
  // -100 dBFS, followed 5 frames later by another at -50 dBFS, noisier, which must not replace it.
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

// Fingerprints built by hand, without the blur of real ones: A and B of 3000 random frames, A[1000, 2000)
// copied into B from 500 or `to` (about 32 s), -20 dB everywhere; B cut to `frames`.
namespace {

struct Copied {
  Fingerprint a, b;
  explicit Copied(long to = 500, long frames = 3000) {
    std::mt19937 random(7);
    for (Fingerprint* f : {&a, &b}) {
      f->bits.resize(3000);
      for (auto& v : f->bits) v = static_cast<std::uint32_t>(random());
      f->loudness.assign(3000, -20.0F);
    }
    for (long i = 0; i < 1000; ++i)
      b.bits[static_cast<std::size_t>(to + i)] = a.bits[static_cast<std::size_t>(1000 + i)];
    b.bits.resize(static_cast<std::size_t>(frames));
    b.loudness.resize(static_cast<std::size_t>(frames));
  }
};

double at(long frame) {
  return static_cast<double>(frame) * kFingerprintFrameS;
}

}  // namespace

// Alignment on the neighboring silence, to the frame.
TEST_CASE("Passage: the start snaps to a silence ten frames before", "[audio][passage]") {
  Copied p;
  p.a.loudness[990] = -70.0F;  // outside the passage, 0.32 s from its start
  const auto got = longest_common_passage(p.a, p.b);
  REQUIRE(got);
  CHECK(got->a_start == Catch::Approx(at(990)));
  CHECK(got->b_start == Catch::Approx(at(490)));
  CHECK(got->a_end == Catch::Approx(at(2000)));  // no silence near the end: the edge stays
}

// The silence of A before the passage has nothing in front of it in B, which starts with the passage.
TEST_CASE("Passage: the start stays in the other episode", "[audio][passage]") {
  Copied p(5);
  p.a.loudness[990] = -70.0F;  // ten frames before the passage, only five in B
  const auto got = longest_common_passage(p.a, p.b);
  REQUIRE(got);
  CHECK(got->a_start == Catch::Approx(at(1000)));
  CHECK(got->b_start == Catch::Approx(at(5)));

  p.a.loudness[997] = -60.0F;  // a silence both episodes have
  const auto near = longest_common_passage(p.a, p.b);
  REQUIRE(near);
  CHECK(near->a_start == Catch::Approx(at(997)));
  CHECK(near->b_start == Catch::Approx(at(2)));
}

TEST_CASE("Passage: the end stays in the other episode", "[audio][passage]") {
  Copied p(500, 1504);          // B ends four frames after the passage
  p.a.loudness[2010] = -70.0F;  // ten frames after it
  const auto got = longest_common_passage(p.a, p.b);
  REQUIRE(got);
  CHECK(got->a_end == Catch::Approx(at(2000)));
  CHECK(got->b_end == Catch::Approx(at(1500)));
}

// An edge already on the lowest silence is not moved toward a louder frame.
TEST_CASE("Passage: an edge at the lowest silence stays there", "[audio][passage]") {
  Copied p;
  p.a.loudness[2000] = -90.0F;  // the frame right after the passage: true silence
  p.a.loudness[2005] = -50.0F;  // further, just under the threshold
  const auto got = longest_common_passage(p.a, p.b);
  REQUIRE(got);
  CHECK(got->a_end == Catch::Approx(at(2000)));
}
