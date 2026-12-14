// xxHash64 maison contre la bibliothèque de référence : les valeurs attendues viennent de xxhash 4.1.0
// (Python, xxh64_intdigest), une par chemin de l'algorithme (vide, octets seuls, mot de 4, mots de 8, voies
// de 32 octets, graine).
#include "core/xxh64.h"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

using namespace kirari::core;

namespace {

std::uint64_t of(const std::string& text, std::uint64_t seed = 0) {
  return xxh64(std::as_bytes(std::span(text)), seed);
}

}  // namespace

TEST_CASE("xxHash64 : les valeurs de la bibliothèque de référence", "[xxh64]") {
  const std::string sixteen = "0123456789abcdef";
  CHECK(of("") == 0xEF46DB3751D8E999ULL);
  CHECK(of("a") == 0xD24EC4F1A98C6E5BULL);
  CHECK(of("abc") == 0x44BC2CF5AD770999ULL);
  CHECK(of("abcd") == 0xDE0327B0D25D92CCULL);
  CHECK(of("abcdefghijkl") == 0x4B09B7D3A233D4B3ULL);
  CHECK(of(sixteen + sixteen) == 0x642A94958E71E6C5ULL);
  CHECK(of(sixteen + sixteen + "xyz") == 0xE83667402AFE0154ULL);
  CHECK(of(sixteen + sixteen + "xyzw123") == 0xFEEB6063E1926618ULL);
  CHECK(of("abc", 1) == 0xBEA9CA8199328908ULL);
  CHECK(of(sixteen + sixteen + sixteen + sixteen, 0x9E3779B185EBCA87ULL) == 0x1C941EB4E8E41961ULL);

  std::vector<std::byte> bytes;
  for (int round = 0; round < 3; ++round)
    for (int b = 0; b < 256; ++b) bytes.push_back(static_cast<std::byte>(b));
  for (const char c : std::string("kirari")) bytes.push_back(static_cast<std::byte>(c));
  CHECK(xxh64(bytes) == 0x81DE0A6B6D9FBED6ULL);
}

TEST_CASE("xxHash64 : un octet changé ou retiré change la somme", "[xxh64]") {
  std::vector<std::byte> bytes(4099, std::byte{0x5A});
  const std::uint64_t whole = xxh64(bytes);
  bytes[2048] = std::byte{0x5B};
  CHECK(xxh64(bytes) != whole);
  bytes[2048] = std::byte{0x5A};
  CHECK(xxh64(std::span(bytes).first(bytes.size() - 1)) != whole);
}
