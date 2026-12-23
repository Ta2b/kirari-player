// The FNV-1a of the project against the vectors its authors publish (draft-eastlake-fnv).
#include "core/fnv1a.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

#include <catch2/catch_test_macros.hpp>

using namespace kirari::core;

namespace {

std::uint64_t of(const std::string& text, std::uint64_t hash = kFnv1aBasis) {
  return fnv1a(std::as_bytes(std::span(text)), hash);
}

}  // namespace

TEST_CASE("FNV-1a: the published values", "[fnv1a]") {
  CHECK(of("") == 0xCBF29CE484222325ULL);
  CHECK(of("a") == 0xAF63DC4C8601EC8CULL);
  CHECK(of("foobar") == 0x85944171F73967E8ULL);
}

TEST_CASE("FNV-1a: in several pieces, the value of the whole", "[fnv1a]") {
  CHECK(of("bar", of("foo")) == of("foobar"));
  CHECK(fnv1a_step(of("fooba"), std::uint64_t{'r'}) == of("foobar"));
}
