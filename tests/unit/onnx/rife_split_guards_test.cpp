// Les garde-fous de la découpe de RIFE contre un graphe qui lui ressemble sans être le même : Resize avec
// antialias (C04-02).
#include <catch2/catch_test_macros.hpp>

#include "onnx/rife_split.h"
#include "rife_fake.h"

namespace kirari::onnx {
namespace {

TEST_CASE("C04-02 : un Resize avec antialias est refusé (RIFE)", "[onnx][rife_fused]") {
  REQUIRE(analyze_rife(fake_rife(Fake{})).has_value());
  Fake filtered;
  filtered.antialias = true;
  CHECK_FALSE(analyze_rife(fake_rife(filtered)).has_value());
}

}  // namespace
}  // namespace kirari::onnx
