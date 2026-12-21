// The output a frame was graded for (graded_outputs.h): after an HDR/SDR switch, a frame graded for SDR is
// tagged SDR, not with the new PQ output (E21-02).
#include "app/play/screen/graded_outputs.h"

#include <catch2/catch_test_macros.hpp>
#include <libplacebo/colorspace.h>

using namespace kirari::app::play;

namespace {

pl_color_space hdr10(float peak) {
  pl_color_space space = pl_color_space_hdr10;
  space.hdr.max_luma = peak;
  return space;
}

pl_color_space sdr() {
  pl_color_space space = pl_color_space_bt709;
  space.transfer = PL_COLOR_TRC_GAMMA22;
  return space;
}

bool same(const pl_color_space& a, const pl_color_space& b) {
  return pl_color_space_equal(&a, &b);
}

}  // namespace

TEST_CASE("graded outputs: a frame graded for SDR stays SDR once the output is PQ", "[app][screen]") {
  GradedOutputs outputs;
  const std::uint32_t for_sdr = outputs.publish(sdr());
  CHECK(for_sdr != 0);
  CHECK(outputs.publish(sdr()) == for_sdr);  // the same output, presentation after presentation
  const std::uint32_t for_pq = outputs.publish(hdr10(1000.0F));
  CHECK(for_pq != for_sdr);
  // The ring still holds frames graded for SDR: tagged SDR, libplacebo converts them to the PQ output.
  CHECK(same(outputs.color_of(for_sdr, hdr10(1000.0F)), sdr()));
  CHECK(same(outputs.color_of(for_pq, hdr10(1000.0F)), hdr10(1000.0F)));
  // A new peak is another output.
  CHECK(outputs.publish(hdr10(600.0F)) != for_pq);
  // Back to SDR: a new serial, the older ones still read.
  const std::uint32_t again = outputs.publish(sdr());
  CHECK(again != for_sdr);
  CHECK(same(outputs.color_of(for_pq, sdr()), hdr10(1000.0F)));
}

TEST_CASE("graded outputs: a serial no longer kept falls back on the current output", "[app][screen]") {
  GradedOutputs outputs;
  const std::uint32_t first = outputs.publish(sdr());
  for (int i = 0; i < 20; ++i) outputs.publish(hdr10(static_cast<float>(400 + (i * 10))));
  CHECK(same(outputs.color_of(first, hdr10(1000.0F)), hdr10(1000.0F)));
  CHECK(same(outputs.color_of(0, hdr10(1000.0F)), hdr10(1000.0F)));
}
