#include "gpu/cuda/backend/fused_capture_policy.h"

#include <array>

#include <catch2/catch_test_macros.hpp>

#include "gpu/graph_book.h"

namespace kirari::gpu::cuda {

TEST_CASE("Capture composée : seulement la plus ancienne détentrice du moteur saturé",
          "[gpu][fused-capture-policy]") {
  const std::array candidates{
      CaptureVictim{.index = 0, .last_used = 1, .holds_owner = false},
      CaptureVictim{.index = 1, .last_used = 5, .holds_owner = true, .retiring = true},
      CaptureVictim{.index = 2, .last_used = 97, .holds_owner = true},
      CaptureVictim{.index = 3, .last_used = 20, .holds_owner = true},
      CaptureVictim{.index = 4, .last_used = 15, .holds_owner = true},
  };
  CHECK(oldest_stale_capture(candidates, 100) == 4);
  // Une boucle active de clés ou une seule clé encore en retrait ne permet pas de rendre un jeton.
  CHECK_FALSE(oldest_stale_capture(std::span(candidates).first(3), 100));
  CHECK_FALSE(oldest_stale_capture(std::span(candidates).subspan(2, 1), 97 + kFusedCaptureStaleAfter));
  CHECK(oldest_stale_capture(std::span(candidates).subspan(2, 1), 98 + kFusedCaptureStaleAfter) == 2);
}

TEST_CASE("Capture composée : temporisation de saturation locale, réessai sans couper le hit prêt",
          "[gpu][fused-capture-policy]") {
  GraphBook<int> book(64, 3);
  REQUIRE(book.next(1).step == GraphStep::Warm);
  REQUIRE(book.next(1).step == GraphStep::Capture);
  book.captured(true);
  const auto other = book.next(2);
  REQUIRE(other.step == GraphStep::Warm);
  book.defer_warm(other.index, "jetons en retrait", 4);
  CHECK(book.next(2).step == GraphStep::Direct);
  CHECK(book.next(1).step == GraphStep::Replay);
  CHECK(book.next(2).step == GraphStep::Direct);
  CHECK(book.next(2).step == GraphStep::Warm);
  CHECK(book.counters().preparation_failures == 1);
  CHECK(book.counters().capture_failures == 0);
  CHECK_FALSE(book.off());
}

}  // namespace kirari::gpu::cuda
