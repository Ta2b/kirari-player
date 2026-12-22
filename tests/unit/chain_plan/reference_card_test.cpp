// The paths reserved for the reference card (chain/plan/reference_card.h): the RTX 4070 Ti alone receives
// them, by its exact name; a 4070 Ti SUPER, a laptop 4070 Ti or any other card receives none.
#include "chain/plan/reference_card.h"

#include <catch2/catch_test_macros.hpp>

using kirari::app::play::reference_card;
using kirari::app::play::reference_card_trials;

TEST_CASE("Reference card: the exact name of the RTX 4070 Ti only", "[chain_plan][reference_card]") {
  CHECK(reference_card("NVIDIA GeForce RTX 4070 Ti"));
  CHECK_FALSE(reference_card("NVIDIA GeForce RTX 4070 Ti SUPER"));
  CHECK_FALSE(reference_card("NVIDIA GeForce RTX 4070 Ti Laptop GPU"));
  CHECK_FALSE(reference_card("NVIDIA GeForce RTX 4070"));
  CHECK_FALSE(reference_card("NVIDIA GeForce RTX 4090"));
  CHECK_FALSE(reference_card("NVIDIA RTX 4500 Ada Generation"));
  CHECK_FALSE(reference_card(""));
}

TEST_CASE("Reference card: another card receives no reserved trial bit", "[chain_plan][reference_card]") {
  using namespace kirari::gpu;
  for (const int factor : {2, 3, 5}) {
    for (const bool rife : {false, true}) {
      INFO("factor " << factor << ", rife " << rife);
      CHECK(reference_card_trials(false, rife, factor) == 0U);
    }
  }
  CHECK(reference_card_trials(true, true, 3) == (kTrialPackedWarp | kTrialGmfssDirectSplats));
  CHECK(reference_card_trials(true, true, 2) == kTrialGmfssDirectSplats);
  CHECK(reference_card_trials(true, false, 5) == kTrialGmfssDirectSplats);
}
