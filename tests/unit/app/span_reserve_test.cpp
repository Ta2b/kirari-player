// Les comptes de la réserve des images agrandies d'avance (chain/run/span_reserve.h).
#include "chain/run/span_reserve.h"

#include <catch2/catch_test_macros.hpp>

using kirari::app::play::SpanReserve;

TEST_CASE("Réserve : un emplacement par image, rendu quand la tête la dépasse", "[app][reserve]") {
  SpanReserve r(2);
  const auto a = r.claim(1000, 0);
  REQUIRE(a);
  REQUIRE_FALSE(r.claim(1000, 0));  // déjà tenue
  REQUIRE_FALSE(r.find(1000, 0));   // pas encore prête
  r.ready(*a);
  REQUIRE(r.find(1000, 0) == a);
  REQUIRE_FALSE(r.find(1000, 1));  // autre époque
  const auto b = r.claim(2000, 0);
  REQUIRE(b);
  REQUIRE(r.full());
  REQUIRE_FALSE(r.claim(3000, 0));
  r.release_before(1000, 0);  // la tête lit encore 1000
  REQUIRE(r.used() == 2);
  r.release_before(2000, 0);
  REQUIRE(r.used() == 1);
  REQUIRE_FALSE(r.find(1000, 0));
  REQUIRE(r.claim(3000, 0));
}

TEST_CASE("Réserve : un saut oublie l'époque d'avant, un échec rend sa place", "[app][reserve]") {
  SpanReserve r(3);
  const auto a = r.claim(1000, 0);
  const auto b = r.claim(2000, 0);
  REQUIRE((a && b));
  r.drop(*b);
  REQUIRE(r.used() == 1);
  r.release_before(0, 1);  // nouvelle époque : tout ce qui est d'avant part
  REQUIRE(r.used() == 0);
  r.claim(500, 1);
  r.clear();
  REQUIRE(r.used() == 0);
}
