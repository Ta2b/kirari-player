#include "app/play/engines/gmfss_fallback.h"

#include <expected>
#include <optional>
#include <vector>

#include <catch2/catch_test_macros.hpp>

using namespace kirari;
using namespace kirari::app::play;

TEST_CASE("GMFSS : une variante native refusée reprend les mêmes graphes entiers", "[app][gmfss]") {
  using Result = std::expected<std::optional<int>, Refusal>;
  std::vector<bool> trials;
  int notices = 0;
  const auto attempt = [&](bool native) -> Result {
    trials.push_back(native);
    if (native) return refuse(RefusalCode::ModelMismatch, "parité refusée");
    return 42;
  };
  const auto notice = [&](const Refusal& refused) {
    CHECK(refused.code == RefusalCode::ModelMismatch);
    ++notices;
  };
  const auto loaded = gmfss_with_whole_fallback(true, attempt, notice);
  REQUIRE(loaded);
  CHECK(*loaded == 42);
  CHECK(trials == std::vector{true, false});
  CHECK(notices == 1);
}

TEST_CASE("GMFSS : une préparation arrêtée ne relance pas les graphes entiers", "[app][gmfss]") {
  using Result = std::expected<std::optional<int>, Refusal>;
  for (const Refusal& stopped :
       {Refusal{.code = RefusalCode::Cancelled}, Refusal{.code = RefusalCode::DeviceLost},
        Refusal{.code = RefusalCode::Cancelled, .key = "window.closed"},
        Refusal{.code = RefusalCode::VendorCallFailed, .key = std::string(kWatchNowKey)},
        Refusal{.code = RefusalCode::VendorCallFailed, .key = std::string(kDroppedVideoKey)},
        Refusal{.code = RefusalCode::VendorCallFailed, .key = std::string(kSettingsChangedKey)}}) {
    int attempts = 0;
    const auto loaded = gmfss_with_whole_fallback(
        true,
        [&](bool native) -> Result {
          ++attempts;
          CHECK(native);
          return std::unexpected(stopped);
        },
        [](const Refusal&) { FAIL("repli après interruption"); });
    REQUIRE_FALSE(loaded);
    CHECK(loaded.error().code == stopped.code);
    CHECK(loaded.error().key == stopped.key);
    CHECK(attempts == 1);
  }
}

TEST_CASE("GMFSS : réussite, fermeture et graphe entier ne demandent aucun repli", "[app][gmfss]") {
  using Result = std::expected<std::optional<int>, Refusal>;
  for (const bool native : {true, false}) {
    for (const std::optional<int> value : {std::optional{42}, std::optional<int>{}}) {
      int attempts = 0;
      const auto loaded = gmfss_with_whole_fallback(
          native,
          [&](bool use_native) -> Result {
            ++attempts;
            CHECK(use_native == native);
            return value;
          },
          [](const Refusal&) { FAIL("repli après une réussite ou fermeture"); });
      REQUIRE(loaded);
      CHECK(*loaded == value);
      CHECK(attempts == 1);
    }
  }
}

TEST_CASE("GMFSS : le refus du dernier essai reste celui du graphe entier", "[app][gmfss]") {
  using Result = std::expected<std::optional<int>, Refusal>;
  int attempts = 0;
  const auto loaded = gmfss_with_whole_fallback(
      true,
      [&](bool native) -> Result {
        ++attempts;
        return native ? refuse(RefusalCode::ModelMismatch, "natif")
                      : refuse(RefusalCode::GpuMemoryExhausted, "entier");
      },
      [](const Refusal&) {});
  REQUIRE_FALSE(loaded);
  CHECK(loaded.error().code == RefusalCode::GpuMemoryExhausted);
  CHECK(attempts == 2);
}
