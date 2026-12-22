// The end of an opening of the chain and the change of engine, decided apart from the window (chain_end.h).
#include "app/play/player/chain_end.h"

#include <optional>

#include <catch2/catch_test_macros.hpp>

using namespace kirari;
using namespace kirari::app::play;

TEST_CASE("The end of a video opened on a file closes the player like a quit", "[app][chain_end]") {
  // The window hides and other launches wait: a file handed over during the teardown would be lost.
  CHECK(after_chain(false, false, false, false) == AfterChain::Leaves);
  CHECK(after_chain(false, true, false, false) == AfterChain::Leaves);
  // From the home screen, the end goes back to it; only the user closes.
  CHECK(after_chain(false, false, false, true) == AfterChain::Home);
  CHECK(after_chain(false, true, false, true) == AfterChain::Leaves);
}

TEST_CASE("A reopening and a failure are not a departure", "[app][chain_end]") {
  CHECK(after_chain(true, false, false, false) == AfterChain::Reopens);
  CHECK(after_chain(true, true, false, true) == AfterChain::Reopens);
  // play() brings back to the home screen with the reason, whichever way the video was opened.
  CHECK(after_chain(false, false, true, false) == AfterChain::Fails);
  CHECK(after_chain(false, false, true, true) == AfterChain::Fails);
  CHECK(after_chain(false, true, true, true) == AfterChain::Leaves);
}

TEST_CASE("Another engine rebuilds the preset's chain, the same one keeps it", "[app][chain_end]") {
  constexpr std::optional kCuda = core::EngineId::Cuda;
  constexpr std::optional kVulkan = core::EngineId::Vulkan;
  CHECK(rebuilds_preset(UseEngine{.id = core::EngineId::Vulkan}, kCuda, kVulkan));
  CHECK(rebuilds_preset(UseEngine{.id = core::EngineId::Cuda}, kVulkan, kCuda));  // "Retry" too
  // The chosen engine refused by the card: the one that played still plays.
  CHECK_FALSE(rebuilds_preset(UseEngine{.id = core::EngineId::Cuda}, kVulkan, kVulkan));
  CHECK_FALSE(rebuilds_preset(OpenWizard{}, kCuda, kVulkan));
}
