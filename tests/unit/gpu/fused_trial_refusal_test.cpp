#include "gpu/nvidia/verdict/fused_trial_refusal.h"

#include <memory>

#include <catch2/catch_test_macros.hpp>

namespace kirari::gpu::cuda {

TEST_CASE("Essai composé : un indice fautif n'est oublié que sur un refus récupérable et drainé",
          "[gpu][fused-trial-refusal]") {
  CHECK(fused_trial::may_discard_hint(RefusalCode::FormatUnsupported, true, true));
  CHECK_FALSE(fused_trial::may_discard_hint(RefusalCode::FormatUnsupported, false, true));
  CHECK_FALSE(fused_trial::may_discard_hint(RefusalCode::FormatUnsupported, true, false));
  CHECK_FALSE(fused_trial::may_discard_hint(RefusalCode::DeviceLost, true, true));
  CHECK_FALSE(fused_trial::may_discard_hint(RefusalCode::Cancelled, true, true));
}

TEST_CASE("Essai composé : le drainage ne déclassifie jamais un DeviceLost", "[gpu][fused-trial-refusal]") {
  using Outcome = std::expected<std::string, Refusal>;
  using Result = std::expected<void, Refusal>;
  auto initial = fused_trial::finish_outcome(Outcome(refuse(RefusalCode::DeviceLost, "calcul")),
                                             Result(refuse(RefusalCode::VendorCallFailed, "drain")));
  REQUIRE_FALSE(initial);
  CHECK(initial.error().code == RefusalCode::DeviceLost);
  CHECK(initial.error().detail.find("calcul") != std::string::npos);
  CHECK(initial.error().detail.find("drain") != std::string::npos);

  auto unproven = fused_trial::finish_outcome(Outcome(refuse(RefusalCode::FormatUnsupported, "qualité")),
                                              Result(refuse(RefusalCode::DeviceLost, "fin non prouvée")));
  REQUIRE_FALSE(unproven);
  CHECK(unproven.error().code == RefusalCode::DeviceLost);
  CHECK(unproven.error().detail.find("qualité") != std::string::npos);
  CHECK(unproven.error().detail.find("fin non prouvée") != std::string::npos);
}

TEST_CASE("Essai composé : succès déplacé seulement si la fin est prouvée", "[gpu][fused-trial-refusal]") {
  using Outcome = std::expected<std::unique_ptr<int>, Refusal>;
  using Result = std::expected<void, Refusal>;
  auto ok = fused_trial::finish_outcome(Outcome(std::make_unique<int>(42)), Result{});
  REQUIRE(ok);
  CHECK(**ok == 42);
  auto local = fused_trial::finish_outcome(Outcome(std::make_unique<int>(42)),
                                           Result(refuse(RefusalCode::VendorCallFailed, "contexte refusé")));
  REQUIRE_FALSE(local);
  CHECK(local.error().code == RefusalCode::VendorCallFailed);
  CHECK(fused_trial::finish_outcome(Result{}, Result{}));
  CHECK_FALSE(fused_trial::finish_outcome(Result(refuse(RefusalCode::IoFailed, "fichier")), Result{}));
}

TEST_CASE("Essai composé : repli sur le moteur seulement après drain propre et sans perte appareil",
          "[gpu][fused-trial-refusal]") {
  CHECK(fused_trial::may_fallback(RefusalCode::FormatUnsupported, true));
  CHECK_FALSE(fused_trial::may_fallback(RefusalCode::FormatUnsupported, false));
  CHECK_FALSE(fused_trial::may_fallback(RefusalCode::DeviceLost, true));
  CHECK_FALSE(fused_trial::may_fallback(RefusalCode::DeviceLost, false));
  CHECK_FALSE(fused_trial::may_fallback(RefusalCode::Cancelled, true));
  CHECK_FALSE(fused_trial::may_fallback(RefusalCode::Cancelled, false));
}

TEST_CASE("Essai composé : annulation ou appareil perdu prime sur un refus local",
          "[gpu][fused-trial-refusal]") {
  using Outcome = std::expected<std::string, Refusal>;
  using Result = std::expected<void, Refusal>;
  auto cancelled = fused_trial::finish_outcome(Outcome(refuse(RefusalCode::Cancelled, "essai annulé")),
                                               Result(refuse(RefusalCode::VendorCallFailed, "drain")));
  REQUIRE_FALSE(cancelled);
  CHECK(cancelled.error().code == RefusalCode::Cancelled);
  auto lost = fused_trial::finish_outcome(Outcome(refuse(RefusalCode::Cancelled, "essai annulé")),
                                          Result(refuse(RefusalCode::DeviceLost, "fin non prouvée")));
  REQUIRE_FALSE(lost);
  CHECK(lost.error().code == RefusalCode::DeviceLost);
  auto cleanup_cancelled =
      fused_trial::finish_outcome(Outcome(refuse(RefusalCode::FormatUnsupported, "qualité")),
                                  Result(refuse(RefusalCode::Cancelled, "drain")));
  REQUIRE_FALSE(cleanup_cancelled);
  CHECK(cleanup_cancelled.error().code == RefusalCode::Cancelled);
}

}  // namespace kirari::gpu::cuda
