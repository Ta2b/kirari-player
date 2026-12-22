#include "gpu/nvidia/verdict/fused_trial_refusal.h"

#include <memory>

#include <catch2/catch_test_macros.hpp>

namespace kirari::gpu::cuda {

TEST_CASE("Composite trial: the drain never downgrades a DeviceLost", "[gpu][fused-trial-refusal]") {
  using Outcome = std::expected<std::string, Refusal>;
  using Result = std::expected<void, Refusal>;
  auto initial = fused_trial::finish_outcome(Outcome(refuse(RefusalCode::DeviceLost, "compute")),
                                             Result(refuse(RefusalCode::VendorCallFailed, "drain")));
  REQUIRE_FALSE(initial);
  CHECK(initial.error().code == RefusalCode::DeviceLost);
  CHECK(initial.error().detail.find("compute") != std::string::npos);
  CHECK(initial.error().detail.find("drain") != std::string::npos);

  auto unproven = fused_trial::finish_outcome(Outcome(refuse(RefusalCode::FormatUnsupported, "quality")),
                                              Result(refuse(RefusalCode::DeviceLost, "end not proven")));
  REQUIRE_FALSE(unproven);
  CHECK(unproven.error().code == RefusalCode::DeviceLost);
  CHECK(unproven.error().detail.find("quality") != std::string::npos);
  CHECK(unproven.error().detail.find("end not proven") != std::string::npos);
}

TEST_CASE("Composite trial: success moved only if the end is proven", "[gpu][fused-trial-refusal]") {
  using Outcome = std::expected<std::unique_ptr<int>, Refusal>;
  using Result = std::expected<void, Refusal>;
  auto ok = fused_trial::finish_outcome(Outcome(std::make_unique<int>(42)), Result{});
  REQUIRE(ok);
  CHECK(**ok == 42);
  auto local = fused_trial::finish_outcome(Outcome(std::make_unique<int>(42)),
                                           Result(refuse(RefusalCode::VendorCallFailed, "context refused")));
  REQUIRE_FALSE(local);
  CHECK(local.error().code == RefusalCode::VendorCallFailed);
  CHECK(fused_trial::finish_outcome(Result{}, Result{}));
  CHECK_FALSE(fused_trial::finish_outcome(Result(refuse(RefusalCode::IoFailed, "file")), Result{}));
}

TEST_CASE("Composite trial: cancellation or lost device prevails over a local refusal",
          "[gpu][fused-trial-refusal]") {
  using Outcome = std::expected<std::string, Refusal>;
  using Result = std::expected<void, Refusal>;
  auto cancelled = fused_trial::finish_outcome(Outcome(refuse(RefusalCode::Cancelled, "trial cancelled")),
                                               Result(refuse(RefusalCode::VendorCallFailed, "drain")));
  REQUIRE_FALSE(cancelled);
  CHECK(cancelled.error().code == RefusalCode::Cancelled);
  auto lost = fused_trial::finish_outcome(Outcome(refuse(RefusalCode::Cancelled, "trial cancelled")),
                                          Result(refuse(RefusalCode::DeviceLost, "end not proven")));
  REQUIRE_FALSE(lost);
  CHECK(lost.error().code == RefusalCode::DeviceLost);
  auto cleanup_cancelled =
      fused_trial::finish_outcome(Outcome(refuse(RefusalCode::FormatUnsupported, "quality")),
                                  Result(refuse(RefusalCode::Cancelled, "drain")));
  REQUIRE_FALSE(cleanup_cancelled);
  CHECK(cleanup_cancelled.error().code == RefusalCode::Cancelled);
}

}  // namespace kirari::gpu::cuda
