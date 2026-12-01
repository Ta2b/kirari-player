#include "gpu/cuda/backend/trt_capture_calls.h"

#include <array>
#include <string>
#include <type_traits>
#include <vector>

#include <catch2/catch_test_macros.hpp>

namespace kirari::gpu::cuda {
namespace {

using Result = std::expected<void, Refusal>;

struct FakeCall {
  CaptureSignature key;
  TrtCaptureResidency::Token token;
  std::vector<std::string>* actions = nullptr;
  bool bad_warm = false;
  bool bad_capture = false;

  const CaptureSignature& signature() const { return key; }
  Result warm() {
    actions->push_back("warm");
    if (bad_warm) return refuse(RefusalCode::VendorCallFailed, "warm refusé");
    return {};
  }
  void prove_idle() { actions->push_back("fin"); }
  Result arm_capture() {
    actions->push_back("arm");
    return {};
  }
  Result capture() {
    actions->push_back("capture");
    if (bad_capture) return refuse(RefusalCode::DeviceLost, "appareil perdu");
    return {};
  }
};

static_assert(!std::is_copy_constructible_v<TrtCaptureResidency::Token>);
static_assert(std::is_nothrow_move_constructible_v<TrtCaptureResidency::Token>);

CaptureSignature key(const void* owner, std::uintptr_t address) {
  static int stream, arena, memory;
  const Tensor in{.type = TensorType::F16, .shape = {{1, 3, 8, 8}}, .handle = address};
  const Tensor out{.type = TensorType::F16, .shape = {{1, 3, 8, 8}}, .handle = address + 4096};
  return *CaptureSignature::make(owner, &stream, &arena, &memory, 1, std::span(&in, 1), std::span(&out, 1));
}

struct Rig {
  TrtCaptureResidency resident;
  std::vector<std::string> actions;
  CapturedCalls<FakeCall> calls;
  bool fail_warm = false, fail_capture = false;
  std::optional<CaptureDenial> refuse_prepare;

  auto prepare(const CaptureSignature& sig) -> std::expected<FakeCall, CaptureDenial> {
    actions.push_back("prepare");
    if (refuse_prepare) return std::unexpected(*refuse_prepare);
    auto token = resident.try_acquire();
    if (!token)
      return std::unexpected(
          CaptureDenial{CaptureDeny::Saturated, {RefusalCode::GpuMemoryExhausted, "huit capsules"}});
    return FakeCall{sig, std::move(*token), &actions, fail_warm, fail_capture};
  }
  Result direct() {
    actions.push_back("direct");
    return {};
  }
  Result call(CapturedCalls<FakeCall>::Dispatch& dispatch, const CaptureSignature& sig) {
    return dispatch.invoke(sig, [&] { return prepare(sig); }, [&] { return direct(); });
  }
};

}  // namespace

TEST_CASE("Capsule TRT : identité physique et formes des occurrences", "[gpu][trt-capture-calls]") {
  int engine, stream, arena, memory;
  Tensor a{.type = TensorType::F16, .shape = {{1, 3, 8, 8}}, .handle = 256, .offset = 32};
  Tensor b = a;
  b.handle = 288;
  b.offset = 0;
  const auto sign = [&](const Tensor& in, std::uint64_t generation = 1) {
    return CaptureSignature::make(&engine, &stream, &arena, &memory, generation, std::span(&in, 1),
                                  std::span(&a, 1));
  };
  REQUIRE(sign(a));
  REQUIRE(sign(b));
  CHECK(*sign(a) == *sign(b));  // handle+offset : même adresse réelle
  CHECK(*sign(a) != *sign(a, 2));
  b.shape.dims[3] = 16;
  CHECK(*sign(a) != *sign(b));
  b = a;
  b.type = TensorType::F32;
  CHECK(*sign(a) != *sign(b));
  b.handle = UINTPTR_MAX;
  b.offset = 1;
  CHECK_FALSE(sign(b));
  CHECK_FALSE(CaptureSignature::make(&engine, &stream, &arena, &memory, 1, {}, std::span(&a, 1)));
}

TEST_CASE("Capsule TRT : deux occurrences identiques consomment deux jetons du même moteur",
          "[gpu][trt-capture-calls]") {
  int owner;
  Rig rig;
  const auto sig = key(&owner, 256);
  auto warm = rig.calls.dispatch(CaptureMode::Warm);
  REQUIRE(rig.call(warm, sig));
  REQUIRE(rig.call(warm, sig));
  REQUIRE(warm.finish());
  CHECK_FALSE(warm.denied());
  CHECK(rig.resident.resident() == 2);
  CHECK(rig.calls.size() == 2);
  CHECK(rig.calls.holds(&owner));
  CHECK(rig.actions == std::vector<std::string>{"prepare", "warm", "prepare", "warm"});
  rig.actions.clear();
  // La marque warm est encore NotReady : le propriétaire lance un ticket direct sans vider les appels.
  auto direct = rig.calls.dispatch(CaptureMode::Direct);
  REQUIRE(rig.call(direct, sig));
  REQUIRE(rig.call(direct, sig));
  REQUIRE(direct.finish());
  CHECK(rig.resident.resident() == 2);
  auto too_soon = rig.calls.dispatch(CaptureMode::Capture);
  CHECK_FALSE(rig.call(too_soon, sig));
  REQUIRE(rig.calls.arm_after_warm());  // événement warm prouvé prêt, hors BeginCapture
  auto capture = rig.calls.dispatch(CaptureMode::Capture);
  REQUIRE(rig.call(capture, sig));
  REQUIRE(rig.call(capture, sig));
  REQUIRE(capture.finish());
  CHECK(rig.actions ==
        std::vector<std::string>{"direct", "direct", "fin", "fin", "arm", "arm", "capture", "capture"});
  // Le retrait en vol ne rend pas ses jetons. Le propriétaire ne vide qu'après preuve de fin.
  CHECK(rig.resident.resident() == 2);
  rig.calls.release_after_completion();
  CHECK(rig.resident.resident() == 0);
}

TEST_CASE("Capsule TRT : refus d'admission partielle, suffixe direct sans répéter le préfixe",
          "[gpu][trt-capture-calls]") {
  int owner;
  Rig rig;
  std::vector<TrtCaptureResidency::Token> retiring;
  for (std::size_t i = 0; i < TrtCaptureResidency::kCapacity - 1; ++i) {
    auto token = rig.resident.try_acquire();
    REQUIRE(token);
    retiring.push_back(std::move(*token));
  }
  auto warm = rig.calls.dispatch(CaptureMode::Warm);
  REQUIRE(rig.call(warm, key(&owner, 256)));
  REQUIRE(rig.call(warm, key(&owner, 512)));
  CHECK_FALSE(warm.uses_signature());
  REQUIRE(rig.call(warm, key(&owner, 768)));
  REQUIRE(warm.finish());
  REQUIRE(warm.denied());
  CHECK(warm.denied()->kind == CaptureDeny::Saturated);
  CHECK(warm.denied_owner() == &owner);
  CHECK(rig.actions == std::vector<std::string>{"prepare", "warm", "prepare", "direct", "direct"});
  CHECK(rig.resident.resident() == TrtCaptureResidency::kCapacity);
  CHECK_FALSE(rig.resident.try_acquire());
  CHECK_FALSE(rig.calls.arm_after_warm());  // liste incomplète : jamais de capture
  rig.calls.release_after_completion();
  CHECK(rig.resident.resident() == retiring.size());
  auto admitted = rig.resident.try_acquire();
  REQUIRE(admitted);
  CHECK_FALSE(rig.resident.try_acquire());
}

TEST_CASE("Capsule TRT : ordre, identité et cardinalité de la liste sont imposés en capture",
          "[gpu][trt-capture-calls]") {
  int owner, other;
  Rig rig;
  const auto a = key(&owner, 256);
  const auto b = key(&owner, 512);
  auto warm = rig.calls.dispatch(CaptureMode::Warm);
  REQUIRE(rig.call(warm, a));
  REQUIRE(rig.call(warm, b));
  REQUIRE(warm.finish());
  REQUIRE(rig.calls.arm_after_warm());
  rig.actions.clear();
  SECTION("ordre différent") {
    auto capture = rig.calls.dispatch(CaptureMode::Capture);
    CHECK_FALSE(rig.call(capture, b));
    CHECK_FALSE(rig.call(capture, a));  // un refus interdit tout nouveau travail de la passe
    CHECK_FALSE(capture.finish());
    CHECK(rig.actions.empty());
  }
  SECTION("autre moteur aux mêmes adresses") {
    auto capture = rig.calls.dispatch(CaptureMode::Capture);
    CHECK_FALSE(rig.call(capture, key(&other, 256)));
    CHECK_FALSE(capture.finish());
    CHECK(rig.actions.empty());
  }
  SECTION("suffixe manquant") {
    auto capture = rig.calls.dispatch(CaptureMode::Capture);
    REQUIRE(rig.call(capture, a));
    CHECK_FALSE(capture.finish());
    CHECK(rig.actions == std::vector<std::string>{"capture"});
  }
  SECTION("occurrence supplémentaire") {
    auto capture = rig.calls.dispatch(CaptureMode::Capture);
    REQUIRE(rig.call(capture, a));
    REQUIRE(rig.call(capture, b));
    CHECK_FALSE(rig.call(capture, a));
    CHECK_FALSE(capture.finish());
    CHECK(rig.actions == std::vector<std::string>{"capture", "capture"});
  }
  rig.calls.release_after_completion();
}

TEST_CASE("Capsule TRT : premier calcul direct puis nouvelle chauffe, ou refus fatal sans calcul",
          "[gpu][trt-capture-calls]") {
  int owner;
  Rig rig;
  const auto sig = key(&owner, 256);
  SECTION("contexte direct non encore amorcé") {
    rig.refuse_prepare =
        CaptureDenial{CaptureDeny::ColdDirect, {RefusalCode::FeatureUnavailable, "direct froid"}};
    auto warm = rig.calls.dispatch(CaptureMode::Warm);
    REQUIRE(rig.call(warm, sig));
    REQUIRE(warm.finish());
    REQUIRE(warm.denied());
    CHECK(warm.denied()->kind == CaptureDeny::ColdDirect);
    CHECK(rig.actions == std::vector<std::string>{"prepare", "direct"});
    CHECK(rig.calls.size() == 0);
    CHECK(rig.resident.resident() == 0);
    CHECK_FALSE(rig.calls.arm_after_warm());
    rig.calls.release_after_completion();
    rig.refuse_prepare.reset();
    rig.actions.clear();
    auto retry = rig.calls.dispatch(CaptureMode::Warm);
    REQUIRE(rig.call(retry, sig));
    REQUIRE(retry.finish());
    CHECK_FALSE(retry.denied());
    CHECK(rig.actions == std::vector<std::string>{"prepare", "warm"});
  }
  SECTION("admission fatale") {
    rig.refuse_prepare = CaptureDenial{CaptureDeny::Fatal, {RefusalCode::ShapeInvalid, "forme refusée"}};
    auto warm = rig.calls.dispatch(CaptureMode::Warm);
    auto result = rig.call(warm, sig);
    REQUIRE_FALSE(result);
    CHECK(result.error().code == RefusalCode::ShapeInvalid);
    CHECK_FALSE(warm.finish());
    CHECK_FALSE(warm.denied());
    CHECK(rig.actions == std::vector<std::string>{"prepare"});
    CHECK(rig.resident.resident() == 0);
  }
  rig.calls.release_after_completion();
}

TEST_CASE("Capsule TRT : une chaîne CUDA native garde sa liste vide", "[gpu][trt-capture-calls]") {
  Rig rig;
  auto warm = rig.calls.dispatch(CaptureMode::Warm);
  REQUIRE(warm.finish());
  REQUIRE(rig.calls.arm_after_warm());
  auto capture = rig.calls.dispatch(CaptureMode::Capture);
  REQUIRE(capture.finish());
  CHECK(rig.resident.resident() == 0);
  CHECK(rig.calls.size() == 0);
  CHECK(rig.actions.empty());
  rig.calls.release_after_completion();
}

TEST_CASE("Capsule TRT : une erreur de calcul n'est jamais une admission optionnelle",
          "[gpu][trt-capture-calls]") {
  int owner;
  Rig rig;
  const auto sig = key(&owner, 256);
  SECTION("warm échoué") {
    rig.fail_warm = true;
    auto warm = rig.calls.dispatch(CaptureMode::Warm);
    CHECK_FALSE(rig.call(warm, sig));
    CHECK_FALSE(rig.call(warm, sig));
    CHECK_FALSE(warm.finish());
    CHECK_FALSE(warm.denied());
    CHECK_FALSE(rig.calls.arm_after_warm());
    CHECK(rig.actions == std::vector<std::string>{"prepare", "warm"});
    CHECK(rig.resident.resident() == 1);
  }
  SECTION("capture collante") {
    rig.fail_capture = true;
    auto warm = rig.calls.dispatch(CaptureMode::Warm);
    REQUIRE(rig.call(warm, sig));
    REQUIRE(warm.finish());
    REQUIRE(rig.calls.arm_after_warm());
    rig.actions.clear();
    auto capture = rig.calls.dispatch(CaptureMode::Capture);
    auto result = rig.call(capture, sig);
    REQUIRE_FALSE(result);
    CHECK(result.error().code == RefusalCode::DeviceLost);
    CHECK_FALSE(capture.finish());
    CHECK(rig.actions == std::vector<std::string>{"capture"});
  }
  rig.calls.release_after_completion();
}

}  // namespace kirari::gpu::cuda
