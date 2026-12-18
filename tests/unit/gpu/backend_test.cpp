// Backend interface, version 3: a complete backend must be writable against gpu/backend.h and
// gpu/kernel_ops.h, their default values must assume nothing, and the loader must refuse a library of another
// shape before passing it anything.
#include "gpu/backend.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <spdlog/sinks/ringbuffer_sink.h>

#include "core/log.h"
#include "gpu/guarded_backend.h"
#include "gpu/tensor.h"
#include "media/hw_api.h"

using kirari::Refusal;
using kirari::RefusalCode;
using namespace kirari::gpu;

static_assert(kBackendAbi == 80);
// No exception crosses the entry points: under MSVC, an exception leaving an extern "C" function is undefined
// behaviour for the caller.
static_assert(std::is_nothrow_invocable_r_v<int, BackendAbiFn>);
static_assert(std::is_nothrow_invocable_r_v<std::uint64_t, BackendLayoutFn>);
static_assert(std::is_nothrow_invocable_r_v<Backend*, BackendCreateFn, int, const BackendInit*>);
static_assert(std::is_nothrow_invocable_v<BackendDestroyFn, Backend*>);
static_assert(kBackendLayout != 0);
static_assert(std::is_same_v<DeviceUuid, kirari::DeviceUuid>, "un seul type d'UUID d'appareil");
static_assert(std::is_same_v<kirari::media::DeviceUuid, kirari::DeviceUuid>, "media partage le même UUID");
static_assert(std::is_abstract_v<KernelOps> && std::has_virtual_destructor_v<KernelOps>);
static_assert(std::is_abstract_v<TensorBuffer> && std::has_virtual_destructor_v<TensorBuffer>);

namespace {

std::unexpected<Refusal> refuse(RefusalCode code) {
  return std::unexpected(Refusal{code, "factice"});
}

// Dummy kernels: each operation refuses, like a port that has implemented nothing.
class NoKernels final : public KernelOps {
 public:
  std::expected<void, Refusal> ingest(const kirari::DecodedFrame&, const IngestSpec&,
                                      const Tensor&) override {
    return refuse(RefusalCode::FormatUnsupported);
  }
  std::expected<void, Refusal> resample(const Tensor&, kirari::kernels::Filter, const Tensor&) override {
    return refuse(RefusalCode::ShapeInvalid);
  }
  std::expected<void, Refusal> rife_crop(const Tensor&, const Tensor&) override {
    return refuse(RefusalCode::ShapeInvalid);
  }
  std::expected<void, Refusal> warp_blend(const Tensor&, const Tensor&, const Motion&, float,
                                          const Tensor&) override {
    return refuse(RefusalCode::FieldOutOfRange);
  }
  std::expected<void, Refusal> write_ring(const Tensor&, const kirari::RingSlotDesc&,
                                          const RingWrite&) override {
    return refuse(RefusalCode::FormatUnsupported);
  }
};

class HostBuffer final : public TensorBuffer {
 public:
  HostBuffer(TensorType type, const Shape& shape, int& alive)
      : tensor_{.type = type, .shape = shape}, alive_(alive) {
    ++alive_;
  }
  HostBuffer(const HostBuffer&) = delete;
  HostBuffer& operator=(const HostBuffer&) = delete;
  ~HostBuffer() override { --alive_; }
  const Tensor& tensor() const override { return tensor_; }

 private:
  Tensor tensor_;
  int& alive_;
};

class StubBackend final : public Backend {
 public:
  explicit StubBackend(const BackendInit& init) : init_(init) {}

  BackendCaps capabilities() const override { return {.name = "factice"}; }
  DeviceMatch match(const DeviceUuid& render) const override {
    if (init_.render == nullptr) return DeviceMatch::Unknown;
    return render == init_.render->uuid ? DeviceMatch::Same : DeviceMatch::Different;
  }
  std::expected<Artifact, Refusal> build(const ModelSpec&, const ShapeSet&, Progress&) override {
    return refuse(RefusalCode::BuilderFailed);
  }
  std::expected<std::unique_ptr<Engine>, Refusal> load(const Artifact&) override {
    return refuse(RefusalCode::ModelUnavailable);
  }
  std::expected<std::unique_ptr<TensorBuffer>, Refusal> alloc_tensor(TensorType type,
                                                                     const Shape& shape) override {
    for (const std::int64_t dim : shape.dims) {
      if (dim <= 0) return refuse(RefusalCode::ShapeInvalid);
    }
    return std::make_unique<HostBuffer>(type, shape, alive_);
  }
  KernelOps* kernels() override { return &kernels_; }
  std::expected<void, Refusal> enqueue(Engine&, std::span<const Tensor>, std::span<Tensor>) override {
    return refuse(RefusalCode::VendorCallFailed);  // like a refused enqueue
  }
  std::expected<Fence, Refusal> signal() override { return Fence{.handle = 1, .value = ++fence_}; }
  std::expected<void, Refusal> wait(const Fence& fence) override {
    if (fence.value > fence_) return refuse(RefusalCode::FieldOutOfRange);  // never signalled
    return {};
  }

  int alive() const { return alive_; }

 private:
  BackendInit init_;
  NoKernels kernels_;
  int alive_ = 0;
  std::uint64_t fence_ = 0;
};

class NoEngine final : public Engine {
 public:
  std::span<const std::string> input_names() const override { return {}; }
  std::span<const std::string> output_names() const override { return {}; }
};

}  // namespace

TEST_CASE("Backend: BackendInit and IngestSpec assume nothing", "[backend]") {
  const BackendInit init;
  CHECK(init.render == nullptr);
  CHECK(init.cache_dir.empty());
  CHECK_FALSE(init.log);
  CHECK(init.refusal == nullptr);

  const IngestSpec chain;
  CHECK(chain.chroma == kirari::kernels::kChainChromaFilter);
  CHECK(RingWrite{}.wait_value == 0);
  CHECK_FALSE(PairScores{}.identical);
}

TEST_CASE("Backend: a complete backend is written against the interface", "[backend]") {
  kirari::GpuDevice render{.api = kirari::GpuApi::Vulkan, .pci_vendor = kirari::pci::kNvidia};
  render.uuid[0] = 0x42;
  StubBackend backend(BackendInit{.render = &render, .cache_dir = "cache"});

  CHECK(backend.match(render.uuid) == DeviceMatch::Same);
  CHECK(backend.match(DeviceUuid{}) == DeviceMatch::Different);

  auto bad = backend.alloc_tensor(TensorType::F16, Shape{{1, 3, 0, 64}});
  REQUIRE_FALSE(bad);
  CHECK(bad.error().code == RefusalCode::ShapeInvalid);
  {
    auto buffer = backend.alloc_tensor(TensorType::F16, Shape{{1, 3, 64, 64}});
    REQUIRE(buffer);
    CHECK((*buffer)->tensor().shape == Shape{{1, 3, 64, 64}});
    CHECK(backend.alive() == 1);
  }
  CHECK(backend.alive() == 0);  // freed at its destruction

  KernelOps* ops = backend.kernels();
  REQUIRE(ops != nullptr);
  CHECK(ops->resample({}, kirari::kernels::Filter::Area, {}).error().code == RefusalCode::ShapeInvalid);
  // A backend that does not know about lanes: a single one, and use_lane changes nothing.
  CHECK(backend.capabilities().lanes == 1);
  backend.use_lane(Lane::Interpolate);
}

TEST_CASE("Backend: the queue returns its errors as named refusals", "[backend]") {
  StubBackend backend(BackendInit{});
  NoEngine engine;
  auto enqueued = backend.enqueue(engine, {}, {});
  REQUIRE_FALSE(enqueued);
  CHECK(enqueued.error().code == RefusalCode::VendorCallFailed);

  auto fence = backend.signal();
  REQUIRE(fence);
  CHECK(backend.wait(*fence));
  auto never = backend.wait(Fence{.handle = 1, .value = fence->value + 1});
  REQUIRE_FALSE(never);
  CHECK(never.error().code == RefusalCode::FieldOutOfRange);
}

TEST_CASE("Backend: the loader refuses another version or another fingerprint", "[backend]") {
  CHECK(check_backend_abi(kBackendAbi, kBackendLayout));

  const int previous = kBackendAbi - 1;
  auto older = check_backend_abi(previous, kBackendLayout);
  REQUIRE_FALSE(older);
  CHECK(older.error().code == RefusalCode::AbiMismatch);
  CHECK(older.error().detail.find("interface " + std::to_string(previous)) != std::string::npos);

  // Same version, other shape: headers modified without changing kBackendAbi, or another standard library
  // (libc++ against libstdc++, debug CRT).
  auto reshaped = check_backend_abi(kBackendAbi, kBackendLayout ^ 1U);
  REQUIRE_FALSE(reshaped);
  CHECK(reshaped.error().code == RefusalCode::AbiMismatch);
  CHECK(reshaped.error().detail.find("fingerprint") != std::string::npos);
}

TEST_CASE("Backend: the fingerprint follows the size, the alignment and the order of the types",
          "[backend]") {
  struct Small {
    std::uint32_t a;
  };
  struct Grown {
    std::uint32_t a;
    std::uint32_t b;  // a field added without changing kBackendAbi
  };
  struct Aligned {
    alignas(8) std::uint32_t a;
  };
  CHECK(layout_fingerprint({1, 2}) == layout_fingerprint({1, 2}));
  CHECK(layout_fingerprint({1, 2}) != layout_fingerprint({2, 1}));
  CHECK(shape_fingerprint<Small, Grown>() != shape_fingerprint<Grown, Small>());
  CHECK(shape_fingerprint<Small>() != shape_fingerprint<Grown>());
  CHECK(shape_fingerprint<Small>() != shape_fingerprint<Aligned>());
  CHECK(shape_fingerprint<Small>() == shape_fingerprint<std::uint32_t>());  // same shape, same fingerprint
}

// The common bound of the tensors (gpu/tensor.h), the same for every backend.
static_assert(kirari::gpu::dense_tensor_bytes(kirari::gpu::TensorType::F16, {{1, 3, 1080, 1920}}) ==
              2ULL * 3 * 1080 * 1920);
static_assert(kirari::gpu::dense_tensor_bytes(kirari::gpu::TensorType::F32, {{1, 0, 8, 8}}) == 0);
static_assert(kirari::gpu::dense_tensor_bytes(kirari::gpu::TensorType::U8, {{1, 1, 1 << 25, 1}}) == 0);
static_assert(kirari::gpu::dense_tensor_bytes(kirari::gpu::TensorType::I8, {{1 << 16, 1 << 16, 2, 1}}) == 0);

// An exception thrown in a backend becomes a refusal before leaving the library.
TEST_CASE("GuardedBackend: an exception from the backend becomes a refusal", "[backend]") {
  class Thrower final : public Backend {
   public:
    BackendCaps capabilities() const override { throw std::runtime_error("caps"); }
    DeviceMatch match(const DeviceUuid&) const override { throw std::runtime_error("match"); }
    std::expected<Artifact, Refusal> build(const ModelSpec&, const ShapeSet&, Progress&) override {
      throw std::runtime_error("build");
    }
    std::expected<std::unique_ptr<Engine>, Refusal> load(const Artifact&) override { throw std::bad_alloc(); }
    std::expected<std::unique_ptr<TensorBuffer>, Refusal> alloc_tensor(TensorType, const Shape&) override {
      throw 7;
    }
    KernelOps* kernels() override { return nullptr; }
    std::expected<void, Refusal> enqueue(Engine&, std::span<const Tensor>, std::span<Tensor>) override {
      throw std::runtime_error("enqueue");
    }
    std::expected<Fence, Refusal> signal() override { throw std::runtime_error("signal"); }
    std::expected<void, Refusal> wait(const Fence&) override { throw std::runtime_error("wait"); }
    void use_lane(Lane) override { throw std::runtime_error("lane"); }
    void drain() override { throw std::runtime_error("drain"); }
  };
  GuardedBackend guarded(std::make_unique<Thrower>());
  // The cautious value, but the exception goes to the "backend" log.
  const auto lines = std::make_shared<spdlog::sinks::ringbuffer_sink_mt>(16);
  kirari::install_log_sinks({lines}, spdlog::level::info);
  CHECK(guarded.capabilities().name.empty());
  CHECK(guarded.match(DeviceUuid{}) == DeviceMatch::Unknown);
  const std::vector<std::string> logged = lines->last_formatted();
  const auto has = [&](std::string_view text) {
    return std::ranges::any_of(logged, [&](const std::string& line) { return line.contains(text); });
  };
  CHECK(has("capabilities: caps"));
  CHECK(has("match: match"));
  CHECK(guarded.match(DeviceUuid{}) == DeviceMatch::Unknown);
  CHECK(guarded.kernels() == nullptr);
  guarded.use_lane(Lane{});
  guarded.drain();  // called by ~ChainEngines, it lets nothing through
  const auto signalled = guarded.signal();
  REQUIRE_FALSE(signalled);
  CHECK(signalled.error().code == RefusalCode::VendorCallFailed);
  CHECK(signalled.error().detail == "signal: signal");
  const auto allocated = guarded.alloc_tensor(TensorType::F16, Shape{{1, 3, 8, 8}});
  REQUIRE_FALSE(allocated);
  CHECK(allocated.error().detail == "alloc_tensor: unknown exception");
  CHECK_FALSE(guarded.load(Artifact{}));
}
