// Le réseau d'un runtime selon la file du backend : différé au fil du runtime quand la file n'est
// qu'au backend, synchrone sur une file partagée avec l'affichage (sous son verrou), où une
// soumission qui attendrait le signal de l'hôte retiendrait chaque image affichée.
#include <array>
#include <atomic>
#include <cstring>
#include <filesystem>
#include <memory>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../gpu_ir/onnx_builder.h"
#include "backend_rig.h"
#include "gpu/vulkan/backend/net_build.h"
#include "gpu/vulkan/backend/net_runtime.h"
#include "net_rig.h"

using namespace kirari;
using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;

namespace {

struct Calls {
  std::atomic<int> run{0};
  std::atomic<int> deferred{0};
  bool full = false;  // run_deferred refuse comme une file d'étapes pleine
  bool prepare_binary = false;
  std::stop_source* cancel_build = nullptr;
  int sources = 0, binaries = 0;
};
struct Seen {
  int run = 0;
  int deferred = 0;
};

// Recopie son entrée dans sa sortie, sur ce fil (run) ou sur le sien (run_deferred).
class CopyNet final : public vk::net::RuntimeNet {
 public:
  explicit CopyNet(std::shared_ptr<Calls> calls) : calls_(std::move(calls)) {}
  CopyNet(const CopyNet&) = delete;
  CopyNet& operator=(const CopyNet&) = delete;
  CopyNet(CopyNet&&) = delete;
  CopyNet& operator=(CopyNet&&) = delete;
  ~CopyNet() override {
    if (worker_.joinable()) worker_.join();
  }
  std::span<const std::string> input_names() const override { return inputs_; }
  std::span<const std::string> output_names() const override { return outputs_; }
  std::expected<void, Refusal> run(std::span<const vk::net::HostBinding> inputs,
                                   std::span<const vk::net::HostBinding> outputs) override {
    ++calls_->run;
    return copy(inputs, outputs);
  }
  std::expected<void, Refusal> run_deferred(std::span<const vk::net::HostBinding> inputs,
                                            std::span<const vk::net::HostBinding> outputs,
                                            std::function<std::expected<void, Refusal>()> ready,
                                            std::function<void(std::expected<void, Refusal>)> done) override {
    ++calls_->deferred;
    if (calls_->full)
      return std::unexpected(Refusal{.code = RefusalCode::ThreadUnavailable, .detail = "file pleine"});
    if (worker_.joinable()) worker_.join();
    worker_ = std::thread([in = std::vector(inputs.begin(), inputs.end()),
                           out = std::vector(outputs.begin(), outputs.end()), ready = std::move(ready),
                           done = std::move(done)] {
      auto ok = ready();
      done(ok ? copy(in, out) : ok);
    });
    return {};
  }

 private:
  static std::expected<void, Refusal> copy(std::span<const vk::net::HostBinding> inputs,
                                           std::span<const vk::net::HostBinding> outputs) {
    std::memcpy(outputs[0].data, inputs[0].data, outputs[0].bytes);
    return {};
  }

  std::shared_ptr<Calls> calls_;
  std::vector<std::string> inputs_{"x"};
  std::vector<std::string> outputs_{"y"};
  std::thread worker_;
};

class CopyRuntime final : public vk::net::Runtime {
 public:
  explicit CopyRuntime(std::shared_ptr<Calls> calls) : calls_(std::move(calls)) {}
  std::string_view name() const override { return "copie"; }
  std::string device_name() const override { return "test"; }
  std::string version() const override { return "1"; }
  std::string_view extension() const override { return ".copie"; }
  std::expected<void, Refusal> build(const ModelSpec& /*model*/,
                                     std::span<const vk::net::InputShape> /*inputs*/,
                                     const std::filesystem::path& path, Progress& /*progress*/) override {
    ++calls_->sources;
    const std::vector<std::byte> bytes{std::byte{1}};
    return vk::net::write_file(path, bytes);
  }
  std::optional<bool> compiled_artifact_ready(const std::filesystem::path& path) const override {
    if (!calls_->prepare_binary) return {};
    return std::filesystem::is_regular_file(std::filesystem::path(path) += ".binary");
  }
  std::expected<void, Refusal> prepare_compiled_artifact(const std::filesystem::path& path,
                                                         const vk::net::IoNames&, Progress&) override {
    ++calls_->binaries;
    if (calls_->cancel_build) calls_->cancel_build->request_stop();
    const std::vector<std::byte> bytes{std::byte{2}};
    return vk::net::write_file(std::filesystem::path(path) += ".binary", bytes);
  }
  std::expected<std::unique_ptr<vk::net::RuntimeNet>, Refusal> load(
      const std::filesystem::path& /*path*/) override {
    return std::make_unique<CopyNet>(calls_);
  }

 private:
  std::shared_ptr<Calls> calls_;
};

struct Locks {
  int lock = 0;
  int unlock = 0;
};
void lock_queue(void* context, std::uint32_t /*family*/, std::uint32_t /*index*/) {
  ++static_cast<Locks*>(context)->lock;
}
void unlock_queue(void* context, std::uint32_t /*family*/, std::uint32_t /*index*/) {
  ++static_cast<Locks*>(context)->unlock;
}

// Un réseau du runtime sur l'appareil d'owner, adopté avec (shared) ou sans verrou de file :
// l'entrée recopiée dans la sortie, et ce que le runtime a reçu.
Seen run_adopted(vk::VulkanBackend& owner, const std::filesystem::path& dir, bool shared, Locks& locks,
                 bool full = false) {
  std::filesystem::create_directories(dir);
  const vk::VkContext& c = owner.context();
  GpuDevice render{.api = GpuApi::Vulkan,
                   .pci_vendor = c.caps().vendor_id,
                   .pci_device = c.caps().device_id,
                   .name = c.caps().device_name,
                   .uuid = c.uuid()};
  VkPhysicalDeviceVulkan12Features v12{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
                                       .timelineSemaphore = VK_TRUE};
  const VkPhysicalDeviceFeatures2 features{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
                                           .pNext = &v12};
  render.vulkan =
      VulkanDevice{.instance = c.instance(),
                   .physical_device = c.physical_device(),
                   .device = c.device(),
                   .get_instance_proc_addr = reinterpret_cast<VoidFunction>(c.get_instance_proc_addr()),
                   .api_version = VK_API_VERSION_1_2,
                   .device_extensions = c.caps().extensions,
                   .enabled_features = &features,
                   .compute = {.family = c.queue_family(), .index = c.queue_index()}};
  if (shared) {
    render.vulkan->lock_queue = lock_queue;
    render.vulkan->unlock_queue = unlock_queue;
    render.vulkan->queue_context = &locks;
  }
  auto calls = std::make_shared<Calls>();
  calls->full = full;
  vk::BackendOptions options{.runtime = [calls](const vk::DeviceCaps&) {
    return std::expected<std::shared_ptr<vk::net::Runtime>, Refusal>(std::make_shared<CopyRuntime>(calls));
  }};
  auto backend = require_value(
      vk::VulkanBackend::create(BackendInit{.render = &render, .cache_dir = dir}, std::move(options)));
  CHECK(backend->context().shares_queue() == shared);

  ir::test::ModelBuilder m;
  m.input("x", {1, 3, 8, 8}).node("Relu", {"x"}, {"y"}).output("y");
  const ModelSpec model = write_model(dir, shared ? "partagee" : "propre", m.bytes(), TensorType::F32);
  Progress progress;
  const Shape shape{{1, 3, 8, 8}};
  const Artifact artifact =
      require_value(backend->build(model, {.min = shape, .opt = shape, .max = shape}, progress));
  auto engine = require_value(backend->load(artifact));
  auto in = require_value(backend->alloc_tensor(TensorType::F32, shape));
  auto out = require_value(backend->alloc_tensor(TensorType::F32, shape));
  constexpr std::size_t kValues = 192;  // 3 × 8 × 8
  std::vector<std::byte> bytes(kValues * sizeof(float));
  for (std::size_t k = 0; k < bytes.size(); ++k) bytes[k] = static_cast<std::byte>(k * 7 + 1);
  write_tensor(*backend, in->tensor(), bytes);
  const std::array<Tensor, 1> inputs{in->tensor()};
  std::array<Tensor, 1> outputs{out->tensor()};
  require_ok(backend->enqueue(*engine, inputs, outputs));
  require_ok(backend->context().wait_on_host(backend->queue().last()));
  CHECK(read_tensor(*backend, out->tensor(), bytes.size()) == bytes);
  return Seen{.run = calls->run.load(), .deferred = calls->deferred.load()};
}

}  // namespace

TEST_CASE("Le backend prépare une seule fois les deux étages d'un cache", "[vk_backend][runtime][cache]") {
  TempDir dir("preparation-runtime");
  auto calls = std::make_shared<Calls>();
  calls->prepare_binary = true;
  auto backend = make_backend(dir.path(), {.runtime = [calls](const vk::DeviceCaps&) {
                                return std::expected<std::shared_ptr<vk::net::Runtime>, Refusal>(
                                    std::make_shared<CopyRuntime>(calls));
                              }});
  ir::test::ModelBuilder m;
  m.input("x", {1, 3, 8, 8}).node("Relu", {"x"}, {"y"}).output("y");
  const ModelSpec model = write_model(dir.path(), "deux-etages", m.bytes(), TensorType::F32);
  const Shape shape{{1, 3, 8, 8}};
  std::stop_source cancel;
  Progress progress{.stop = cancel.get_token()};
  auto build = [&] { return backend->build(model, {.min = shape, .opt = shape, .max = shape}, progress); };
  SECTION("cache neuf puis ancien cache exécutable ou source seule") {
    auto artifact = require_value(build());
    const auto binary = std::filesystem::path(artifact.path) += ".binary";
    const auto io = std::filesystem::path(artifact.path) += ".io";
    CHECK(std::filesystem::exists(artifact.path));
    CHECK(std::filesystem::exists(binary));
    CHECK(std::filesystem::exists(io));
    require_value(build());
    CHECK(calls->sources == 1);
    CHECK(calls->binaries == 1);
    REQUIRE(std::filesystem::remove(binary));
    require_value(build());
    CHECK(calls->sources == 1);
    CHECK(calls->binaries == 2);
    REQUIRE(std::filesystem::remove(io));
    require_value(build());
    CHECK(calls->sources == 1);
    CHECK(calls->binaries == 2);
    CHECK(vk::net::read_io_names(artifact.path));
  }
  SECTION("une annulation au retour du compilateur empêche la publication") {
    calls->cancel_build = &cancel;
    require_refusal(build(), RefusalCode::Cancelled);
    calls->cancel_build = nullptr;
    progress.stop = {};
    require_value(build());
    CHECK(calls->sources == 2);
    CHECK(calls->binaries == 2);
  }
}

TEST_CASE("Runtime : différé sur la file du backend, synchrone sur une file partagée",
          "[vk_backend][runtime]") {
  TempDir dir("file-runtime");
  auto owner = make_backend(dir.path() / "owner");
  {
    Locks locks;
    const Seen seen = run_adopted(*owner, dir.path() / "propre", false, locks);
    CHECK(seen.deferred == 1);
    CHECK(seen.run == 0);
    CHECK(locks.lock == 0);
  }
  {
    Locks locks;
    const Seen seen = run_adopted(*owner, dir.path() / "partagee", true, locks);
    // Aucune soumission n'attend sur la file partagée un signal que l'hôte donnera plus tard.
    CHECK(seen.deferred == 0);
    CHECK(seen.run == 1);
    CHECK(locks.lock > 0);
    CHECK(locks.lock == locks.unlock);
  }
}

TEST_CASE("Runtime : file d'étapes pleine, l'étape faite sur le fil du GPU", "[vk_backend][runtime]") {
  TempDir dir("file-runtime-pleine");
  auto owner = make_backend(dir.path() / "owner");
  Locks locks;
  const Seen seen = run_adopted(*owner, dir.path() / "pleine", false, locks, true);
  CHECK(seen.deferred == 1);
  CHECK(seen.run == 1);
}

TEST_CASE("Le moteur emprunté publie uniquement les soumissions acceptées", "[vk_backend][runtime]") {
  TempDir dir("file-empruntee");
  auto backend = make_backend(dir.path());
  auto& context = backend->context();
  auto queue = require_value(vk::BackendQueue::create(context));
  CHECK_FALSE(queue.submit_shared({}));
  CHECK(queue.ticket() == 0);
  auto source = require_value(vk::TimelineSemaphore::create(context, 0));
  require_ok(source.signal(1));
  queue.wait(source.at(1));

  const auto refused = queue.submit_shared([](vk::TimelinePoint ready, vk::TimelinePoint done) -> vk::Done {
    CHECK(ready.semaphore == done.semaphore);
    CHECK(ready.value == 1);
    CHECK(done.value == 2);
    return std::unexpected(Refusal{.code = RefusalCode::InputMismatch, .detail = "entrée refusée"});
  });
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == RefusalCode::InputMismatch);
  CHECK(queue.ticket() == 1);

  require_ok(queue.submit_shared([&](vk::TimelinePoint ready, vk::TimelinePoint done) -> vk::Done {
    CHECK(ready.value == 1);
    CHECK(done.value == 2);
    const std::array waits{ready};
    const std::array signals{done};
    if (auto queued = context.enqueue_join(waits, signals, queue.current_file()); !queued) return queued;
    return context.flush();
  }));
  CHECK(queue.ticket() == 2);
  require_ok(context.wait_on_host(queue.last()));
  CHECK(require_value(queue.completed()) == 2);
}
