// Vulkan backend (gpu/backend.h, ABI kBackendAbi): the render device adopted as is (same VkDevice and VkImage
// as libplacebo, no interop) or, without a given device, a created device (tools, bench, tests); the chain
// kernels (io/kernel_ops.h); the lower networks built as artifacts in the cache folder, loaded, then replayed
// on the backend's queue.
//
// Static library: kirari_backend_vulkan (entry.cpp) wraps it in the extern "C" entry points; the tests use it
// directly.
#pragma once

#include <atomic>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/types.h"
#include "gpu/backend.h"
#include "gpu/vulkan/backend/device/profile.h"
#include "gpu/vulkan/backend/io/kernel_ops.h"
#include "gpu/vulkan/backend/net/artifact.h"
#include "gpu/vulkan/backend/net/engine.h"
#include "gpu/vulkan/backend/nets/artcnn/plan.h"
#include "gpu/vulkan/backend/sched/queue.h"
#include "gpu/vulkan/backend/tune/autotune.h"
#include "gpu/vulkan/backend/tune/gate.h"
#include "gpu/vulkan/backend/tune/trial_guard.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/pipeline.h"

namespace kirari::onnx {
struct ArtcnnNative;
struct GmfssPiecesManifest;
}  // namespace kirari::onnx

namespace kirari::gpu::vk {

namespace net {
struct BuildRequest;
}  // namespace net
class TfixFrames;
struct ArtcnnKey;
struct ArtcnnRunner;
struct ArtcnnTimes;
class GmfssMotion;
struct GmfssPiecesKey;

// What plays ArtCNN (nets/artcnn/backend.cpp).
enum class ArtcnnBy : std::uint8_t { Fastest, Kernel, Graph };

// Settings outside the contract, for the tests and the bench.
struct BackendOptions {
  bool autotune = true;  // false: the first candidate of each node, without measurement
  // Dispatch profile of the networks (tune/profile.h): also through BackendInit::profile_dispatches. One
  // table per shader in the log when the network is unloaded, and the steps of the fused networks in the GPU
  // profile (sched/stage_clock.h).
  bool profile_dispatches = false;
  // The strict gate (kStrictPrecision): also through BackendInit::trials. Enters the key of the artifacts.
  bool strict_precision = false;
  net::TunerOptions tuner;
  // Vulkan validation layer on the device the backend creates itself (without a render device): its messages
  // go to the log and to validation_sink (tests: each error a failure).
  bool validation = false;
  std::function<void(bool error, std::string_view message)> validation_sink;
  bool alias_lanes = false;                   // tests: CreateOptions::alias_lanes
  std::optional<CreateOptions::Queue> queue;  // benches: CreateOptions::queue
  // Benches: DistilDRBA's block 2 under the strict gate, float sums, also on a card with matrices
  // (nets/drba/backend.cpp).
  bool drba_tail_strict = false;
  // Its kernel or the graph, without timing them; also through KIRARI_AB_VK_ARTCNN.
  ArtcnnBy artcnn = ArtcnnBy::Fastest;
};

// What fused DistilDRBA sums in float16 (nets/drba/backend.cpp), as long as the Precision list is not on
// "Quality · FP32" (strict_precision): block 2 on a card with matrices, unless drba_tail_strict; every piece
// on a card whose kernels keep their weights in registers (net::Target::resident).
enum class DrbaHalfSums : std::uint8_t { None, Tail, Everywhere };
DrbaHalfSums drba_half_sums(const net::Target& target, const BackendOptions& options);

// The size past which the driver's pipeline cache file starts over at the next opening: the driver never
// takes anything out of it, not the pipelines of a model or of a version of the player that no longer serve,
// and the whole file is read again at each opening of the chain. Twice the ceiling of libplacebo's cache.
inline constexpr std::uintmax_t kPipelineCacheCap = std::uintmax_t{128} << 20U;

// A loaded network: its engine and the names of its inputs and outputs.
class VulkanEngine final : public Engine {
 public:
  // role: its line in the GPU profile (sched/stage_clock.h), a literal.
  VulkanEngine(std::unique_ptr<net::NetEngine> net, std::string_view role)
      : net_(std::move(net)),
        role_(role),
        views_(net_->graph().inputs.size() + net_->graph().outputs.size()) {}
  std::span<const std::string> input_names() const override { return net_->input_names(); }
  std::span<const std::string> output_names() const override { return net_->output_names(); }
  net::NetEngine& net() { return *net_; }
  std::string_view role() const { return role_; }
  // The views of the inputs then of the outputs of an enqueue, at the graph's size (several for fused
  // DistilDRBA): allocated once at load time, not at each frame.
  std::span<BufferView> io_views() { return views_; }

 private:
  std::unique_ptr<net::NetEngine> net_;
  std::string_view role_;
  std::vector<BufferView> views_;
};

class VulkanBackend final : public Backend {
 public:
  // Refusal: DeviceMismatch (render device that is not Vulkan), those of the adoption or creation of the
  // device (LibraryUnavailable, DeviceUnavailable, FeatureUnavailable…).
  static std::expected<std::unique_ptr<VulkanBackend>, Refusal> create(const BackendInit& init,
                                                                       BackendOptions options = {});

  VulkanBackend(const VulkanBackend&) = delete;
  VulkanBackend& operator=(const VulkanBackend&) = delete;
  VulkanBackend(VulkanBackend&&) = delete;
  VulkanBackend& operator=(VulkanBackend&&) = delete;
  ~VulkanBackend() override;

  BackendCaps capabilities() const override;
  std::expected<Artifact, Refusal> build(const ModelSpec& model, const ShapeSet& shapes,
                                         Progress& progress) override;
  std::expected<std::unique_ptr<Engine>, Refusal> load(const Artifact& artifact) override;
  // The backend reads the decoded frames through KernelOps::ingest and writes the ring through write_ring: no
  // frame becomes a tensor without a copy. Refusal FormatUnsupported, always.
  std::expected<std::unique_ptr<TensorBuffer>, Refusal> alloc_tensor(TensorType type,
                                                                     const Shape& shape) override;
  KernelOps* kernels() override { return kernels_.get(); }
  std::expected<void, Refusal> enqueue(Engine& engine, std::span<const Tensor> inputs,
                                       std::span<Tensor> outputs) override;
  std::expected<Fence, Refusal> signal() override;
  std::expected<void, Refusal> wait(const Fence& fence) override;
  // Lanes on several queues when the device has them (sched/queue.h).
  void use_lane(Lane lane) override {
    if (queue_) queue_->use_lane(lane);
  }
  // The destructions wait for the queue too, but with a limit past which they keep their resource; the slots
  // of the ring belong to the screen, which gives them back right after.
  void drain() override {
    if (context_) context_->drain();
  }

  VkContext& context() { return *context_; }
  MemoryAllocator& memory() { return *memory_; }
  const PipelineCache& pipelines() const { return *pipelines_; }
  const DeviceProfile& profile() const { return profile_; }
  // NOLINTNEXTLINE(bugprone-unchecked-optional-access): set by create, before any call.
  BackendQueue& queue() { return *queue_; }

 private:
  explicit VulkanBackend(const BackendInit& init, BackendOptions options);
  std::expected<void, Refusal> open(const BackendInit& init);
  void log(BackendLogLevel level, std::string_view message) const;
  // Fused RIFE (nets/rife/backend.cpp): a ".rifefused" manifest builds each of its pieces as an artifact; the
  // artifact's key names them all. The network built with the autotuner is replayed against its reference
  // kernels (tune/gate.h); the choices are folded back if its output strays too far from them. Gate not
  // played or fallback refused: the reference kernels everywhere; refusal if they do not lower either,
  // nothing unchecked is written. tuner: its records quantify the gain of a kept reduced precision; nothing
  // (reload), gain not measured. progress: the stop is read between two replays and the end of the bar (95 to
  // 100 %) advances with them; nothing (reload), neither stop nor progress. A stop and a network that cannot
  // be judged (non-finite value of the reference computation) are returned as they are, without fallback.
  // strict: the build's gate (BuildRequest::strict); nothing, that of the options. Returns what the choices
  // became (kept, layers given back to their known kernel, float sums, reference kernels).
  std::expected<void, Refusal> to_reference_kernels(net::ArtifactData& data) const;
  std::expected<net::GateVerdict, Refusal> gate(const ModelSpec& model, net::ArtifactData& data,
                                                const net::Autotuner* tuner = nullptr,
                                                const Progress* progress = nullptr,
                                                std::optional<bool> strict = std::nullopt);
  // Table choices that the gate refuses together (verdict): the network rebuilt with the deduced choices,
  // without a table, under the same gate; data takes those if they do better. Refusal: a stop, a lost device;
  // any other failure leaves the table's choices.
  std::expected<void, Refusal> without_table(const ModelSpec& model, const net::BuildRequest& request,
                                             net::ArtifactData& data, net::GateVerdict verdict,
                                             net::TrialGuard& guard, Progress& progress);
  // The network by bands of rows if it is faster so (tune/wave_choice.h), once its choices are final; as it
  // is if that cannot be timed. Refusal: Cancelled, DeviceLost.
  std::expected<void, Refusal> settle_waves(const ModelSpec& model, net::ArtifactData& data,
                                            net::TrialGuard& guard, const std::stop_token& stop);
  // The layers kept at reduced precision, in the log and in the notice, which the artifact keeps for the
  // following launches. gated: the figures of the gate; those of a Gated{} when it was not played (kernels
  // unchecked), the loss is then said not to be measured. tuner: its records quantify the gain.
  void announce_reduced(const ModelSpec& model, net::ArtifactData& data, const net::Gated& gated,
                        const net::Autotuner* tuner) const;
  // The float16 storage of a float32 network, put in the notice and logged.
  void announce_half_storage(const ModelSpec& model, net::ArtifactData& data) const;
  // A network read back from the cache: what its build decided, in the log of each session.
  void log_reused(const ModelSpec& model, const net::ArtifactData& data) const;
  // The engine already built at artifact.path, or false: to build. unjudged: the builds in a row whose gate
  // lacked memory, when it is built again for that (net::ArtifactData::unjudged).
  bool reuse(const ModelSpec& model, Artifact& artifact, std::uint32_t& unjudged) const;
  // The autotuner's measurements after a build: a cache that cannot be written is said, without a refusal.
  void save_measurements(const net::Autotuner& tuner) const;
  // build() of a single network, on a request already made: the pieces of fused RIFE go through it with their
  // own precision (nets/rife/backend.cpp).
  std::expected<net::BuildRequest, Refusal> request_for(const ModelSpec& model, const ShapeSet& shapes) const;
  std::expected<Artifact, Refusal> build_request(const ModelSpec& model, const net::BuildRequest& request,
                                                 Progress& progress);
  // The same without an engine to reuse: chosen, judged and written at artifact.path. The kernels it tries
  // are entered in guard; unjudged: that of reuse().
  std::expected<Artifact, Refusal> build_anew(const ModelSpec& model, const net::BuildRequest& request,
                                              Artifact artifact, std::uint32_t unjudged,
                                              net::TrialGuard& guard, Progress& progress);
  std::expected<Artifact, Refusal> build_rife_fused(const ModelSpec& model, const ShapeSet& shapes,
                                                    Progress& progress);
  std::expected<std::unique_ptr<Engine>, Refusal> load_rife_fused(const Artifact& artifact);
  // Fused DistilDRBA (nets/drba/backend.cpp): a ".drbafused" manifest builds its four pieces; load joins them
  // through the glue kernels (nets/drba/fused_engine.h).
  std::expected<Artifact, Refusal> build_drba_fused(const ModelSpec& model, const ShapeSet& shapes,
                                                    Progress& progress);
  std::expected<std::unique_ptr<Engine>, Refusal> load_drba_fused(const Artifact& artifact);
  // Fused TemporalFix (nets/tfix/backend.cpp): a ".tfixfused" manifest builds its pieces (the encoder, or the
  // three blocks and the head); load joins them through the glue kernels (nets/tfix/fused_engine.h).
  std::expected<Artifact, Refusal> build_tfix_fused(const ModelSpec& model, const ShapeSet& shapes,
                                                    Progress& progress);
  std::expected<std::unique_ptr<Engine>, Refusal> load_tfix_fused(const Artifact& artifact);
  // GMFSS in pieces (nets/gmfss/backend.cpp): the manifest of its pair (".gmfsspieces", ".neuflowpieces" for
  // the one with NeuFlow) or of its fusion
  // (".gmfssgrid") builds the networks that it names; load joins them through the kernels of the pair
  // (nets/gmfss/pair_engine.h) or of the fusion (fusion_engine.h). load_gmfss: nothing for another engine.
  std::expected<Artifact, Refusal> build_gmfss(const ModelSpec& model, const ShapeSet& shapes,
                                               Progress& progress);
  std::optional<std::expected<std::unique_ptr<Engine>, Refusal>> load_gmfss(const Artifact& artifact);
  std::expected<std::unique_ptr<Engine>, Refusal> load_gmfss_pair(const Artifact& artifact,
                                                                  const GmfssPiecesKey& key);
  // The motion of a pair with GMFlow, from the networks of its cut.
  std::expected<std::unique_ptr<GmfssMotion>, Refusal> load_gmflow(
      const std::filesystem::path& manifest_path, const onnx::GmfssPiecesManifest& manifest,
      std::vector<std::unique_ptr<VulkanEngine>>& pieces, bool metric_by_pixel);
  std::expected<std::unique_ptr<Engine>, Refusal> load_gmfss_fusion(const Artifact& artifact,
                                                                    const GmfssPiecesKey& key);
  // A network by the graph: everything that has no engine of its own.
  std::expected<Artifact, Refusal> build_graph(const ModelSpec& model, const ShapeSet& shapes,
                                               Progress& progress);
  // ArtCNN by its own kernel or by the graph (nets/artcnn/backend.cpp); read_artcnn: nothing for another
  // network.
  static std::optional<onnx::ArtcnnNative> read_artcnn(const std::filesystem::path& path);
  std::vector<artcnn::Form> artcnn_forms(const onnx::ArtcnnNative& net, const artcnn::Frame& frame) const;
  std::optional<double> check_artcnn(const ModelSpec& model, const onnx::ArtcnnNative& net,
                                     const artcnn::Form& form, const artcnn::Frame& frame);
  std::expected<std::vector<ArtcnnRunner>, Refusal> artcnn_runners(const ModelSpec& model,
                                                                   const onnx::ArtcnnNative& net,
                                                                   std::span<const artcnn::Form> forms,
                                                                   const artcnn::Frame& frame,
                                                                   const Progress& progress);
  std::expected<Artifact, Refusal> build_artcnn(const ModelSpec& model, const ShapeSet& shapes,
                                                Progress& progress, const onnx::ArtcnnNative& net);
  std::expected<ArtcnnTimes, Refusal> race_artcnn(const onnx::ArtcnnNative& net,
                                                  std::span<const ArtcnnRunner> runners,
                                                  const Artifact* graph, const artcnn::Frame& frame,
                                                  const Progress& progress);
  std::expected<std::unique_ptr<Engine>, Refusal> load_artcnn(const Artifact& artifact, const ArtcnnKey& key);
  // The pieces of a fused engine (their .ajpvk artifacts, in order), their pipelines created together.
  std::expected<std::vector<std::unique_ptr<VulkanEngine>>, Refusal> load_pieces(
      std::span<const std::string> artifacts);
  // The two halves of load() for a network: its artifact checked for this device, then the engine of its
  // program.
  std::expected<net::ArtifactData, Refusal> read_artifact(const std::filesystem::path& path) const;
  std::expected<std::unique_ptr<VulkanEngine>, Refusal> load_network(const Artifact& artifact,
                                                                     net::ArtifactData data,
                                                                     net::Program program);

  BackendLog log_;
  std::filesystem::path cache_dir_;
  std::filesystem::path pipeline_cache_file_;  // empty: without a cache folder
  // The driver's bytes of the pipeline cache file; empty without a file it can take, or past
  // kPipelineCacheCap.
  std::vector<std::byte> saved_pipelines();
  // Writes the pipeline cache if it has grown since it was read or last written (after a build, a load, and
  // at closing).
  void save_pipelines();
  std::mutex pipelines_saved_mutex_;
  std::size_t pipelines_saved_ = 0;     // size of the file read or written
  std::size_t pipelines_compiled_ = 0;  // PipelineCache::compiled() then
  BackendOptions options_;
  void take_trials(std::uint32_t trials);            // --vk-no-matrix, --vk-autotune (open)
  void take_f16_dot2(std::optional<bool> bench);     // default, or KIRARI_AB_VK_F16_DOT2 (take_trials)
  void take_resident(std::optional<bool> bench);     // default, or KIRARI_AB_VK_RESIDENT (take_trials)
  void take_lane_wino(std::optional<bool> bench);    // default, or KIRARI_AB_VK_LANE_WINO (take_trials)
  void take_matrix_wino(std::optional<bool> bench);  // default, or KIRARI_AB_VK_MATRIX_WINO (take_trials)
  void take_matrix_resident(
      std::optional<bool> bench);                  // default, or KIRARI_AB_VK_MATRIX_RESIDENT (take_trials)
  void take_matrix_m8(std::optional<bool> bench);  // default, or KIRARI_AB_VK_MATRIX_M8 (take_trials)
  void take_artcnn(std::optional<bool> bench);     // default, or KIRARI_AB_VK_ARTCNN (take_trials)
  void take_relay(std::optional<bool> bench);      // default, or KIRARI_AB_VK_RELAY (take_trials)
  void settle_tables();                            // preset tables and autotuner mode (open)
  bool reference_ = false;  // kReferenceKernels: reference kernels everywhere, separate cache
  bool remeasure_ = false;  // --vk-autotune: the cached artifacts are rebuilt, measured
  std::unique_ptr<VkContext> context_;
  std::unique_ptr<MemoryAllocator> memory_;
  std::unique_ptr<PipelineCache> pipelines_;
  std::unique_ptr<TfixFrames> tfix_frames_;  // what the two engines of fused TemporalFix share
  DeviceProfile profile_;
  std::optional<BackendQueue> queue_;
  std::unique_ptr<VulkanKernelOps> kernels_;
};

// The context of a shared Vulkan render device: its compute queue, its queue lock. Refusal DeviceMismatch:
// device without a Vulkan description.
std::expected<AdoptedDevice, Refusal> adopted_device(const GpuDevice& render);

}  // namespace kirari::gpu::vk
