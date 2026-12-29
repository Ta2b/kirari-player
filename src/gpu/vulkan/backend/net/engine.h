// Network loaded on the device: pipelines created, weights uploaded once, activation arena allocated
// according to lower's memory plan; a tensor stored in another (net/alias.h) is bound through a view into its
// root. The dispatches that depend on no input run once, at load time: the plan keeps their values in the
// arena (lower::constant_prefix), and the recordings start after them. The rings of a program in waves
// (net/wave_program.h) have a buffer of their own. One recording per set of input and
// output tensors, made at the first pass then replayed as is: nothing is allocated or recomputed per frame.
// Beyond kMaxRecordings sets, the oldest leaves the cache and is freed at the end of its last run, without a
// host wait (RetiredRecordings).
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/cadence.h"
#include "core/types.h"
#include "gpu/vulkan/backend/net/program.h"
#include "gpu/vulkan/backend/tune/profile.h"
#include "gpu/vulkan/backend/tune/query.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/destroyed_log.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"
#include "lower/ir.h"
#include "lower/memory_plan.h"

namespace kirari::gpu::vk::net {

// Creates together the pipelines of these programs that the cache does not have (PipelineCache::prepare).
void prepare_pipelines(PipelineCache& pipelines, std::span<const Program> programs,
                       const PipelineWatch& watch = {});
// The pipeline of each dispatch of a program, those that the cache does not have created together. Refusal:
// FeatureUnavailable (missing shader) and those of PipelineCache::get.
std::expected<std::vector<const Pipeline*>, Refusal> pipelines_of(PipelineCache& pipelines,
                                                                  const Program& program);
// A dispatch of a program with its pipeline on the views of its bindings: bound, or by their addresses when
// its shader takes them so (Dispatch::by_address), the last binding then being the only one written.
std::expected<void, Refusal> record_dispatch(Recorder& recorder, const VkContext& context,
                                             const Pipeline& pipeline, const Dispatch& dispatch,
                                             std::span<const BufferView> views);

// Debug settings of the engine.
struct NetEngineOptions {
  // Dispatch profile (tune/profile.h): a timestamp before and after each, one table per shader in the log at
  // destruction. False: no cost.
  bool profile_dispatches = false;
  // Receives the profile's table, and the finding of a device without timestamps. Empty: nothing is written.
  std::function<void(std::string_view)> log;
  // The word that the activations and the work buffer hold before the first dispatch, for the tests: a value
  // that no kernel writes does not pass for the one that an earlier engine left in this memory. Nothing: what
  // it held.
  std::optional<std::uint32_t> fill;
};

class NetEngine {
 public:
  // The sets that rotate in playback. SPAN: two RGB inputs × two alternating outputs, plus the final output
  // and the middle image, up to 7; twice that for read-ahead and export. The window of TemporalFix, whose
  // buffers and output rotate at their own pace: 9 × 4 under DistilDRBA, 13 × 3 with smoothed held drawings.
  // RIFE on pairs with strong motion, the most: two inputs × one motion per output of the pair, plus those of
  // the middle.
  static constexpr std::size_t kMaxRecordings = (2 * core::kMaxInstantsPerPair) + 4;
  // Runs kept for the profile's report; beyond that, the following ones are no longer read.
  static constexpr std::size_t kMaxProfileRuns = 1024;

  // Refusal: FeatureUnavailable (missing shader), those of the memory plan, of the allocator and of the
  // pipeline cache.
  static std::expected<std::unique_ptr<NetEngine>, Refusal> create(VkContext& context,
                                                                   MemoryAllocator& memory,
                                                                   PipelineCache& pipelines,
                                                                   lower::Graph graph, Program program,
                                                                   NetEngineOptions options = {});

  NetEngine(const NetEngine&) = delete;
  NetEngine& operator=(const NetEngine&) = delete;
  NetEngine(NetEngine&&) = delete;
  NetEngine& operator=(NetEngine&&) = delete;
  ~NetEngine();

  const lower::Graph& graph() const { return graph_; }
  // The program without its blobs, uploaded to the device at load time.
  const Program& program() const { return program_; }
  std::span<const std::string> input_names() const { return input_names_; }
  std::span<const std::string> output_names() const { return output_names_; }
  // Bytes of an input or output tensor in its layout (Nchw, its type).
  std::uint64_t input_bytes(std::size_t k) const;
  std::uint64_t output_bytes(std::size_t k) const;
  std::uint64_t arena_bytes() const { return plan_.arena_bytes; }
  // Leading dispatches of the program that ran at load time and are in no recording.
  std::size_t constant_dispatches() const { return constant_dispatches_; }

  // The recording of these tensors, in the order of input_names() and output_names(), created at the first
  // request. Refusal InputMismatch: number of views or view too small.
  std::expected<Recording*, Refusal> recording(std::span<const BufferView> inputs,
                                               std::span<const BufferView> outputs);
  std::size_t recordings() const { return recordings_.size(); }  // recorded tensor sets

  // The dispatches of recording() on these tensors, queued in a recording of the caller, without the dispatch
  // profile. The engine must outlive it. Refusal: those of recording().
  std::expected<void, Refusal> append(Recorder& recorder, std::span<const BufferView> inputs,
                                      std::span<const BufferView> outputs) const;

  // The network once on these tensors, by slices of dispatches submitted and waited for one after the other,
  // without a kept recording: for a single pass (the end-to-end gate) that, in a single submission, would
  // exceed the time a driver allows a submission. amdgpu brings it down to 2 s for all queues ("reduce queue
  // timeout to 2 seconds") then resets the card: VK_ERROR_DEVICE_LOST. Measured on RX 6500 (RADV, Linux 7.2):
  // SPAN b8f64 at 1080p, 1.26 s per frame with reference kernels, lost the card in the gate. A slice starts
  // at one dispatch and doubles as long as the previous one took less than a quarter of kStepBudget. Refusal:
  // those of recording(), of the submission and of the wait.
  static constexpr std::chrono::milliseconds kStepBudget{200};
  std::expected<void, Refusal> run_stepwise(std::span<const BufferView> inputs,
                                            std::span<const BufferView> outputs);

  // Dispatch profile active (requested, and the device has timestamps).
  bool profiling() const { return profiling_; }
  // Reads the timestamps of this recording's last run, after waiting for it on the host, and adds it to the
  // report's runs. No effect outside the profile, or if the recording has not been submitted since the last
  // read. Refusal: those of the wait and of the read.
  std::expected<void, Refusal> collect_profile(const Recording& recording);
  // Forgets the runs read (the warm-up, before the measurement).
  void clear_profile() { profile_runs_.clear(); }
  // The medians of the runs read so far.
  ProfileReport profile_report() const { return summarize_profile(run_dispatches(), profile_runs_); }
  std::vector<NodeTime> node_profile() const {
    return summarize_nodes(graph_, run_dispatches(), profile_runs_);
  }

 private:
  struct Cached {
    std::vector<BufferView> views;
    std::unique_ptr<Recording> recording;
    std::uint64_t used = 0;
    QueryPool* stamps = nullptr;  // profile: 2 timestamps per dispatch; null without profile
    std::uint64_t collected = 0;  // runs of recording already read
  };

  NetEngine(VkContext& context, MemoryAllocator& memory, lower::Graph graph, Program program,
            NetEngineOptions options)
      : context_(context),
        memory_(memory),
        graph_(std::move(graph)),
        program_(std::move(program)),
        options_(std::move(options)),
        destroyed_(context.destroyed()) {}
  std::expected<void, Refusal> prepare(PipelineCache& pipelines);
  // The weights on the device, uploaded once; the host frees its own.
  std::expected<void, Refusal> keep_weights(VkDeviceSize alignment);
  // The activations and the work buffer, whole, with this word (NetEngineOptions::fill).
  std::expected<void, Refusal> fill(std::uint32_t word);
  // The dispatches of each run: the program after the ones of the load.
  std::span<const Dispatch> run_dispatches() const {
    return std::span(program_.dispatches).subspan(constant_dispatches_);
  }
  // The dispatches [first, end[, by slices, on these tensors (run_stepwise).
  std::expected<void, Refusal> run_slices(std::size_t first, std::size_t end,
                                          std::span<const BufferView> inputs,
                                          std::span<const BufferView> outputs);
  // Refusal InputMismatch: number of views or view too small.
  std::expected<void, Refusal> check_views(std::span<const BufferView> inputs,
                                           std::span<const BufferView> outputs) const;
  std::expected<BufferView, Refusal> resolve(const Binding& binding, std::span<const BufferView> inputs,
                                             std::span<const BufferView> outputs) const;
  // The place of a tensor that is stored in no other.
  std::expected<BufferView, Refusal> root_view(lower::TensorId id, std::span<const BufferView> inputs,
                                               std::span<const BufferView> outputs) const;
  // The dispatches on these tensors; stamp(2 k) before dispatch k and stamp(2 k + 1) after it.
  template <class Stamp>
  std::expected<void, Refusal> record_run(Recorder& recorder, std::span<const BufferView> inputs,
                                          std::span<const BufferView> outputs, const Stamp& stamp) const;
  std::expected<std::unique_ptr<Recording>, Refusal> record(std::span<const BufferView> inputs,
                                                            std::span<const BufferView> outputs,
                                                            QueryPool*& stamps);
  // Reads the profile's recordings that have finished a run not yet read, without waiting.
  void collect_idle_profiles();
  std::expected<void, Refusal> read_stamps(Cached& cached);
  // Removes the sets of which a buffer was destroyed since the last lookup: its handle may already designate
  // another buffer (destroyed_log.h).
  void forget_destroyed();

  VkContext& context_;
  MemoryAllocator& memory_;
  lower::Graph graph_;
  Program program_;
  lower::MemoryPlan plan_;
  std::vector<std::string> input_names_;
  std::vector<std::string> output_names_;
  std::vector<const Pipeline*> pipelines_;  // one per dispatch
  std::size_t constant_dispatches_ = 0;
  std::vector<std::optional<lower::Allocation>> places_;  // per tensor: its place in the arena
  std::vector<VkDeviceSize> blob_offsets_;
  std::vector<VkDeviceSize> blob_sizes_;
  std::optional<Buffer> arena_;
  std::optional<Buffer> blobs_;
  std::optional<Buffer> scratch_;  // Program::scratch_bytes
  std::optional<Buffer> rings_;    // Program::rings, end to end
  std::vector<VkDeviceSize> ring_offsets_;
  std::optional<Buffer> dummy_;
  NetEngineOptions options_;
  bool profiling_ = false;
  TimestampSupport timestamps_;
  // The timestamp pools, declared before the recordings that write them: destroyed after them, hence after
  // the end of their last run.
  std::vector<std::unique_ptr<QueryPool>> stamp_pools_;
  std::vector<ProfileRun> profile_runs_;
  std::vector<Cached> recordings_;
  bool evicted_logged_ = false;  // the eviction of a set was reported in the log
  RetiredRecordings retired_;    // out of the cache, freed when idle (before the arena)
  std::uint64_t uses_ = 0;
  DestroyedWatch destroyed_;
};

}  // namespace kirari::gpu::vk::net
