// A network loaded on the device; the contract is in engine.h.
#include "gpu/vulkan/backend/net/engine.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <format>

#include "kirari_vk_backend_spirv.h"
#include "lower/graph.h"

namespace kirari::gpu::vk::net {
namespace {

VkDeviceSize align(VkDeviceSize value, VkDeviceSize alignment) {
  return (value + alignment - 1) / alignment * alignment;
}

std::unexpected<Refusal> mismatch(std::string detail) {
  return std::unexpected(Refusal{.code = RefusalCode::InputMismatch, .detail = std::move(detail)});
}

// The dispatches of the constant nodes, at the head of the program. None if one of them also writes for a
// later node (Lowerer::fuse_across_nodes) or in a tensor of the caller: it then belongs to every run, where
// it all stays right, only slower.
std::size_t leading_constant_dispatches(const lower::Graph& graph, const Program& program) {
  const std::size_t prefix = lower::constant_prefix(graph);
  if (prefix == 0) return 0;
  const std::vector<std::size_t> producer = lower::producers(graph);
  const auto computed_once = [&](const Binding& b) {
    if (b.kind != BindingKind::Tensor) return true;
    if (b.index >= producer.size() || producer[b.index] >= prefix) return false;
    lower::TensorId root = b.index;
    for (std::size_t hops = 0; root < program.aliases.size() &&
                               program.aliases[root].parent != lower::kNoTensor && hops < producer.size();
         ++hops)
      root = program.aliases[root].parent;
    return !lower::is_graph_input(graph, root) && !lower::is_graph_output(graph, root);
  };
  std::size_t count = 0;
  for (const Dispatch& d : program.dispatches) {
    if (d.node >= prefix) break;
    if (!std::ranges::all_of(d.bindings, computed_once)) return 0;
    ++count;
  }
  return count;
}

// The pipeline of a dispatch, whose constants it refers to.
PipelineDesc pipeline_desc(const Dispatch& dispatch) {
  const std::size_t bound = dispatch.by_address ? 0 : dispatch.bindings.size();
  const std::size_t reached = dispatch.bindings.size() - bound;
  return {.shader = dispatch.shader,
          .constants = dispatch.constants,
          .buffers = static_cast<std::uint32_t>(bound),
          .push_bytes =
              static_cast<std::uint32_t>((reached * sizeof(VkDeviceAddress)) + (dispatch.push.size() * 4)),
          .spirv = spirv::words(dispatch.shader),
          .subgroup_size = dispatch.subgroup};
}

}  // namespace

// --- Pipelines ---

void prepare_pipelines(PipelineCache& pipelines, std::span<const Program> programs,
                       const PipelineWatch& watch) {
  std::vector<PipelineDesc> descs;
  for (const Program& program : programs)
    for (const Dispatch& dispatch : program.dispatches) descs.push_back(pipeline_desc(dispatch));
  pipelines.prepare(descs, watch);
}

std::expected<std::vector<const Pipeline*>, Refusal> pipelines_of(PipelineCache& pipelines,
                                                                  const Program& program) {
  prepare_pipelines(pipelines, std::span(&program, 1));
  std::vector<const Pipeline*> out;
  for (const Dispatch& dispatch : program.dispatches) {
    const auto pipeline = pipelines.get(pipeline_desc(dispatch));
    if (!pipeline) return std::unexpected(pipeline.error());
    out.push_back(*pipeline);
  }
  return out;
}

std::expected<void, Refusal> record_dispatch(Recorder& recorder, const VkContext& context,
                                             const Pipeline& pipeline, const Dispatch& dispatch,
                                             std::span<const BufferView> views) {
  if (!dispatch.by_address)
    return recorder.dispatch(pipeline, views, {}, std::as_bytes(std::span(dispatch.push)), dispatch.groups);
  std::vector<std::uint32_t> push;
  push.reserve((2 * views.size()) + dispatch.push.size());
  for (const BufferView& view : views) {
    const VkDeviceAddress at = address_of(context, view);
    push.push_back(static_cast<std::uint32_t>(at));
    push.push_back(static_cast<std::uint32_t>(at >> 32U));
  }
  push.insert(push.end(), dispatch.push.begin(), dispatch.push.end());
  return recorder.dispatch_reaching(pipeline,
                                    {.reads = views.first(views.size() - 1), .writes = views.last(1)},
                                    std::as_bytes(std::span(push)), dispatch.groups);
}

// --- Creation and upload of the weights ---

std::expected<std::unique_ptr<NetEngine>, Refusal> NetEngine::create(VkContext& context,
                                                                     MemoryAllocator& memory,
                                                                     PipelineCache& pipelines,
                                                                     lower::Graph graph, Program program,
                                                                     NetEngineOptions options) {
  if (program.dispatches.empty()) return mismatch("program without a dispatch");
  std::unique_ptr<NetEngine> engine(
      new NetEngine(context, memory, std::move(graph), std::move(program), std::move(options)));
  if (engine->options_.profile_dispatches) {
    engine->timestamps_ = timestamp_support(context);
    engine->profiling_ = engine->timestamps_.period_ns > 0.0;
    if (!engine->profiling_ && engine->options_.log) {
      engine->options_.log(
          "dispatch profile: this device has no timestamp queries on the compute queue "
          "(timestampValidBits at 0 or timestampComputeAndGraphics false), nothing is measured");
    }
  }
  if (auto ok = engine->prepare(pipelines); !ok) return std::unexpected(ok.error());
  return engine;
}

NetEngine::~NetEngine() {
  if (!profiling_) return;
  // The last runs, waited for; a read failure does not prevent logging the rest.
  for (Cached& cached : recordings_) {
    if (cached.stamps != nullptr && cached.recording->submitted() > cached.collected) {
      if (auto ok = read_stamps(cached); !ok && options_.log)
        options_.log(std::format("dispatch profile: read refused ({})", ok.error().detail));
    }
  }
  if (options_.log && !profile_runs_.empty()) {
    options_.log(format_profile(profile_report()));
    options_.log(format_node_profile(node_profile()));
  }
}

std::uint64_t NetEngine::input_bytes(std::size_t k) const {
  return lower::storage_bytes(graph_.tensors[graph_.inputs[k]]);
}

std::uint64_t NetEngine::output_bytes(std::size_t k) const {
  return lower::storage_bytes(graph_.tensors[graph_.outputs[k]]);
}

std::expected<void, Refusal> NetEngine::prepare(PipelineCache& pipelines) {
  for (const lower::TensorId id : graph_.inputs) input_names_.push_back(graph_.tensors[id].name);
  for (const lower::TensorId id : graph_.outputs) output_names_.push_back(graph_.tensors[id].name);

  const VkDeviceSize alignment =
      std::max<VkDeviceSize>(lower::kBufferAlignment, context_.caps().min_storage_buffer_alignment);
  if (!program_.aliases.empty() && program_.aliases.size() != graph_.tensors.size()) {
    return mismatch(std::format("{} aliases for {} tensors", program_.aliases.size(), graph_.tensors.size()));
  }
  auto plan = lower::plan_memory(graph_, alignment, program_.aliases, program_.together);
  if (!plan) return std::unexpected(plan.error());
  plan_ = std::move(*plan);
  places_.resize(graph_.tensors.size());
  for (const lower::Allocation& a : plan_.allocations) places_[a.tensor] = a;
  if (plan_.arena_bytes > 0) {
    auto arena = Buffer::create(context_, memory_, plan_.arena_bytes, MemoryUse::Device);
    if (!arena) return std::unexpected(arena.error());
    arena_ = std::move(*arena);
  }

  if (auto ok = keep_weights(alignment); !ok) return ok;
  auto dummy = Buffer::create(context_, memory_, alignment, MemoryUse::Device);
  if (!dummy) return std::unexpected(dummy.error());
  const std::vector<std::byte> zeros(alignment, std::byte{0});
  if (auto ok = upload(context_, memory_, *dummy, 0, zeros); !ok) return std::unexpected(ok.error());
  dummy_ = std::move(*dummy);
  if (program_.scratch_bytes > 0) {
    auto scratch = Buffer::create(context_, memory_, program_.scratch_bytes, MemoryUse::Device);
    if (!scratch) return std::unexpected(scratch.error());
    scratch_ = std::move(*scratch);
  }

  VkDeviceSize ring_bytes = 0;
  for (const std::uint64_t bytes : program_.rings) {
    ring_offsets_.push_back(ring_bytes);
    ring_bytes = align(ring_bytes + bytes, alignment);
  }
  if (ring_bytes > 0) {
    auto rings = Buffer::create(context_, memory_, ring_bytes, MemoryUse::Device);
    if (!rings) return std::unexpected(rings.error());
    rings_ = std::move(*rings);
  }

  auto created = pipelines_of(pipelines, program_);
  if (!created) return std::unexpected(created.error());
  pipelines_ = std::move(*created);
  constant_dispatches_ = leading_constant_dispatches(graph_, program_);
  if (options_.fill)
    if (auto ok = fill(*options_.fill); !ok) return ok;
  return run_slices(0, constant_dispatches_, {}, {});
}

std::expected<void, Refusal> NetEngine::keep_weights(VkDeviceSize alignment) {
  // The blobs end to end, each aligned like a storage buffer view, uploaded once.
  VkDeviceSize total = 0;
  for (const auto& blob : program_.blobs) {
    blob_offsets_.push_back(total);
    total = align(total + std::max<VkDeviceSize>(blob.size(), 4), alignment);
  }
  if (total > 0) {
    std::vector<std::byte> bytes(total, std::byte{0});
    for (std::size_t k = 0; k < program_.blobs.size(); ++k) {
      std::memcpy(bytes.data() + blob_offsets_[k], program_.blobs[k].data(), program_.blobs[k].size());
    }
    auto blobs = Buffer::create(context_, memory_, total, MemoryUse::Device);
    if (!blobs) return std::unexpected(blobs.error());
    if (auto ok = upload(context_, memory_, *blobs, 0, bytes); !ok) return std::unexpected(ok.error());
    blobs_ = std::move(*blobs);
  }
  // The weights now live on the device: the host only keeps their sizes.
  for (const auto& blob : program_.blobs) blob_sizes_.push_back(std::max<VkDeviceSize>(blob.size(), 4));
  program_.blobs.clear();
  program_.blobs.shrink_to_fit();
  // The graph only serves for its shapes, types and names now: its constants (the original weights, in
  // float32 on the host) are freed, they are not read again.
  for (lower::Tensor& tensor : graph_.tensors) {
    if (tensor.kind != lower::TensorKind::Constant) continue;
    std::vector<float>().swap(tensor.value.f);
    std::vector<std::int64_t>().swap(tensor.value.i);
  }
  return {};
}

std::expected<void, Refusal> NetEngine::fill(std::uint32_t word) {
  auto recorder = Recorder::begin(context_, memory_);
  if (!recorder) return std::unexpected(recorder.error());
  for (const std::optional<Buffer>* memory : {&arena_, &scratch_}) {
    if (!*memory) continue;
    if (auto ok = recorder->fill((*memory)->view(), word); !ok) return std::unexpected(ok.error());
  }
  auto recording = recorder->finish();
  if (!recording) return std::unexpected(recording.error());
  if (auto ok = context_.submit(**recording); !ok) return std::unexpected(ok.error());
  if (auto ok = context_.wait_on_host((*recording)->last_run()); !ok) return std::unexpected(ok.error());
  return {};
}

// --- Tensor views ---

std::expected<BufferView, Refusal> NetEngine::resolve(const Binding& binding,
                                                      std::span<const BufferView> inputs,
                                                      std::span<const BufferView> outputs) const {
  switch (binding.kind) {
    case BindingKind::Dummy:
      if (!dummy_) return mismatch("dummy buffer missing");
      return dummy_->view();
    case BindingKind::Scratch:
      if (!scratch_) return mismatch("work buffer missing");
      return scratch_->view();
    case BindingKind::Ring:
      if (binding.index >= ring_offsets_.size() || !rings_)
        return mismatch(std::format("ring {} missing", binding.index));
      return rings_->view(ring_offsets_[binding.index], program_.rings[binding.index]);
    case BindingKind::Blob: {
      if (binding.index >= blob_sizes_.size() || !blobs_)
        return mismatch(std::format("blob {} missing", binding.index));
      return blobs_->view(blob_offsets_[binding.index], blob_sizes_[binding.index]);
    }
    case BindingKind::Tensor:
      break;
  }
  const lower::TensorId id = binding.index;
  if (id >= graph_.tensors.size()) return mismatch(std::format("tensor {} missing", id));
  // A tensor stored in another: a view into the place of its root.
  lower::TensorId root = id;
  VkDeviceSize offset = 0;
  for (std::size_t hops = 0; !program_.aliases.empty() && program_.aliases[root].parent != lower::kNoTensor;
       ++hops) {
    if (hops == graph_.tensors.size())
      return mismatch(std::format("{}: alias loop", graph_.tensors[id].name));
    offset += program_.aliases[root].offset;
    root = program_.aliases[root].parent;
  }
  auto base = root_view(root, inputs, outputs);
  if (!base || root == id) return base;
  // An Nhwc16 channel slice spans the parent's pixels: its view goes to the end of the root.
  const bool slab = program_.aliases[id].channel_slab && offset < base->size;
  const VkDeviceSize bytes = slab ? base->size - offset : lower::storage_bytes(graph_.tensors[id]);
  if (offset + bytes > base->size) {
    return mismatch(std::format("{}: {} B at {} exceed the {} B of {}", graph_.tensors[id].name, bytes,
                                offset, base->size, graph_.tensors[root].name));
  }
  return BufferView{.buffer = base->buffer, .offset = base->offset + offset, .size = bytes};
}

std::expected<BufferView, Refusal> NetEngine::root_view(lower::TensorId id,
                                                        std::span<const BufferView> inputs,
                                                        std::span<const BufferView> outputs) const {
  if (const auto in = std::ranges::find(graph_.inputs, id); in != graph_.inputs.end()) {
    return inputs[static_cast<std::size_t>(in - graph_.inputs.begin())];
  }
  if (const auto out = std::ranges::find(graph_.outputs, id); out != graph_.outputs.end()) {
    return outputs[static_cast<std::size_t>(out - graph_.outputs.begin())];
  }
  const auto& place = places_[id];
  if (!place || !arena_) {
    return std::unexpected(
        Refusal{RefusalCode::GraphInvalid, std::format("{}: no room in the arena", graph_.tensors[id].name)});
  }
  return arena_->view(place->offset, lower::storage_bytes(graph_.tensors[id]));
}

// --- Recording and profile ---

std::expected<void, Refusal> NetEngine::record_one(Recorder& recorder, std::size_t k,
                                                   std::span<const BufferView> inputs,
                                                   std::span<const BufferView> outputs) const {
  const Dispatch& dispatch = run_dispatches()[k];
  const std::size_t n = dispatch.bindings.size();
  std::array<BufferView, 16> small;
  std::vector<BufferView> heap;
  BufferView* views = small.data();
  if (n > small.size()) {
    heap.resize(n);
    views = heap.data();
  }
  for (std::size_t i = 0; i < n; ++i) {
    auto view = resolve(dispatch.bindings[i], inputs, outputs);
    if (!view) return std::unexpected(view.error());
    views[i] = *view;
  }
  return record_dispatch(recorder, context_, *pipelines_[constant_dispatches_ + k], dispatch,
                         std::span(views, n));
}

std::expected<void, Refusal> NetEngine::record_in(Recorder& recorder, std::span<const BufferView> inputs,
                                                  std::span<const BufferView> outputs) const {
  if (auto ok = check_views(inputs, outputs); !ok) return ok;
  for (std::size_t k = 0; k < run_dispatches().size(); ++k)
    if (auto ok = record_one(recorder, k, inputs, outputs); !ok) return ok;
  return {};
}

std::expected<std::unique_ptr<Recording>, Refusal> NetEngine::record(std::span<const BufferView> inputs,
                                                                     std::span<const BufferView> outputs,
                                                                     QueryPool*& stamps) {
  const std::span<const Dispatch> dispatches = run_dispatches();
  std::uint32_t buffers = 0;
  for (const Dispatch& d : dispatches) buffers += static_cast<std::uint32_t>(d.bindings.size());
  auto recorder = Recorder::begin(
      context_, memory_,
      {.sets = static_cast<std::uint32_t>(dispatches.size()), .buffers = buffers, .images = 1});
  if (!recorder) return std::unexpected(recorder.error());
  if (profiling_) {
    const auto count = static_cast<std::uint32_t>(2 * dispatches.size());
    auto pool = std::make_unique<QueryPool>(context_, query_functions(context_), count);
    if (auto ok = pool->create(); !ok) return std::unexpected(ok.error());
    stamps = stamp_pools_.emplace_back(std::move(pool)).get();
  }
  // An end-of-pipeline timestamp at the given index; the pool reset, before the first.
  const auto stamp = [&](std::uint32_t index) -> Done {
    return recorder->commands([&](VkCommandBuffer cb) {
      if (index == 0) stamps->fn().reset(cb, stamps->handle(), 0, stamps->count());
      stamps->fn().write(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, stamps->handle(), index);
    });
  };
  for (std::size_t k = 0; k < dispatches.size(); ++k) {
    if (stamps != nullptr) {
      if (auto ok = stamp(static_cast<std::uint32_t>(2 * k)); !ok) return std::unexpected(ok.error());
    }
    if (auto ok = record_one(*recorder, k, inputs, outputs); !ok) return std::unexpected(ok.error());
    if (stamps != nullptr) {
      if (auto ok = stamp(static_cast<std::uint32_t>((2 * k) + 1)); !ok) return std::unexpected(ok.error());
    }
  }
  return recorder->finish();
}

std::expected<void, Refusal> NetEngine::run_stepwise(std::span<const BufferView> inputs,
                                                     std::span<const BufferView> outputs) {
  if (auto ok = check_views(inputs, outputs); !ok) return std::unexpected(ok.error());
  return run_slices(constant_dispatches_, program_.dispatches.size(), inputs, outputs);
}

std::expected<void, Refusal> NetEngine::run_slices(std::size_t first, std::size_t end,
                                                   std::span<const BufferView> inputs,
                                                   std::span<const BufferView> outputs) {
  std::size_t step = 1;
  std::vector<BufferView> views;
  while (first < end) {
    const std::size_t last = std::min(end, first + step);
    std::uint32_t buffers = 0;
    for (std::size_t k = first; k < last; ++k)
      buffers += static_cast<std::uint32_t>(program_.dispatches[k].bindings.size());
    auto recorder =
        Recorder::begin(context_, memory_,
                        {.sets = static_cast<std::uint32_t>(last - first), .buffers = buffers, .images = 1});
    if (!recorder) return std::unexpected(recorder.error());
    for (std::size_t k = first; k < last; ++k) {
      const Dispatch& d = program_.dispatches[k];
      views.clear();
      for (const Binding& b : d.bindings) {
        auto view = resolve(b, inputs, outputs);
        if (!view) return std::unexpected(view.error());
        views.push_back(*view);
      }
      if (auto ok = record_dispatch(*recorder, context_, *pipelines_[k], d, views); !ok)
        return std::unexpected(ok.error());
    }
    auto recording = recorder->finish();
    if (!recording) return std::unexpected(recording.error());
    // The final barrier of each slice orders the next one on the queue; the wait separates the submissions,
    // so that the driver does not merge them into one.
    const auto started = std::chrono::steady_clock::now();
    if (auto ok = context_.submit(**recording); !ok) return std::unexpected(ok.error());
    if (auto ok = context_.wait_on_host((*recording)->last_run()); !ok) return std::unexpected(ok.error());
    if (std::chrono::steady_clock::now() - started < kStepBudget / 4) step *= 2;
    first = last;
  }
  return {};
}

std::expected<void, Refusal> NetEngine::read_stamps(Cached& cached) {
  const Recording& recording = *cached.recording;
  if (auto ok = context_.wait_on_host(recording.last_run()); !ok) return std::unexpected(ok.error());
  const QueryPool& pool = *cached.stamps;
  std::vector<std::uint64_t> ticks(pool.count());
  if (auto ok =
          check(pool.fn().results(context_.device(), pool.handle(), 0, pool.count(),
                                  ticks.size() * sizeof(std::uint64_t), ticks.data(), sizeof(std::uint64_t),
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
                "vkGetQueryPoolResults");
      !ok) {
    return std::unexpected(ok.error());
  }
  cached.collected = recording.submitted();
  if (profile_runs_.size() >= kMaxProfileRuns) return {};
  ProfileRun run;
  const std::size_t count = run_dispatches().size();
  run.dispatch_ms.reserve(count);
  for (std::size_t k = 0; k < count; ++k) {
    run.dispatch_ms.push_back(ticks_to_ns(ticks[2 * k], ticks[(2 * k) + 1], timestamps_) / 1.0e6);
  }
  run.span_ms = ticks_to_ns(ticks.front(), ticks.back(), timestamps_) / 1.0e6;
  profile_runs_.push_back(std::move(run));
  return {};
}

std::expected<void, Refusal> NetEngine::collect_profile(const Recording& recording) {
  if (!profiling_) return {};
  for (Cached& cached : recordings_) {
    if (cached.recording.get() != &recording || cached.stamps == nullptr) continue;
    if (recording.submitted() <= cached.collected) return {};
    return read_stamps(cached);
  }
  return {};
}

void NetEngine::collect_idle_profiles() {
  for (Cached& cached : recordings_) {
    if (cached.stamps != nullptr && cached.recording->submitted() > cached.collected &&
        cached.recording->idle()) {
      // A read failure loses this run from the report, not the run itself.
      if (auto ok = read_stamps(cached); !ok && options_.log)
        options_.log(std::format("dispatch profile: read refused ({})", ok.error().detail));
    }
  }
}

void NetEngine::forget_destroyed() {
  retired_.collect();
  if (!destroyed_.advance()) return;
  std::erase_if(recordings_, [&](Cached& cached) {
    const bool gone = std::ranges::any_of(
        cached.views, [&](const BufferView& view) { return destroyed_.gone(view.buffer); });
    if (gone) retired_.retire(std::move(cached.recording));
    return gone;
  });
}

std::expected<void, Refusal> NetEngine::check_views(std::span<const BufferView> inputs,
                                                    std::span<const BufferView> outputs) const {
  if (inputs.size() != graph_.inputs.size() || outputs.size() != graph_.outputs.size()) {
    return mismatch(std::format("{} inputs and {} outputs, {} and {} expected", inputs.size(), outputs.size(),
                                graph_.inputs.size(), graph_.outputs.size()));
  }
  for (std::size_t k = 0; k < inputs.size(); ++k) {
    if (inputs[k].buffer == VK_NULL_HANDLE || inputs[k].size < input_bytes(k)) {
      return mismatch(
          std::format("input {}: {} B, {} expected", input_names_[k], inputs[k].size, input_bytes(k)));
    }
  }
  for (std::size_t k = 0; k < outputs.size(); ++k) {
    if (outputs[k].buffer == VK_NULL_HANDLE || outputs[k].size < output_bytes(k)) {
      return mismatch(
          std::format("output {}: {} B, {} expected", output_names_[k], outputs[k].size, output_bytes(k)));
    }
  }
  return {};
}

std::expected<Recording*, Refusal> NetEngine::recording(std::span<const BufferView> inputs,
                                                        std::span<const BufferView> outputs) {
  if (auto ok = check_views(inputs, outputs); !ok) return std::unexpected(ok.error());
  ++uses_;
  if (profiling_) collect_idle_profiles();
  forget_destroyed();
  const auto matches = [&](const Cached& c) {
    return std::ranges::equal(c.views.begin(), c.views.begin() + static_cast<std::ptrdiff_t>(inputs.size()),
                              inputs.begin(), inputs.end()) &&
           std::ranges::equal(c.views.begin() + static_cast<std::ptrdiff_t>(inputs.size()), c.views.end(),
                              outputs.begin(), outputs.end());
  };
  if (auto found = std::ranges::find_if(recordings_, matches); found != recordings_.end()) {
    found->used = uses_;
    return found->recording.get();
  }
  QueryPool* stamps = nullptr;
  auto made = record(inputs, outputs, stamps);
  if (!made) return std::unexpected(made.error());
  if (recordings_.size() >= kMaxRecordings) {
    const auto oldest = std::ranges::min_element(recordings_, {}, &Cached::used);
    // Beyond the bound, each frame redoes recordings; once, the log says so.
    if (!evicted_logged_ && options_.log) {
      evicted_logged_ = true;
      options_.log(
          std::format("more than {} tensor sets in rotation: the oldest are recorded again "
                      "(CPU cost per frame)",
                      kMaxRecordings));
    }
    retired_.retire(std::move(oldest->recording));
    recordings_.erase(oldest);
  }
  Cached entry{.views = {inputs.begin(), inputs.end()},
               .recording = std::move(*made),
               .used = uses_,
               .stamps = stamps};
  entry.views.insert(entry.views.end(), outputs.begin(), outputs.end());
  recordings_.push_back(std::move(entry));
  return recordings_.back().recording.get();
}

}  // namespace kirari::gpu::vk::net
