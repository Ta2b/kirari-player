// GMFSS Fortuna Union in the CUDA backend: input of the "pair" graph from two RGB images (gmfss_frames,
// rife_input's kernel without its constant planes) and softmax splatting between the two graphs
// (soft_splat_fill, nets/gmfss/kernels.cu), the fusion's instant filled along the way.
#include "gpu/nvidia/backend.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <format>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "core/types.h"
#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/nets/gmfss/engine.h"
#include "gpu/nvidia/nets/gmfss/kernels.h"
#include "gpu/nvidia/nets/gmfss/splat_stage.h"
#include "gpu/nvidia/nets/rife/kernels.h"
#include "gpu/nvidia/tensor_access.h"
#include "gpu/nvidia/tuned_device.h"
#include "kernels/spec/gmfss.h"
#include "kernels/spec/rife.h"

namespace kirari::gpu::cuda {
namespace {

// The planes pushed by a job: the source's.
int pushed_planes(const KernelOps::SplatJob& job) {
  return static_cast<int>(job.source.shape.dims[1]);
}

// A job's sums, aligned as cudaMalloc would have done: the jobs follow each other in a buffer.
std::size_t aligned_sums(const KernelOps::SplatJob& job) {
  return gmfss_splat::aligned_bytes(
      soft_splat_sums_bytes(width_of(job.source), height_of(job.source), pushed_planes(job)));
}

bool same_size(const Tensor& a, const Tensor& b) {
  return a.shape.dims[2] == b.shape.dims[2] && a.shape.dims[3] == b.shape.dims[3];
}

std::expected<void, Refusal> check_job(const KernelOps::SplatJob& job, const Tensor& time) {
  if (!fp16_planes(job.source, 0) || !fp16_planes(job.motion, kernels::kGmfssMotionChannels) ||
      !fp16_planes(job.out, job.source.shape.dims[1]) || !same_size(job.motion, job.source) ||
      !same_size(job.out, job.source)) {
    return refuse(RefusalCode::ShapeInvalid,
                  "soft_splat: source, motion (3 planes) and FP16 output of the same size expected");
  }
  // The output is never an input: the splat reads the source and the motion of all the jobs while the
  // normalization writes the outputs. The instant is neither read nor written by a splat.
  const auto same = [](const Tensor& a, const Tensor& b) {
    return a.handle == b.handle && a.offset == b.offset;
  };
  if (same(job.out, job.motion) || same(job.out, job.source))
    return refuse(RefusalCode::ShapeInvalid, "soft_splat: the output is one of the inputs");
  if (time.handle != 0 &&
      (job.source.handle == time.handle || job.motion.handle == time.handle || job.out.handle == time.handle))
    return refuse(RefusalCode::ShapeInvalid, "soft_splat_fill: the instant shares a splat's memory");
  if (!(job.s >= 0.0F && job.s <= 1.0F))
    return refuse(RefusalCode::FieldOutOfRange, std::format("soft_splat: instant {} outside [0, 1]", job.s));
  return {};
}

std::expected<void, Refusal> check_splat_request(std::size_t jobs, const Tensor& time, float t) {
  if (time.handle != 0 && !fp16_planes(time, 0))
    return refuse(RefusalCode::ShapeInvalid, "soft_splat_fill: FP16 instant 1 × c × h × w expected");
  if (!(t >= 0.0F && t <= 1.0F))
    return refuse(RefusalCode::FieldOutOfRange, std::format("soft_splat_fill: instant {} outside [0, 1]", t));
  if (jobs == 0 || jobs > static_cast<std::size_t>(kMaxSplatJobs))
    return refuse(RefusalCode::FieldOutOfRange,
                  std::format("soft_splat: {} splats in one pass, from 1 to {}", jobs, kMaxSplatJobs));
  return {};
}

// The launch parameters of a batch of splats, job by job.
struct SplatPlan {
  SoftSplatBatch& batch;
  std::vector<std::uintptr_t> reads;
  std::vector<std::uintptr_t> writes;

  void add(const KernelOps::SplatJob& job, void* pixels, int pitch) {
    batch.jobs[batch.count++] = SoftSplatParams{.source = tensor_address(job.source),
                                                .motion = tensor_address(job.motion),
                                                .width = width_of(job.source),
                                                .height = height_of(job.source),
                                                .channels = pushed_planes(job),
                                                .s = job.s,
                                                .out = pixels != nullptr ? pixels : tensor_address(job.out),
                                                .out_pitch = pitch};
    reads.push_back(job.source.handle);
    reads.push_back(job.motion.handle);
    writes.push_back(job.out.handle);
  }

  void fill_at(const Tensor& time, float t) {
    if (time.handle == 0) return;
    batch.fill = tensor_address(time);
    batch.fill_count = 1;
    for (const auto d : time.shape.dims) batch.fill_count *= static_cast<std::size_t>(d);
    batch.fill_value = t;
    writes.push_back(time.handle);
  }
};

constexpr std::size_t kMinSplatL2 = std::size_t{32} * 1024 * 1024;

// The buffer shares L2 with the inputs, the outputs and the other compute lanes.
std::size_t splat_l2_budget() {
  struct DeviceCache {
    int ordinal = -1;
    int l2 = 0;
  };
  static thread_local DeviceCache cached;
  int ordinal = -1;
  if (cudaGetDevice(&ordinal) != cudaSuccess) return 0;
  if (ordinal != cached.ordinal) {
    int l2 = 0;
    if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, ordinal) != cudaSuccess) return 0;
    cached = {.ordinal = ordinal, .l2 = l2};
  }
  const auto l2 = static_cast<std::size_t>(std::max(0, cached.l2));
  return l2 >= kMinSplatL2 ? l2 / 2 : 0;
}

// in_l2: the steps keep each sum in half the L2. Otherwise (a card with less than 32 MB of L2, or a job of
// which not even one pass fits there) one step per job on a single buffer the size of the largest: the eight
// sums of the fusion at once weighed 501 MB at 960 × 576 (1.9 GB at 1920 × 1088), the largest job alone 144
// MB. Same kernels and same sums job by job.
struct SplatStaging {
  std::array<int, kMaxSplatJobs> channels{};
  std::size_t bytes = 0;
  bool in_l2 = false;
};

std::optional<SplatStaging> stage_splats(std::span<const KernelOps::SplatJob> jobs, std::size_t total) {
  if (total <= kMinSplatL2 / 2) return std::nullopt;
  const std::size_t budget = splat_l2_budget();
  if (budget != 0 && total <= budget) return std::nullopt;
  std::array<std::size_t, kMaxSplatJobs> planes{};
  std::array<int, kMaxSplatJobs> pushed{};
  for (std::size_t i = 0; i < jobs.size(); ++i) {
    const KernelOps::SplatJob& job = jobs[i];
    // The full batch reads all its inputs before writing. Keep this order if they share a buffer with an
    // output, even if their slices are distinct.
    if (std::ranges::any_of(jobs, [&](const KernelOps::SplatJob& other) {
          return other.source.handle == job.out.handle || other.motion.handle == job.out.handle;
        }))
      return std::nullopt;
    planes[i] =
        static_cast<std::size_t>(width_of(job.source)) * static_cast<std::size_t>(height_of(job.source));
    pushed[i] = pushed_planes(job);
  }
  SplatStaging plan;
  plan.in_l2 =
      gmfss_splat::stage_jobs(std::span(planes).first(jobs.size()), std::span(pushed).first(jobs.size()),
                              budget, std::span(plan.channels).first(jobs.size()));
  for (std::size_t i = 0; i < jobs.size(); ++i) {
    const int channels = plan.channels[i];
    if (channels == 0) return std::nullopt;
    plan.bytes = std::max(plan.bytes, gmfss_splat::aligned_bytes(soft_splat_sums_bytes(
                                          width_of(jobs[i].source), height_of(jobs[i].source), channels)));
  }
  return plan;
}

std::size_t index_splats(std::span<const KernelOps::SplatJob> jobs) {
  std::size_t bytes = 0;
  for (const auto& job : jobs) {
    if (pushed_planes(job) > kMaxIndexedSplatChannels) return 0;
    const std::size_t needed = indexed_splat_bytes(width_of(job.source), height_of(job.source));
    if (needed == 0) return 0;
    bytes = std::max(bytes, needed);
  }
  return bytes;
}

cudaError_t launch_splat_batch(SoftSplatBatch& batch, float* sums, std::size_t bytes, cudaStream_t stream) {
  std::size_t elements = 0;
  for (int j = 0; j < batch.count; ++j) {
    SoftSplatParams& p = batch.jobs[j];
    p.sums = sums + elements;
    const auto aligned = gmfss_splat::aligned_bytes(soft_splat_sums_bytes(p.width, p.height, p.channels));
    elements += aligned / sizeof(*sums);
  }
  return launch_soft_splat_all(batch, sums, bytes, stream);
}

// Each step applies the same FP32 splat. The first batch accumulates the denominator shared by all channels.
// The following ones only clear their numerators.
cudaError_t launch_staged_splats(const SoftSplatBatch& batch, const SplatStaging& plan, float* sums,
                                 cudaStream_t stream) {
  SoftSplatBatch stage{
      .count = 1, .fill = batch.fill, .fill_count = batch.fill_count, .fill_value = batch.fill_value};
  for (int j = 0; j < batch.count; ++j) {
    const SoftSplatParams& job = batch.jobs[j];
    const auto plane = static_cast<std::size_t>(job.width) * static_cast<std::size_t>(job.height);
    const int stage_planes = plan.channels[static_cast<std::size_t>(j)];
    for (int first = 0; first < job.channels;) {
      const int count = std::min(job.channels - first, stage_planes);
      const std::size_t offset = static_cast<std::size_t>(first) * plane * sizeof(std::uint16_t);
      SoftSplatParams p = job;
      p.source = static_cast<const std::byte*>(job.source) + offset;
      if (job.out_pitch >= 0)
        p.out = static_cast<std::byte*>(job.out) +
                (job.out_pitch == 0 ? offset : static_cast<std::size_t>(first) * sizeof(std::uint16_t));
      p.out_first = first;
      p.sums = sums;
      p.channels = count;
      p.weight_planes = stage_planes;
      p.reuse_weights = first != 0;
      first += count;
      stage.jobs[0] = p;
      const auto planes_to_clear = static_cast<std::size_t>(count) + (p.reuse_weights ? 0U : 1U);
      const auto bytes = planes_to_clear * plane * sizeof(float);
      if (const cudaError_t result = launch_soft_splat_all(stage, sums, bytes, stream); result != cudaSuccess)
        return result;
      stage.fill = nullptr;
    }
  }
  return cudaSuccess;
}

std::expected<void, Refusal> launch_splats(SplatPlan& plan, const std::optional<SplatStaging>& staging,
                                           float* sums, std::size_t bytes, bool indexed,
                                           cudaStream_t stream) {
  const auto push = [&] {
    if (indexed) return launch_indexed_splats(plan.batch, sums, bytes, stream);
    if (staging) return launch_staged_splats(plan.batch, *staging, sums, stream);
    return launch_splat_batch(plan.batch, sums, bytes, stream);
  };
  return cuda_check(push(), "soft_splat<<<>>>");
}

}  // namespace

std::expected<void, Refusal> CudaBackend::gmfss_frames(const Tensor& a, const Tensor& b,
                                                       const Tensor& frames) {
  if (!fp16_planes(a, 3) || !fp16_planes(b, 3) || a.shape.dims != b.shape.dims) {
    return refuse(RefusalCode::ShapeInvalid, "gmfss_frames: two RGB FP16 frames of the same size expected");
  }
  if (!fp16_planes(frames, kernels::kGmfssFramePlanes) ||
      !kernels::rife_fits(width_of(a), height_of(a), width_of(frames), height_of(frames))) {
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("gmfss_frames: FP16 tensor 1×{}×h×w, multiples of 64 at least equal to "
                              "the frame {}x{}, expected",
                              kernels::kGmfssFramePlanes, width_of(a), height_of(a)));
  }
  const kernels::RifeGeometry g =
      kernels::rife_window(width_of(a), height_of(a), width_of(frames), height_of(frames));
  if (auto ok = bind(); !ok) return ok;
  const RifeInputParams params{.a = tensor_address(a),
                               .b = tensor_address(b),
                               .width = g.width,
                               .height = g.height,
                               .padded_width = g.padded_width,
                               .padded_height = g.padded_height,
                               .left = g.left,
                               .top = g.top,
                               .black = 0.0F,  // the chain ingests in limited range: black is 0
                               .input = tensor_address(frames),
                               .planes = kernels::kGmfssFramePlanes,
                               .replicate = true};
  if (auto ok = order({a.handle, b.handle}, {frames.handle}); !ok) return ok;
  GpuTiming& timing = stage("GMFSS input");
  timing.begin(stream_);
  auto launched = cuda_check(launch_rife_input(params, stream_), "rife_input<<<>>> (GMFSS)");
  timing.end(stream_);
  return launched;
}

cudaError_t CudaBackend::reserve_splat_sums(std::size_t bytes) {
  if (bytes <= splat_bytes_) return cudaSuccess;
  void* memory = nullptr;
  const auto allocation = cudaMallocAsync(&memory, bytes, stream_);
  if (allocation != cudaSuccess) return allocation;
  // Another lane may finish a splat from the old address. On OOM, it stays available for the accumulation,
  // which asks for less memory.
  if (splat_sums_ != nullptr) free_after_lanes(splat_sums_);
  splat_sums_ = static_cast<float*>(memory);
  splat_bytes_ = bytes;
  return cudaSuccess;
}

std::expected<bool, Refusal> CudaBackend::choose_splat_sums(std::size_t sums_bytes,
                                                            std::size_t indexed_bytes) {
  if (indexed_bytes != 0) {
    const auto allocation = reserve_splat_sums(indexed_bytes);
    if (allocation != cudaErrorMemoryAllocation) {
      if (auto ok = cuda_check(allocation, "cudaMallocAsync"); !ok) return std::unexpected(ok.error());
      return true;
    }
    static_cast<void>(cudaGetLastError());
    splat_index_oom_ = true;  // for the session: the memory is not freed from one frame to the next
    log(BackendLogLevel::Warn,
        std::format("GMFSS indexed splats: {} MiB refused, back to full sums for the session",
                    indexed_bytes >> 20));
  }
  if (auto ok = cuda_check(reserve_splat_sums(sums_bytes), "cudaMallocAsync"); !ok)
    return std::unexpected(ok.error());
  return false;
}

std::expected<void, Refusal> CudaBackend::soft_splat_fill(std::span<const KernelOps::SplatJob> jobs,
                                                          const Tensor& time, float t) {
  return soft_splat(jobs, time, t, {}, nullptr);
}

std::expected<void, Refusal> CudaBackend::gmfss_fuse_splats(Engine& engine, std::span<const SplatJob> jobs,
                                                            const Tensor& time, float t,
                                                            std::span<const Tensor> inputs,
                                                            std::span<Tensor> outputs) {
  auto* fusion = dynamic_cast<GmfssFusedEngine*>(&engine);
  const auto targets = fusion != nullptr ? fusion->packed_splats(inputs) : std::nullopt;
  if (!targets || jobs.size() != static_cast<std::size_t>(kMaxSplatJobs) || outputs.size() != 1)
    return refuse(RefusalCode::FormatUnsupported, "GMFSS: eight splats and a CUDA GridNet expected");

  std::array<SplatDestination, kMaxSplatJobs> direct{};
  std::array<bool, 6> matched{};
  for (std::size_t i = 0; i < jobs.size(); ++i) {
    const SplatJob& job = jobs[i];
    const auto found = std::ranges::find_if(*targets, [&](const auto& target) {
      const Tensor& plane = target.planar;
      return job.out.handle == plane.handle && job.out.offset == plane.offset &&
             job.out.shape == plane.shape && job.out.type == plane.type;
    });
    if (found == targets->end()) continue;  // the two RGB images stay in planes
    const auto rank = static_cast<std::size_t>(found - targets->begin());
    if (matched[rank])
      return refuse(RefusalCode::FormatUnsupported, "GMFSS: one GridNet slice per pushed splat");
    matched[rank] = true;
    direct[i] = {.pixels = found->pixels, .pitch = found->pitch};
  }
  if (!std::ranges::all_of(matched, [](bool ok) { return ok; }))
    return refuse(RefusalCode::FormatUnsupported, "GMFSS: features to push incomplete");
  if (auto ok = soft_splat(jobs, time, t, direct, fusion); !ok) return ok;
  return enqueue_gmfss_fused(*fusion, inputs, outputs, true);
}

std::expected<void, Refusal> CudaBackend::soft_splat(std::span<const SplatJob> jobs, const Tensor& time,
                                                     float t, std::span<const SplatDestination> direct,
                                                     const GmfssFusedEngine* fusion) {
  if (auto ok = check_splat_request(jobs.size(), time, t); !ok) return ok;
  std::size_t total = 0;
  for (const KernelOps::SplatJob& job : jobs) {
    if (auto ok = check_job(job, time); !ok) return ok;
    total += aligned_sums(job);
  }
  if (auto ok = bind(); !ok) return ok;
  const auto staging = stage_splats(jobs, total);
  const std::size_t sums_bytes = staging ? staging->bytes : total;
  // The fusion's eight splats can come out in planes or directly in C8. stage_splats checked that the outputs
  // overlap no input, since the jobs finish one after the other.
  // The indexed splats change the order of the FP32 sums: measurement card only (tuned_card).
  // reserved path: gmfss_indexed_splats
  const std::size_t indexed_bytes = !splat_index_oom_ && staging && staging->in_l2 &&
                                            tuned_card(properties_) && time.handle != 0 &&
                                            jobs.size() == static_cast<std::size_t>(kMaxSplatJobs)
                                        ? index_splats(jobs)
                                        : 0;
  const auto indexed = choose_splat_sums(sums_bytes, indexed_bytes);
  if (!indexed) return std::unexpected(indexed.error());
  const std::size_t bytes = *indexed ? indexed_bytes : sums_bytes;
  SoftSplatBatch batch{};
  SplatPlan plan{.batch = batch};
  // The sums under a fixed key: they change address as they grow.
  plan.writes.push_back(reinterpret_cast<std::uintptr_t>(&splat_sums_));
  if (fusion != nullptr) plan.writes.push_back(reinterpret_cast<std::uintptr_t>(fusion));
  plan.fill_at(time, t);
  for (std::size_t i = 0; i < jobs.size(); ++i) {
    const SplatDestination out = direct.empty() ? SplatDestination{} : direct[i];
    plan.add(jobs[i], out.pixels, out.pitch);
  }
  if (auto ok = order(plan.reads, plan.writes); !ok) return ok;
  GpuTiming& timing = stage("GMFSS splatting");
  timing.begin(stream_);
  auto launched = launch_splats(plan, staging, splat_sums_, bytes, *indexed, stream_);
  timing.end(stream_);
  return launched;
}

}  // namespace kirari::gpu::cuda
