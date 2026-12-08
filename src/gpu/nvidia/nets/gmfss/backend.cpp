// GMFSS Fortuna Union dans le backend CUDA : entrée du graphe « paire » depuis deux images RGB
// (gmfss_frames, le noyau de rife_input sans ses plans constants) et softmax splatting entre les deux graphes
// (soft_splat_fill, nets/gmfss/kernels.cu), l'instant de la fusion rempli au passage.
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
#include "gpu/nvidia/nets/rife/kernels.h"
#include "kernels/spec/gmfss.h"
#include "kernels/spec/rife.h"

namespace kirari::gpu::cuda {
namespace {

// FP16 1 × channels × h × w ; channels 0 : quelconque.
bool fp16_planes(const Tensor& tensor, std::int64_t channels) {
  return tensor.type == TensorType::F16 && tensor.handle != 0 && tensor.shape.dims[0] == 1 &&
         (channels == 0 || tensor.shape.dims[1] == channels) && tensor.shape.dims[1] > 0 &&
         tensor.shape.dims[2] > 0 && tensor.shape.dims[3] > 0;
}

int width_of(const Tensor& tensor) {
  return static_cast<int>(tensor.shape.dims[3]);
}
int height_of(const Tensor& tensor) {
  return static_cast<int>(tensor.shape.dims[2]);
}

void* address(const Tensor& tensor) {
  return reinterpret_cast<void*>(tensor.handle + tensor.offset);  // NOLINT(performance-no-int-to-ptr)
}

// Les plans poussés par un travail : ceux de la source.
int pushed_planes(const KernelOps::SplatJob& job) {
  return static_cast<int>(job.source.shape.dims[1]);
}

// Les sommes d'un travail, alignées comme cudaMalloc l'aurait fait : les travaux se suivent dans un tampon.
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
                  "soft_splat : source, mouvement (3 plans) et sortie FP16 de même taille attendus");
  }
  // La sortie n'est jamais une entrée : le splat lit la source et le mouvement de tous les travaux pendant
  // que la normalisation écrit les sorties. L'instant n'est ni lu ni écrit par un splat.
  const auto same = [](const Tensor& a, const Tensor& b) {
    return a.handle == b.handle && a.offset == b.offset;
  };
  if (same(job.out, job.motion) || same(job.out, job.source))
    return refuse(RefusalCode::ShapeInvalid, "soft_splat : la sortie est l'une des entrées");
  if (time.handle != 0 &&
      (job.source.handle == time.handle || job.motion.handle == time.handle || job.out.handle == time.handle))
    return refuse(RefusalCode::ShapeInvalid, "soft_splat_fill : l'instant partage la mémoire d'un splat");
  if (!(job.s >= 0.0F && job.s <= 1.0F))
    return refuse(RefusalCode::FieldOutOfRange, std::format("soft_splat : instant {} hors de [0, 1]", job.s));
  return {};
}

std::expected<void, Refusal> check_splat_request(std::size_t jobs, const Tensor& time, float t) {
  if (time.handle != 0 && !fp16_planes(time, 0))
    return refuse(RefusalCode::ShapeInvalid, "soft_splat_fill : instant FP16 1 × c × h × w attendu");
  if (!(t >= 0.0F && t <= 1.0F))
    return refuse(RefusalCode::FieldOutOfRange,
                  std::format("soft_splat_fill : instant {} hors de [0, 1]", t));
  if (jobs == 0 || jobs > static_cast<std::size_t>(kMaxSplatJobs))
    return refuse(RefusalCode::FieldOutOfRange,
                  std::format("soft_splat : {} splats en un passage, de 1 à {}", jobs, kMaxSplatJobs));
  return {};
}

// Les paramètres des lancements d'un lot de splats, travail par travail.
struct SplatPlan {
  SoftSplatBatch& batch;
  std::vector<std::uintptr_t> reads;
  std::vector<std::uintptr_t> writes;

  void add(const KernelOps::SplatJob& job, void* pixels, int pitch) {
    batch.jobs[batch.count++] = SoftSplatParams{.source = address(job.source),
                                                .motion = address(job.motion),
                                                .width = width_of(job.source),
                                                .height = height_of(job.source),
                                                .channels = pushed_planes(job),
                                                .s = job.s,
                                                .out = pixels != nullptr ? pixels : address(job.out),
                                                .out_pitch = pitch};
    reads.push_back(job.source.handle);
    reads.push_back(job.motion.handle);
    writes.push_back(job.out.handle);
  }

  void fill_at(const Tensor& time, float t) {
    if (time.handle == 0) return;
    batch.fill = address(time);
    batch.fill_count = 1;
    for (const auto d : time.shape.dims) batch.fill_count *= static_cast<std::size_t>(d);
    batch.fill_value = t;
    writes.push_back(time.handle);
  }
};

constexpr std::size_t kMinSplatL2 = std::size_t{32} * 1024 * 1024;

// Le tampon partage le L2 avec les entrées, les sorties et les autres voies de calcul.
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

struct SplatStaging {
  std::array<int, kMaxSplatJobs> channels{};
  std::size_t bytes = 0;
};

std::optional<SplatStaging> stage_splats(std::span<const KernelOps::SplatJob> jobs, std::size_t total) {
  if (total <= kMinSplatL2 / 2) return std::nullopt;
  const std::size_t budget = splat_l2_budget();
  if (budget == 0 || total <= budget) return std::nullopt;
  SplatStaging plan;
  for (std::size_t i = 0; i < jobs.size(); ++i) {
    const KernelOps::SplatJob& job = jobs[i];
    // Le lot intégral lit toutes ses entrées avant d'écrire. Conserver cet ordre si elles se partagent
    // un tampon avec une sortie, même si leurs tranches sont distinctes.
    if (std::ranges::any_of(jobs, [&](const KernelOps::SplatJob& other) {
          return other.source.handle == job.out.handle || other.motion.handle == job.out.handle;
        }))
      return std::nullopt;
    const int width = width_of(job.source);
    const int height = height_of(job.source);
    const auto plane = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    const int channels = gmfss_splat::stage_channels(plane, pushed_planes(job), budget);
    if (channels == 0) return std::nullopt;
    plan.channels[i] = channels;
    plan.bytes =
        std::max(plan.bytes, gmfss_splat::aligned_bytes(soft_splat_sums_bytes(width, height, channels)));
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

// Chaque étape applique le même splat FP32. Le premier lot accumule le dénominateur commun à tous les
// canaux. Les suivants effacent leurs numérateurs seulement.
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
    return refuse(RefusalCode::ShapeInvalid, "gmfss_frames : deux images RGB FP16 de même taille attendues");
  }
  if (!fp16_planes(frames, kernels::kGmfssFramePlanes) ||
      !kernels::rife_fits(width_of(a), height_of(a), width_of(frames), height_of(frames))) {
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("gmfss_frames : tenseur FP16 1×{}×h×w, multiples de 64 au moins égaux à "
                              "l'image {}x{}, attendu",
                              kernels::kGmfssFramePlanes, width_of(a), height_of(a)));
  }
  const kernels::RifeGeometry g =
      kernels::rife_window(width_of(a), height_of(a), width_of(frames), height_of(frames));
  if (auto ok = bind(); !ok) return ok;
  const RifeInputParams params{.a = address(a),
                               .b = address(b),
                               .width = g.width,
                               .height = g.height,
                               .padded_width = g.padded_width,
                               .padded_height = g.padded_height,
                               .left = g.left,
                               .top = g.top,
                               .black = 0.0F,  // la chaîne ingère en plage limitée : le noir vaut 0
                               .input = address(frames),
                               .planes = kernels::kGmfssFramePlanes,
                               .replicate = true};
  if (auto ok = order({a.handle, b.handle}, {frames.handle}); !ok) return ok;
  GpuTiming& timing = stage("entrée de GMFSS");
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
  // Une autre voie peut terminer un splat depuis l'ancienne adresse. En cas d'OOM, elle reste disponible
  // pour l'accumulation qui demande moins de mémoire.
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
    splat_index_oom_ = true;  // pour la séance : la mémoire ne se libère pas d'une image à l'autre
    log(BackendLogLevel::Warn,
        std::format("splats indexés de GMFSS : {} Mio refusés, retour aux sommes pleines pour la séance",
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
    return refuse(RefusalCode::FormatUnsupported, "GMFSS : huit splats et un GridNet CUDA attendus");

  std::array<SplatDestination, kMaxSplatJobs> direct{};
  std::array<bool, 6> matched{};
  for (std::size_t i = 0; i < jobs.size(); ++i) {
    const SplatJob& job = jobs[i];
    const auto found = std::ranges::find_if(*targets, [&](const auto& target) {
      const Tensor& plane = target.planar;
      return job.out.handle == plane.handle && job.out.offset == plane.offset &&
             job.out.shape == plane.shape && job.out.type == plane.type;
    });
    if (found == targets->end()) continue;  // les deux images RVB restent en plans
    const auto rank = static_cast<std::size_t>(found - targets->begin());
    if (matched[rank])
      return refuse(RefusalCode::FormatUnsupported, "GMFSS : une tranche de GridNet par splat poussé");
    matched[rank] = true;
    direct[i] = {.pixels = found->pixels, .pitch = found->pitch};
  }
  if (!std::ranges::all_of(matched, [](bool ok) { return ok; }))
    return refuse(RefusalCode::FormatUnsupported, "GMFSS : caractéristiques à pousser incomplètes");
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
  // Les huit splats de la fusion peuvent sortir en plans ou directement en C8. stage_splats a vérifié que
  // les sorties ne recouvrent aucune entrée, puisque les travaux se terminent l'un après l'autre.
  const bool ada = properties_.major == 8 && properties_.minor == 9;
  const std::size_t indexed_bytes = !splat_index_oom_ && staging && ada && time.handle != 0 &&
                                            jobs.size() == static_cast<std::size_t>(kMaxSplatJobs)
                                        ? index_splats(jobs)
                                        : 0;
  const auto indexed = choose_splat_sums(sums_bytes, indexed_bytes);
  if (!indexed) return std::unexpected(indexed.error());
  const std::size_t bytes = *indexed ? indexed_bytes : sums_bytes;
  SoftSplatBatch batch{};
  SplatPlan plan{.batch = batch};
  // Les sommes sous une clé fixe : elles changent d'adresse en grandissant.
  plan.writes.push_back(reinterpret_cast<std::uintptr_t>(&splat_sums_));
  if (fusion != nullptr) plan.writes.push_back(reinterpret_cast<std::uintptr_t>(fusion));
  plan.fill_at(time, t);
  for (std::size_t i = 0; i < jobs.size(); ++i) {
    const SplatDestination out = direct.empty() ? SplatDestination{} : direct[i];
    plan.add(jobs[i], out.pixels, out.pitch);
  }
  if (auto ok = order(plan.reads, plan.writes); !ok) return ok;
  GpuTiming& timing = stage("splatting de GMFSS");
  timing.begin(stream_);
  auto launched = launch_splats(plan, staging, splat_sums_, bytes, *indexed, stream_);
  timing.end(stream_);
  return launched;
}

}  // namespace kirari::gpu::cuda
