// GMFSS Fortuna Union entre ses deux graphes (gpu/kernel_ops.h, kernels/spec/gmfss.h) : l'entrée de la paire
// et le softmax splatting d'un instant, comme le backend TensorRT. Ses deux graphes ONNX passent par le
// chemin commun des réseaux (net/). Seul le splat poussé, sur la grille de sa source et sans couverture, est
// là : c'est celui de GMFSS seul (chain/run/upscale_gmfss.cpp) ; le reste est refusé en FormatUnsupported.
#include "kernels/spec/gmfss.h"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <format>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "gpu/vulkan/backend/io/kernel_ops.h"
#include "gpu/vulkan/backend/io/kernel_ops_detail.h"
#include "kernels/spec/rife.h"

namespace kirari::gpu::vk {
namespace {

using detail::add_view;
using detail::tensor_view;

// Les huit splats d'un instant de GMFSS seul, avec de la marge.
constexpr std::size_t kMaxSplatJobs = 16;

std::unexpected<Refusal> refuse_gmfss(RefusalCode code, std::string text) {
  return std::unexpected(Refusal{.code = code, .detail = std::move(text)});
}

struct SplatViews {
  TensorView source;
  TensorView motion;
  TensorView out;
  float s = 0.0F;
};

bool same_memory(const TensorView& a, const TensorView& b) {
  return a.buffer.buffer == b.buffer.buffer && a.buffer.offset == b.buffer.offset;
}

std::expected<SplatViews, Refusal> splat_views(const KernelOps::SplatJob& job) {
  const bool own_grid = job.grid.scale == 1.0F && job.grid.x == 0.0F && job.grid.y == 0.0F;
  if (job.pull || job.coverage || !own_grid)
    return refuse_gmfss(RefusalCode::FormatUnsupported,
                        "soft_splat : splat tiré, couverture ou autre grille absents du moteur Vulkan");
  auto source = tensor_view(job.source, 0, "soft_splat : source");
  if (!source) return std::unexpected(source.error());
  auto motion = tensor_view(job.motion, kernels::kGmfssMotionChannels, "soft_splat : mouvement");
  if (!motion) return std::unexpected(motion.error());
  auto out = tensor_view(job.out, source->planes, "soft_splat : sortie");
  if (!out) return std::unexpected(out.error());
  // La sortie n'est jamais une entrée : la normalisation l'écrit pendant que d'autres splats lisent encore.
  if (same_memory(*out, *source) || same_memory(*out, *motion))
    return refuse_gmfss(RefusalCode::ShapeInvalid, "soft_splat : la sortie est l'une des entrées");
  if (!(job.s >= 0.0F && job.s <= 1.0F))
    return refuse_gmfss(RefusalCode::FieldOutOfRange,
                        std::format("soft_splat : instant {} hors de [0, 1]", job.s));
  return SplatViews{.source = *source, .motion = *motion, .out = *out, .s = job.s};
}

}  // namespace

// --- Entrée de la paire ---

std::expected<void, Refusal> VulkanKernelOps::gmfss_frames(const Tensor& a, const Tensor& b,
                                                           const Tensor& frames) {
  auto va = tensor_view(a, 3, "gmfss_frames : image a");
  if (!va) return std::unexpected(va.error());
  auto vb = tensor_view(b, 3, "gmfss_frames : image b");
  if (!vb) return std::unexpected(vb.error());
  auto vf = tensor_view(frames, kernels::kGmfssFramePlanes, "gmfss_frames : entrée");
  if (!vf) return std::unexpected(vf.error());
  if (va->width != vb->width || va->height != vb->height ||
      !kernels::rife_fits(static_cast<int>(va->width), static_cast<int>(va->height),
                          static_cast<int>(vf->width), static_cast<int>(vf->height))) {
    return refuse_gmfss(
        RefusalCode::ShapeInvalid,
        std::format("gmfss_frames : deux images de même taille et un tenseur 1×{}×h×w, multiples "
                    "de {} d'au moins {}x{}, attendus",
                    kernels::kGmfssFramePlanes, kernels::kRifeAlign, va->width, va->height));
  }
  OpKey key;
  key.add(OpCode::GmfssFrames);
  for (const TensorView* view : {&*va, &*vb, &*vf}) add_view(key, *view);
  // La chaîne ingère en plage limitée : le noir vaut 0, et le bord recopie de toute façon l'image.
  auto rec = recording(key, [&](Recorder& r) {
    return runner_.rife_frames(r, *va, *vb, *vf, 0.0F, kernels::kGmfssFramePlanes, true);
  });
  if (!rec) return std::unexpected(rec.error());
  return submit("entrée de GMFSS", **rec);
}

// --- Splats d'un instant ---

std::expected<BufferView, Refusal> VulkanKernelOps::splat_sums(VkDeviceSize bytes) {
  if (!splat_sums_ || splat_sums_->size() < bytes) {
    // Un splat en file lit peut-être encore l'ancien : attendu avant de le rendre.
    if (splat_sums_ && splat_busy_ != 0) {
      if (auto ok = context_.wait_on_host(queue_.at(splat_busy_)); !ok) return std::unexpected(ok.error());
    }
    splat_sums_.reset();
    auto made = Buffer::create(context_, memory_, bytes, MemoryUse::Device);
    if (!made) return std::unexpected(made.error());
    splat_sums_.emplace(std::move(*made));
  }
  return splat_sums_->view();
}

std::expected<void, Refusal> VulkanKernelOps::soft_splat_fill(std::span<const SplatJob> jobs,
                                                              const Tensor& time, float t) {
  if (jobs.empty() || jobs.size() > kMaxSplatJobs)
    return refuse_gmfss(
        RefusalCode::FieldOutOfRange,
        std::format("soft_splat : {} splats en un passage, de 1 à {}", jobs.size(), kMaxSplatJobs));
  if (!(t >= 0.0F && t <= 1.0F))
    return refuse_gmfss(RefusalCode::FieldOutOfRange,
                        std::format("soft_splat_fill : instant {} hors de [0, 1]", t));
  std::vector<SplatViews> views;
  views.reserve(jobs.size());
  VkDeviceSize bytes = 0;
  for (const SplatJob& job : jobs) {
    auto v = splat_views(job);
    if (!v) return std::unexpected(v.error());
    bytes =
        std::max(bytes, KernelRunner::splat_sums_bytes(v->source.width, v->source.height, v->source.planes));
    views.push_back(*v);
  }
  std::optional<TensorView> instant;
  if (time.handle != 0) {
    auto vt = tensor_view(time, 0, "soft_splat_fill : instant");
    if (!vt) return std::unexpected(vt.error());
    if (std::ranges::any_of(views, [&](const SplatViews& v) {
          return v.source.buffer.buffer == vt->buffer.buffer || v.motion.buffer.buffer == vt->buffer.buffer ||
                 v.out.buffer.buffer == vt->buffer.buffer;
        }))
      return refuse_gmfss(RefusalCode::ShapeInvalid,
                          "soft_splat_fill : l'instant partage la mémoire d'un splat");
    instant = *vt;
  }
  auto sums = splat_sums(bytes);
  if (!sums) return std::unexpected(sums.error());
  OpKey key;
  key.add(OpCode::GmfssSplats);
  key.add(detail::handle_bits(sums->buffer)).add(instant ? 1U : 0U);
  if (instant) add_view(key, *instant);
  // Les instants sont des mots de paramètre, dans l'ordre du corps : celui de la fusion, puis chaque splat.
  std::vector<std::uint32_t> parameters;
  if (instant) parameters.push_back(std::bit_cast<std::uint32_t>(t));
  for (const SplatViews& v : views) {
    for (const TensorView* view : {&v.source, &v.motion, &v.out}) add_view(key, *view);
    parameters.push_back(std::bit_cast<std::uint32_t>(v.s));
  }
  auto rec = recording_with(key, parameters, [&](Recorder& r) -> Done {
    if (instant) {
      if (auto ok = runner_.gmfss_time(r, *instant, t); !ok) return ok;
    }
    for (const SplatViews& v : views) {
      if (auto ok = runner_.soft_splat(r, v.source, v.motion, v.s, v.out, *sums); !ok) return ok;
    }
    return {};
  });
  if (!rec) return std::unexpected(rec.error());
  if (auto ok = submit("splatting de GMFSS", **rec); !ok) return ok;
  splat_busy_ = queue_.ticket();
  return {};
}

}  // namespace kirari::gpu::vk
