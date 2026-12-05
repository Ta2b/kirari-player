// Noyaux de la chaîne sur tenseurs : enregistrements mis en cache, file, rééchantillonnage,
// recadrage RIFE, warp et mélange. Les images décodées sont dans io/frames.cpp, le ring
// dans io/ring.cpp.
#include "gpu/vulkan/backend/io/kernel_ops.h"

#include <algorithm>
#include <bit>
#include <format>
#include <optional>
#include <span>
#include <type_traits>

#include "gpu/vulkan/backend/io/kernel_ops_detail.h"
#include "kernels/spec/rife.h"

namespace kirari::gpu::vk {

namespace detail {

VkBuffer to_buffer(std::uintptr_t handle) {
  return from_bits<VkBuffer>(handle);
}

std::uint64_t handle_bits(VkBuffer buffer) {
  return to_bits(buffer);
}

std::unexpected<Refusal> contract_refusal(Refusal refusal) {
  // Le socle refuse une taille ou une disposition par InputMismatch ; le contrat de KernelOps
  // les nomme ShapeInvalid.
  if (refusal.code == RefusalCode::InputMismatch) refusal.code = RefusalCode::ShapeInvalid;
  return std::unexpected(std::move(refusal));
}

// Le plus de plans qu'un tenseur des noyaux porte.
constexpr std::int64_t kMaxTensorPlanes = 256;

std::expected<TensorView, Refusal> tensor_view(const Tensor& t, std::uint32_t planes, std::string_view what) {
  if (t.type != TensorType::F16 && t.type != TensorType::F32) {
    return std::unexpected(
        Refusal{RefusalCode::FormatUnsupported, std::format("{} : tenseur ni F16 ni F32", what)});
  }
  const auto& d = t.shape.dims;
  const auto fits = [](std::int64_t v) { return v >= 1 && v <= kernels::kMaxDimension; };
  if (d[0] != 1 || (planes != 0 && d[1] != planes) || d[1] < 1 || d[1] > kMaxTensorPlanes || !fits(d[2]) ||
      !fits(d[3])) {
    return std::unexpected(Refusal{
        RefusalCode::ShapeInvalid,
        std::format("{} : forme {}x{}x{}x{}, 1 x {} x h x w attendu", what, d[0], d[1], d[2], d[3], planes)});
  }
  if (t.handle == 0)
    return std::unexpected(Refusal{RefusalCode::ShapeInvalid, std::format("{} : sans tampon", what)});
  const Precision precision = t.type == TensorType::F16 ? Precision::F16 : Precision::F32;
  const auto w = static_cast<std::uint32_t>(d[3]);
  const auto h = static_cast<std::uint32_t>(d[2]);
  const auto c = static_cast<std::uint32_t>(d[1]);
  return TensorView{
      .buffer = {.buffer = to_buffer(t.handle), .offset = t.offset, .size = tensor_bytes(w, h, c, precision)},
      .width = w,
      .height = h,
      .planes = c,
      .precision = precision};
}

void add_view(OpKey& key, const TensorView& v) {
  key.add(handle_bits(v.buffer.buffer)).add(v.buffer.offset).add(v.width).add(v.height);
  key.add(v.planes).add(static_cast<std::uint64_t>(v.precision));
}

}  // namespace detail

using detail::add_view;
using detail::tensor_view;

namespace {

// Les noms du backend CUDA pour ses deux filtres, pour que les profils se comparent.
std::string_view resample_stage(kernels::Filter filter) {
  switch (filter) {
    case kernels::Filter::Spline36:
      return "agrandissement Spline36";
    case kernels::Filter::Area:
      return "réduction Area";
    case kernels::Filter::Bilinear:
      return "rééchantillonnage bilinéaire";
  }
  return "rééchantillonnage";
}

}  // namespace

// --- Vie de l'objet et soumission ---

VulkanKernelOps::VulkanKernelOps(VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines,
                                 BackendQueue& queue)
    : context_(context),
      memory_(memory),
      pipelines_(pipelines),
      queue_(queue),
      runner_(context, pipelines),
      clock_(StageClock::create(context, memory, queue)),
      destroyed_mark_(context.destroyed().mark()) {
  context_.before_flush([this] { return uploads_wait(); });
}

VulkanKernelOps::Cached* VulkanKernelOps::cached(const OpKey& key) {
  const auto found = std::ranges::find(recordings_, key, &Cached::key);
  return found == recordings_.end() ? nullptr : &*found;
}

void VulkanKernelOps::forget_destroyed() {
  retired_.collect();
  const DestroyedLog& log = context_.destroyed();
  if (log.mark() == destroyed_mark_) return;
  gone_.clear();
  const DestroyedLog::Read read = log.since(destroyed_mark_, gone_);
  destroyed_mark_ = read.mark;
  // Un mot de clé égal par hasard à une poignée détruite ne coûte qu'un nouvel enregistrement.
  std::erase_if(recordings_, [&](Cached& cached) {
    const std::span<const std::uint64_t> words(cached.key.words.data(),
                                               std::min(cached.key.size, cached.key.words.size()));
    const bool gone = !read.complete || std::ranges::any_of(words, [&](std::uint64_t w) {
      return std::ranges::contains(gone_, w);
    });
    if (gone) retired_.retire(std::move(cached.recording));
    return gone;
  });
}

VulkanKernelOps::~VulkanKernelOps() {
  // Le fil d'envoi finit ses copies (le lot en attend peut-être une) et s'arrête ; puis tout ce
  // que la file a reçu s'achève avant de rendre images, vues et tampons ; un GPU bloqué les
  // garde.
  if (upload_thread_.joinable()) {
    upload_thread_.request_stop();
    upload_thread_.join();
  }
  context_.before_flush({});
  release_plane_views();
  if (!context_.settle(queue_.lasts())) return;
  for (const RingView& v : ring_views_) destroy_view(v.view);
}

// C45-03 : une vue détruite entre au journal des destructions avant de partir, comme un tampon ou une image :
// le pilote en rend volontiers la poignée à la vue suivante, et un enregistrement clé sur l'ancienne (ring,
// plans d'une image décodée) serait rejoué vers un objet détruit.
void VulkanKernelOps::destroy_view(VkImageView view) {
  context_.destroyed().note(handle_word(view));
  context_.fn().vkDestroyImageView(context_.device(), view, nullptr);
}

std::expected<void, Refusal> VulkanKernelOps::submit(std::string_view stage, Recording& recording,
                                                     std::span<const TimelinePoint> waits,
                                                     std::span<const TimelinePoint> signals) {
  // Mesurée, l'étape part avec son estampille de fin : le lot que ses signaux font partir attend qu'elle
  // y soit (sinon elle attendrait la soumission suivante, et l'étape compterait l'intervalle).
  {
    const StageClock::Scope timed(clock_.get(), stage);
    if (auto ok = queue_.submit(recording, waits, signals, clock_ == nullptr); !ok) return ok;
  }
  if (clock_ != nullptr && !signals.empty()) {
    if (auto ok = queue_.flush(); !ok) return ok;
  }
  reclaim();
  return {};
}

void VulkanKernelOps::reclaim() {
  const auto completed = queue_.completed();
  if (!completed) return;
  std::erase_if(retained_, [&](const Retained& r) { return r.until <= *completed; });
  std::erase_if(ring_views_, [&](const RingView& v) {
    if (v.generation >= ring_generation_ || v.last_write > *completed) return false;
    destroy_view(v.view);
    return true;
  });
}

// --- Rééchantillonnage et recadrage ---

std::expected<void, Refusal> VulkanKernelOps::resample(const Tensor& in, kernels::Filter filter,
                                                       const Tensor& out) {
  auto src = tensor_view(in, 3, "rééchantillonnage : source");
  if (!src) return std::unexpected(src.error());
  auto dst = tensor_view(out, 3, "rééchantillonnage : cible");
  if (!dst) return std::unexpected(dst.error());
  if (filter == kernels::Filter::Area && (dst->width > src->width || dst->height > src->height)) {
    return std::unexpected(Refusal{RefusalCode::ShapeInvalid, "rééchantillonnage : Area n'agrandit pas"});
  }
  OpKey key;
  key.add(OpCode::Resample);
  add_view(key, *src);
  add_view(key, *dst);
  key.add(static_cast<std::uint64_t>(filter));
  auto rec = recording(key, [&](Recorder& r) { return runner_.resize(r, *src, *dst, filter); });
  if (!rec) return std::unexpected(rec.error());
  return submit(resample_stage(filter), **rec);
}

std::expected<void, Refusal> VulkanKernelOps::rife_crop(const Tensor& padded, const Tensor& out) {
  auto src = tensor_view(padded, 3, "recadrage RIFE : tenseur rempli");
  if (!src) return std::unexpected(src.error());
  auto dst = tensor_view(out, 3, "recadrage RIFE : sortie");
  if (!dst) return std::unexpected(dst.error());
  if (!kernels::rife_fits(static_cast<int>(dst->width), static_cast<int>(dst->height),
                          static_cast<int>(src->width), static_cast<int>(src->height))) {
    return std::unexpected(
        Refusal{RefusalCode::ShapeInvalid,
                std::format("recadrage RIFE : {}x{} rempli, multiples de {} d'au moins {}x{} attendus",
                            src->width, src->height, kernels::kRifeAlign, dst->width, dst->height)});
  }
  OpKey key;
  key.add(OpCode::RifeCrop);
  add_view(key, *src);
  add_view(key, *dst);
  auto rec = recording(key, [&](Recorder& r) { return runner_.rife_crop(r, *src, *dst); });
  if (!rec) return std::unexpected(rec.error());
  return submit("recadrage de RIFE", **rec);
}

// --- Warp et mélange ---

std::expected<void, Refusal> VulkanKernelOps::warp_blend(const Tensor& a, const Tensor& b,
                                                         const Motion& motion, float t, const Tensor& out) {
  return warp(a, b, motion, {}, t, &out, nullptr);
}

std::expected<void, Refusal> VulkanKernelOps::warp_blend_poses(const Tensor& a, const Tensor& b,
                                                               const Motion& motion, const Motion* previous,
                                                               float t, const Tensor& out) {
  if (auto ok = check_previous(motion, previous); !ok) return ok;
  return warp(a, b, motion, {.keep = true, .previous = previous}, t, &out, nullptr);
}

std::expected<void, Refusal> VulkanKernelOps::warp_blend_ring(const Tensor& a, const Tensor& b,
                                                              const Motion& motion, float t,
                                                              const RingTarget& target) {
  return warp(a, b, motion, {}, t, nullptr, &target);
}

std::expected<void, Refusal> VulkanKernelOps::warp_blend_poses_ring(const Tensor& a, const Tensor& b,
                                                                    const Motion& motion,
                                                                    const Motion* previous, float t,
                                                                    const RingTarget& target) {
  if (auto ok = check_previous(motion, previous); !ok) return ok;
  return warp(a, b, motion, {.keep = true, .previous = previous}, t, nullptr, &target);
}

std::expected<void, Refusal> VulkanKernelOps::check_previous(const Motion& motion, const Motion* previous) {
  const auto same_area = [&](const kernels::Window& w) {
    return w.x == motion.area.x && w.y == motion.area.y && w.width == motion.area.width &&
           w.height == motion.area.height;
  };
  if (previous != nullptr &&
      (previous->flow.shape.dims != motion.flow.shape.dims || !same_area(previous->area))) {
    return std::unexpected(Refusal{RefusalCode::ShapeInvalid,
                                   "poses : mouvement précédent d'autres plans ou d'une autre fenêtre"});
  }
  return {};
}

std::expected<void, Refusal> VulkanKernelOps::warp(const Tensor& a, const Tensor& b, const Motion& motion,
                                                   const Poses& poses, float t, const Tensor* out,
                                                   const RingTarget* ring) {
  if (!(t > 0.0F && t < 1.0F)) {
    return std::unexpected(
        Refusal{RefusalCode::FieldOutOfRange, std::format("warp : instant {} hors de ]0, 1[", t)});
  }
  auto va = tensor_view(a, 3, "warp : image a");
  if (!va) return std::unexpected(va.error());
  auto vb = tensor_view(b, 3, "warp : image b");
  if (!vb) return std::unexpected(vb.error());
  std::optional<TensorView> vo;
  VkImageView slot = VK_NULL_HANDLE;
  if (out != nullptr) {
    auto v = tensor_view(*out, 3, "warp : sortie");
    if (!v) return std::unexpected(v.error());
    vo = *v;
  } else {
    if (ring == nullptr || ring->slot == nullptr)
      return std::unexpected(Refusal{RefusalCode::InputMismatch, "warp : ni sortie ni slot du ring"});
    auto view = ring_slot(*ring->slot, ring->sync, va->width, va->height);
    if (!view) return std::unexpected(view.error());
    slot = *view;
  }
  auto flow = tensor_view(motion.flow, 4, "warp : flot");
  if (!flow) return std::unexpected(flow.error());
  auto mask = tensor_view(motion.mask, 1, "warp : masque");
  if (!mask) return std::unexpected(mask.error());
  std::optional<TensorView> before;
  if (poses.previous != nullptr) {
    auto v = tensor_view(poses.previous->flow, 4, "poses : flot précédent");
    if (!v) return std::unexpected(v.error());
    before = *v;
  }
  const MotionView mv{.flow = *flow,
                      .mask = *mask,
                      .area = motion.area,
                      .warp = motion.warp,
                      .pan_lock = motion.pan_lock,
                      .at_instant = motion.at_instant};
  const PoseView pv{.keep = poses.keep, .previous = before ? &*before : nullptr};
  OpKey key;
  key.add(OpCode::Warp);
  for (const TensorView* v : {&*va, &*vb, &*flow, &*mask}) add_view(key, *v);
  if (vo) add_view(key, *vo);
  key.add(detail::to_bits(slot));
  key.add(static_cast<std::uint64_t>(motion.area.x)).add(static_cast<std::uint64_t>(motion.area.y));
  key.add(static_cast<std::uint64_t>(motion.area.width)).add(static_cast<std::uint64_t>(motion.area.height));
  key.add(poses.keep ? 1 : 0);
  key.add(static_cast<std::uint64_t>(motion.warp));
  key.add(motion.pan_lock ? 1 : 0);
  key.add(motion.at_instant ? 1 : 0);
  if (before) add_view(key, *before);
  const std::array time{std::bit_cast<std::uint32_t>(t)};
  auto rec = recording_with(key, time, [&](Recorder& r) {
    return vo ? runner_.warp_blend(r, *va, *vb, mv, t, *vo, pv)
              : runner_.warp_blend_ring(r, *va, *vb, mv, t, slot, pv);
  });
  if (!rec) return std::unexpected(rec.error());
  if (vo) return submit("warp et mélange", **rec);
  return submit_ring("warp et mélange", **rec, slot, *ring->slot, ring->sync);
}

// --- Profil ---

std::vector<GpuStageSummary> VulkanKernelOps::gpu_profile() {
  return clock_ ? clock_->profile() : std::vector<GpuStageSummary>{};
}

}  // namespace kirari::gpu::vk
