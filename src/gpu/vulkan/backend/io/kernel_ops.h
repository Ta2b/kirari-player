// Noyaux de la chaîne (gpu/kernel_ops.h) sur le socle vk_compute : chaque appel vérifie ses
// tenseurs, puis rejoue un enregistrement fait au premier passage de ces mêmes paramètres
// (tampons, tailles, couleur, image), sur la file du backend. Rien ne s'alloue par image une
// fois les enregistrements faits, sauf pour une image décodée en mémoire hôte, recopiée dans
// un tampon d'envoi (décodage logiciel, tests).
//
// Une image décodée Vulkan se lit entre begin_vulkan_access et end_vulkan_access : sa
// disposition et sa file viennent de l'AVVkFrame, la soumission attend sa valeur et signale la
// suivante ; ses plans sont copiés côté GPU dans un tampon que lisent les noyaux YUV. Chaque
// DecodedFrame lue est gardée jusqu'à la fin de sa lecture GPU, constatée sans attente hôte.
#pragma once

#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stop_token>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "core/frame.h"
#include "core/inbox.h"
#include "core/ring.h"
#include "core/types.h"
#include "gpu/kernel_ops.h"
#include "gpu/tensor.h"
#include "gpu/vulkan/backend/sched/queue.h"
#include "gpu/vulkan/backend/sched/stage_clock.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/kernel_runner.h"
#include "gpu/vulkan/compute/kernel_types.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"

namespace kirari::gpu::vk {

// Le code de chaque opération, premier mot de son OpKey (P5.14) : deux opérations ne partagent jamais un
// code, sinon leurs enregistrements se confondraient dans le cache.
enum class OpCode : std::uint64_t {
  Resample = 1,
  RifeCrop = 2,
  Warp = 3,
  Ingest = 10,
  RifeInput = 40,
  ScoresStart = 41,
  FlowMaxStart = 42,
  RifeTime = 46,
  RifePair = 47,
  WriteRing = 50,
  FrameStats = 51,
  ReadRing = 52,
  Deband = 53,
  TensorPeak = 54,
  GmfssFrames = 55,
  GmfssSplats = 56,
};
constexpr std::array kOpCodes{
    OpCode::Resample,  OpCode::RifeCrop,    OpCode::Warp,         OpCode::Ingest,
    OpCode::RifeInput, OpCode::ScoresStart, OpCode::FlowMaxStart, OpCode::RifeTime,
    OpCode::RifePair,  OpCode::WriteRing,   OpCode::FrameStats,   OpCode::ReadRing,
    OpCode::Deband,    OpCode::TensorPeak,  OpCode::GmfssFrames,  OpCode::GmfssSplats};
static_assert(
    [] {
      for (std::size_t i = 0; i < kOpCodes.size(); ++i)
        for (std::size_t j = i + 1; j < kOpCodes.size(); ++j)
          if (kOpCodes[i] == kOpCodes[j]) return false;
      return true;
    }(),
    "deux opérations Vulkan partagent un code");

// Clé d'un enregistrement : quelques mots qui fixent tous ses paramètres, sans allocation.
struct OpKey {
  // Assez pour les enregistrements les plus longs (l'ingestion réduite et ses vues), avec de la marge.
  std::array<std::uint64_t, 256> words{};
  std::size_t size = 0;

  OpKey& add(OpCode code) { return add(static_cast<std::uint64_t>(code)); }
  OpKey& add(std::uint64_t v) {
    if (size < words.size()) words[size] = v;
    ++size;
    return *this;
  }
  bool valid() const { return size <= words.size(); }
  std::span<const std::uint64_t> used() const { return {words.data(), std::min(size, words.size())}; }
  friend bool operator==(const OpKey& a, const OpKey& b) {
    return a.size == b.size && std::ranges::equal(a.used(), b.used());
  }
};

class VulkanKernelOps final : public KernelOps {
 public:
  static constexpr std::size_t kMaxRecordings = 64;
  // Enregistrements d'une même opération qui ne diffèrent que par leurs mots de paramètre
  // (l'instant t) : pendant qu'une exécution lit les siens, la suivante en prend un autre.
  static constexpr std::uint32_t kParameterSlots = 3;
  static constexpr std::size_t kStagingSlots = 3;
  // Remises de tampons de transfert sans servir après lesquelles un tampon d'une autre forme
  // cède sa place : assez pour que deux formes en alternance gardent chacune les leurs.
  static constexpr std::uint64_t kStagingIdleUses = 256;
  // Envois d'images hôte en file pour le fil d'envoi ; au-delà, le fil du GPU attend les siens.
  static constexpr std::size_t kUploadBound = 8;

  VulkanKernelOps(VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines, BackendQueue& queue);
  VulkanKernelOps(const VulkanKernelOps&) = delete;
  VulkanKernelOps& operator=(const VulkanKernelOps&) = delete;
  VulkanKernelOps(VulkanKernelOps&&) = delete;
  VulkanKernelOps& operator=(VulkanKernelOps&&) = delete;
  // Attend la fin de tout ce que la file a reçu, puis libère images retenues, vues et tampons.
  ~VulkanKernelOps() override;

  std::expected<void, Refusal> ingest(const DecodedFrame& frame, const IngestSpec& spec,
                                      const Tensor& rgb) override;
  std::expected<void, Refusal> resample(const Tensor& in, kernels::Filter filter, const Tensor& out) override;
  std::expected<void, Refusal> rife_crop(const Tensor& padded, const Tensor& out) override;
  std::expected<void, Refusal> warp_blend(const Tensor& a, const Tensor& b, const Motion& motion, float t,
                                          const Tensor& out) override;
  std::expected<void, Refusal> warp_blend_poses(const Tensor& a, const Tensor& b, const Motion& motion,
                                                const Motion* previous, float t, const Tensor& out) override;
  std::expected<void, Refusal> warp_blend_ring(const Tensor& a, const Tensor& b, const Motion& motion,
                                               float t, const RingTarget& target) override;
  std::expected<void, Refusal> warp_blend_poses_ring(const Tensor& a, const Tensor& b, const Motion& motion,
                                                     const Motion* previous, float t,
                                                     const RingTarget& target) override;
  std::expected<void, Refusal> deband(const Tensor& rgb) override;
  // ingest() débande en une passe quand IngestSpec::deband est posé (même résultat que deband()).
  bool debands_on_ingest() const override { return true; }
  // Hors de KernelOps, pour la calibration d'un réseau quantifié : le plus grand |valeur| de
  // la fenêtre area de chaque tenseur de tensors (1 × C × H × W), cumulé dans le mot k de result (motifs de
  // float, atomicMax), sans remise à zéro.
  std::expected<void, Refusal> tensor_peaks(std::span<const Tensor> tensors, const kernels::Window& area,
                                            const BufferView& result);
  std::expected<void, Refusal> rife_input(const Tensor& a, const Tensor& b, float t,
                                          const Tensor& input) override;
  std::expected<void, Refusal> rife_time(const Tensor& input, float t) override;
  std::expected<void, Refusal> rife_pair(const Tensor& a, const Tensor& b, float t,
                                         const Tensor& input) override;
  std::expected<PairScores, Refusal> scores_now(const Tensor& a, const Tensor& b) override;
  std::expected<std::uint64_t, Refusal> scores_start(const Tensor& a, const Tensor& b) override;
  std::expected<PairScores, Refusal> scores_take(std::uint64_t ticket) override;
  // GMFSS Fortuna Union (io/gmfss.cpp) : l'entrée de la paire, et les splats poussés d'un instant.
  std::expected<void, Refusal> gmfss_frames(const Tensor& a, const Tensor& b, const Tensor& frames) override;
  std::expected<void, Refusal> soft_splat_fill(std::span<const SplatJob> jobs, const Tensor& time,
                                               float t) override;
  std::expected<std::uint64_t, Refusal> frame_stats_start(const Tensor& rgb,
                                                          kernels::FrameTransfer transfer) override;
  std::expected<std::optional<kernels::FrameStats>, Refusal> frame_stats_take(std::uint64_t ticket) override;
  std::expected<float, Refusal> flow_max_now(const Motion& motion) override;
  std::expected<std::uint64_t, Refusal> flow_max_start(const Motion& motion) override;
  std::expected<float, Refusal> flow_max_take(std::uint64_t ticket) override;
  std::expected<void, Refusal> write_ring(const Tensor& rgb, const RingSlotDesc& slot,
                                          const RingWrite& sync) override;
  std::expected<void, Refusal> read_ring(const RingSlotDesc& slot, const RingWrite& sync,
                                         const Tensor& rgb) override;
  std::expected<void, Refusal> health() override { return queue_.health(); }
  // Copies hôte du verdict des noyaux (io/tensor_copy.cpp) : attendent la fin de toutes les voies.
  std::expected<void, Refusal> write_tensor(const Tensor& tensor, std::span<const std::byte> bytes) override;
  std::expected<void, Refusal> read_tensor(const Tensor& tensor, std::span<std::byte> bytes) override;
  // Le profil GPU de la lecture, étape par étape (sched/stage_clock.h) ; vide sans horodatage sur la file.
  std::vector<GpuStageSummary> gpu_profile() override;
  // L'horloge des étapes, pour les moteurs que le backend soumet ; nullptr sans horodatage.
  StageClock* clock() { return clock_.get(); }
  // A45-14 : la mémoire de la carte pour les statistiques, lue du budget du pilote.
  std::optional<DeviceMemory> device_memory() override;

  std::size_t recordings() const { return recordings_.size(); }
  std::size_t retained_frames() const { return retained_.size(); }
  std::size_t uploads_pending() const;   // copies d'images hôte en file ou en cours sur le fil d'envoi
  std::uint64_t uploads_queued() const;  // copies d'images hôte mises en file, depuis le début
  std::size_t plane_views() const { return plane_views_.size(); }  // images décodées lues en place
  std::size_t ingest_scratch() const {
    return ingest_scratch_.buffers();
  }  // tampons de travail de l'ingestion

 private:
  struct Cached {
    OpKey key;
    std::unique_ptr<Recording> recording;
    std::uint64_t used = 0;
  };
  // Une image YUV dans un tampon de l'appareil, et ce qu'il faut pour la remplir.
  struct Staging {
    kernels::Format format = kernels::Format::Nv12;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    Buffer buffer;  // Upload pour une image hôte, Device pour une image Vulkan
    YuvLayout layout;
    std::uint64_t busy_until = 0;  // valeur de la file après laquelle il est libre
    std::uint64_t used = 0;        // staging_uses_ à sa dernière remise
    std::uint64_t upload =
        0;  // dernier envoi hôte vers lui (uploads_queued_) ; occupé tant qu'il n'est pas fait
    // L'image décodée qu'il contient (mémo de copie) : une opération suivante sur la même image
    // (ingestion réduite puis pleine, par exemple) la relit sans la recopier. Valide tant que
    // l'image vit (le lot recycle les adresses) et que le tampon n'a pas reçu une autre image.
    const FrameData* held_ptr = nullptr;
    std::weak_ptr<const FrameData> held;
  };
  // Une image hôte à recopier dans un tampon d'envoi, par le fil d'envoi : chaque plan, ligne
  // par ligne. L'image est tenue le temps de la copie.
  struct UploadPlane {
    const std::byte* in = nullptr;
    std::size_t stride = 0;
    std::byte* out = nullptr;
    std::uint32_t pitch = 0;
    std::uint32_t row = 0;  // octets utiles par ligne
    std::uint32_t rows = 0;
  };
  struct Upload {
    std::shared_ptr<const FrameData> frame;
    std::array<UploadPlane, 3> planes;
    std::uint32_t count = 0;
  };
  struct Retained {
    std::shared_ptr<const FrameData> frame;
    std::uint64_t until = 0;
  };
  struct RingView {
    std::uint32_t generation = 0;
    std::uint32_t index = 0;
    std::uint64_t image = 0;
    VkImageView view = VK_NULL_HANDLE;
    std::uint64_t last_write = 0;
  };
  // Une image décodée prête à lire : sa vue YUV dans un tampon de transfert (staging), ou ses
  // plans lus en place (planes, staging SIZE_MAX), et son accès Vulkan ouvert s'il y en a un.
  struct Source {
    YuvView view;
    std::size_t staging = 0;
    VkImage image = VK_NULL_HANDLE;
    std::uint64_t pool = 0;  // pool_generation_ du lot de l'image ; 0 pour une image hôte
    std::optional<VulkanImageAccess> access;
    std::optional<YuvPlanes> planes;
  };
  // Les vues des deux plans d'une image décodée lue en place, gardées tant que son lot vit.
  struct PlaneViews {
    std::uint64_t image = 0;
    std::uint64_t pool = 0;
    std::array<VkImageView, 2> views{};
  };

  // Garder les poses : previous nul, la paire précédente était tenue.
  struct Poses {
    bool keep = false;
    const Motion* previous = nullptr;
  };
  // warp_blend vers out, ou vers le slot de ring quand out est nul (warp_blend_ring).
  std::expected<void, Refusal> warp(const Tensor& a, const Tensor& b, const Motion& motion,
                                    const Poses& poses, float t, const Tensor* out, const RingTarget* ring);
  // Le slot de write_ring : Rgba16Unorm de width × height, VkImage et sémaphore du même appareil, signal
  // impair après l'attente ; sa vue de stockage (ring_view).
  std::expected<VkImageView, Refusal> ring_slot(const RingSlotDesc& slot, const RingWrite& sync,
                                                std::uint32_t width, std::uint32_t height);
  // Soumet rec qui écrit le slot par view : attend wait_value (0 : rien), signale signal_value.
  std::expected<void, Refusal> submit_ring(std::string_view stage, Recording& rec, VkImageView view,
                                           const RingSlotDesc& slot, const RingWrite& sync);
  // Le mouvement précédent de warp_blend_poses : mêmes plans et même fenêtre que motion.
  static std::expected<void, Refusal> check_previous(const Motion& motion, const Motion* previous);
  // Recording de la clé, fait par body au premier passage, puis soumis sur la file.
  template <class Body>
  std::expected<Recording*, Refusal> recording(const OpKey& key, Body&& body);
  // Le même, avec des mots de paramètre (Recorder::parameter, dans l'ordre de body) hors de la
  // clé : l'instant t qui change à chaque image (un facteur 11011/3200 à 165 Hz en donne des
  // milliers) ne fait ni enregistrement neuf ni éviction. Parmi kParameterSlots enregistrements
  // de la clé : celui qui a déjà ces mots, sinon un à l'arrêt (mots réécrits), sinon un neuf,
  // sinon le plus ancien, attendu sur l'hôte (le GPU a kParameterSlots exécutions de retard).
  template <class Body>
  std::expected<Recording*, Refusal> recording_with(OpKey key, std::span<const std::uint32_t> parameters,
                                                    Body&& body);
  // Le Cached de key, ou nullptr.
  Cached* cached(const OpKey& key);
  // Retire les enregistrements dont la clé porte un tampon ou une image détruits depuis la
  // dernière recherche : leur poignée peut déjà désigner un autre objet (destroyed_log.h).
  void forget_destroyed();
  // Détruit une vue après l'avoir notée au journal des destructions (C45-03).
  void destroy_view(VkImageView view);
  // stage : le nom de l'étape au profil GPU (gpu_profile), le même que sous TensorRT quand il y en a un.
  std::expected<void, Refusal> submit(std::string_view stage, Recording& recording,
                                      std::span<const TimelinePoint> waits = {},
                                      std::span<const TimelinePoint> signals = {});
  void reclaim();
  // L'image prête à lire : en place si direct et si son lot le permet (échantillonnable, format
  // mutable, format multiplan connu), depuis le tampon qui la contient déjà (mémo), sinon
  // recopiée (le fil d'envoi pour une image hôte, le GPU pour une image Vulkan) dans un tampon
  // autre que avoid.
  std::expected<Source, Refusal> source(const DecodedFrame& frame, std::size_t avoid = SIZE_MAX,
                                        bool direct = true);
  // Le tampon qui contient déjà l'image, de la forme demandée et autre que avoid.
  std::optional<std::size_t> memo_for(const DecodedFrame& frame, kernels::Format format, std::uint32_t width,
                                      std::uint32_t height, std::size_t avoid) const;
  // Les plans de l'image lus en place : ses vues, créées à la première lecture.
  std::expected<YuvPlanes, Refusal> plane_views_for(VkImage image, kernels::Format format,
                                                    std::uint32_t width, std::uint32_t height);
  // Attend la file et détruit les vues de plans (changement de lot, fin de vie).
  void release_plane_views();
  // Les plans de l'image se lisent en place : créée échantillonnable à format mutable, au format
  // multiplan de format, dont les plans s'échantillonnent sur l'appareil.
  bool reads_in_place(const VulkanImageAccess& access, kernels::Format format);
  std::expected<std::size_t, Refusal> staging_for(kernels::Format format, std::uint32_t width,
                                                  std::uint32_t height, MemoryUse use, std::size_t avoid);
  // Met l'image hôte en file pour le fil d'envoi (lancé au premier appel), vers le tampon slot.
  std::expected<void, Refusal> upload(const DecodedFrame& frame, std::size_t slot,
                                      std::span<const UploadPlane> planes);
  // Attend que tout envoi en file soit fait : avant la soumission du lot (VkContext::before_flush)
  // et avant de rendre un tampon d'envoi. Refus : le fil d'envoi a cédé.
  std::expected<void, Refusal> uploads_wait();
  std::expected<void, Refusal> settle_lanes();
  std::expected<void, Refusal> copy_now(VkBuffer from, VkDeviceSize from_offset, VkBuffer to,
                                        VkDeviceSize to_offset, VkDeviceSize size);
  std::uint64_t uploads_done() const;
  void serve_uploads(const std::stop_token& stop);
  // Passage de l'image en GENERAL sur notre file (barrière depuis son état), puis sa copie plan
  // par plan vers son tampon (copy_image) ou rien d'autre (enter_image : lecture en place).
  void enter_image(VkCommandBuffer cb, const Source& src) const;
  void copy_image(VkCommandBuffer cb, const Source& src) const;
  // enter_image ou copy_image selon la source, dans l'enregistrement.
  Done prepare_image(Recorder& r, const Source& src) const;
  static void add_source(OpKey& key, const Source& src);
  std::expected<void, Refusal> submit_frames(Recording& recording, std::span<Source> sources,
                                             std::span<const DecodedFrame* const> frames);
  std::expected<VkImageView, Refusal> ring_view(const RingSlotDesc& slot);

  VkContext& context_;
  MemoryAllocator& memory_;
  PipelineCache& pipelines_;
  BackendQueue& queue_;
  KernelRunner runner_;
  std::unique_ptr<StageClock> clock_;  // nullptr : file sans horodatage
  // Tampons de travail des enregistrements d'ingestion, un jeu par forme : chaque image du lot du décodeur
  // a son enregistrement, mais pas sa propre copie de la chroma en float ni de l'image avant réduction.
  ScratchShare ingest_scratch_;
  std::vector<Cached> recordings_;
  RetiredRecordings retired_;  // sortis du cache, libérés à leur arrêt (après recordings_)
  std::uint64_t uses_ = 0;
  std::uint64_t destroyed_mark_ = 0;  // DestroyedLog::mark à la dernière purge
  std::vector<std::uint64_t> gone_;   // poignées détruites depuis, lues par forget_destroyed
  // Le lot d'images du décodeur en cours, gardé vivant : ses poignées ne peuvent pas passer à un
  // autre lot tant qu'on le tient. Un lot neuf change pool_generation_, qui entre dans les clés
  // des enregistrements qui copient depuis une image : ceux de l'ancien lot ne se rejouent plus.
  std::shared_ptr<const void> pool_;
  std::uintptr_t pool_id_ = 0;
  std::uint64_t pool_generation_ = 0;
  std::vector<Staging> staging_;
  std::uint64_t staging_uses_ = 0;
  std::vector<Retained> retained_;
  std::vector<PlaneViews> plane_views_;
  // Formats d'image dont l'échantillonnage des plans a été vérifié (reads_in_place), et verdict.
  std::vector<std::pair<std::uint32_t, bool>> plane_formats_;
  // Le fil d'envoi : les copies d'images hôte, hors du fil du GPU, attendues seulement quand le
  // lot part (uploads_wait), d'ordinaire déjà faites. Sa boîte reçoit les envois ; le compte des
  // envois faits et le refus du fil, sous uploads_mutex_, réveillent le fil du GPU.
  // uploads_queued_ n'est écrit que par le fil du GPU, uploads_done_ que par le fil d'envoi.
  Inbox<Upload> uploads_{{kUploadBound}};
  mutable std::mutex uploads_mutex_;
  std::condition_variable uploads_finished_;
  std::uint64_t uploads_queued_ = 0;
  std::uint64_t uploads_done_ = 0;
  std::optional<Refusal> upload_failure_;
  std::jthread upload_thread_;
  std::vector<RingView> ring_views_;
  std::uint32_t ring_generation_ = 0;
  // Mesures relues par l'hôte sans copie (scores_start, flow_max_start), kPendingReadbacks
  // emplacements à tour de rôle ; value : leur point sur la file, seul attendu par la relecture.
  // pair_reads_ en a un de plus, le dernier, à scores_now seul : il ne prend la place d'aucun ticket.
  struct PairRead {
    std::optional<Buffer> sums;
    std::optional<Buffer> worst;
    std::uint64_t ticket = 0;
    std::uint64_t value = 0;
    std::uint32_t blocks = 0;
    std::uint32_t width = 0;  // taille des images mesurées, pour l'écart de chaque bloc
    std::uint32_t height = 0;
    double area = 0.0;      // aire remplie de RIFE
    float levels = 219.0F;  // pas de luma de la source lors de la mesure
  };
  struct FlowRead {
    std::optional<Buffer> result;
    std::uint64_t ticket = 0;
    std::uint64_t value = 0;
    std::uint64_t points = 0;  // points comptés dans l'histogramme
  };
  std::array<PairRead, kPendingReadbacks + 1> pair_reads_;
  std::array<FlowRead, kPendingReadbacks> flow_reads_;
  // La mesure de la paire lancée dans slot, puis relue (attente hôte de cette mesure seule).
  std::expected<void, Refusal> pair_launch(PairRead& slot, const Tensor& a, const Tensor& b);
  std::expected<PairScores, Refusal> pair_read(const PairRead& slot);
  struct StatsRead {
    std::optional<Buffer> counts;
    std::uint64_t ticket = 0;
    std::uint64_t value = 0;
  };
  std::array<StatsRead, kPendingReadbacks> stats_reads_;
  std::uint64_t stats_tickets_ = 0;
  float pair_levels_ = 219.0F;      // pas de luma de la dernière source ingérée (kernels::pair_levels)
  std::uint64_t pair_tickets_ = 0;  // derniers tickets lancés, par sorte
  std::uint64_t flow_tickets_ = 0;
  // Le tampon d'un emplacement, agrandi au besoin une fois finie l'exécution qui l'écrit encore.
  std::expected<Buffer*, Refusal> readback(std::optional<Buffer>& buffer, VkDeviceSize bytes,
                                           std::uint64_t busy_until);
  // Les sommes des splats de GMFSS (float, le plus grand splat d'un instant), partagées par les splats l'un
  // après l'autre ; splat_busy_ : le ticket du dernier lot qui les a lues.
  std::optional<Buffer> splat_sums_;
  std::uint64_t splat_busy_ = 0;
  std::expected<BufferView, Refusal> splat_sums(VkDeviceSize bytes);
  std::vector<TimelinePoint> waits_;  // réutilisés d'un appel à l'autre
  std::vector<TimelinePoint> signals_;
};

}  // namespace kirari::gpu::vk
