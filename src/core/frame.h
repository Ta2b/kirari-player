// Image décodée et description de couleur : ce que media remet à gpu.
// Fait partie de core_types : aucune dépendance hors bibliothèque standard.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <optional>
#include <span>

#include "core/types.h"

namespace kirari {

// --- Horodatage ---

// Horodatage inconnu, partout où un pts tient dans un std::int64_t (DecodedFrame, ring,
// paquets). media traduit AV_NOPTS_VALUE de FFmpeg en kNoPts ; un module qui préfère
// std::optional (core/cadence) passe par known_pts et pts_or_unknown, les deux seules
// conversions. Un calcul sur un pts doit d'abord écarter kNoPts.
inline constexpr std::int64_t kNoPts = std::numeric_limits<std::int64_t>::min();

constexpr std::optional<std::int64_t> known_pts(std::int64_t pts_us) {
  if (pts_us == kNoPts) return std::nullopt;
  return pts_us;
}

constexpr std::int64_t pts_or_unknown(std::optional<std::int64_t> pts_us) {
  return pts_us.value_or(kNoPts);
}

// --- Format et couleur ---

enum class PixelFormat : std::uint8_t {
  Nv12,       // 8 bits, chroma entrelacée
  P010,       // 10 bits dans 16, chroma entrelacée
  P016,       // 16 bits, chroma entrelacée
  Yuv420p,    // 8 bits planaire
  Yuv420p10,  // 10 bits dans 16, planaire
  Yuv444p16,  // repli prouvé du ring
  Yuv422p16,  // 16 bits 4:2:2 planaire, décodage logiciel sous TensorRT seulement (DecoderOptions::host_422)
  Rgba16Unorm,  // format par défaut du ring
  Rgba8Unorm,
};

enum class ColorMatrix : std::uint8_t { Bt601, Bt709, Bt2020Ncl, Rgb };
enum class ColorRange : std::uint8_t { Limited, Full };
enum class Transfer : std::uint8_t { Bt1886, Srgb, Linear, Pq, Hlg };
enum class Primaries : std::uint8_t { Bt709, Bt601_625, Bt601_525, Bt2020, DciP3 };
enum class ChromaSiting : std::uint8_t { Left, Center, TopLeft };

// Métadonnées HDR10 : affichage de mastering (SMPTE ST 2086) et niveaux de lumière.
struct HdrMetadata {
  std::array<float, 6> primaries_xy{};  // R, G, B en (x, y)
  std::array<float, 2> white_xy{};
  float max_luminance = 0.0F;  // nits
  float min_luminance = 0.0F;  // nits
  float max_cll = 0.0F;        // nits, 0 si inconnu
  float max_fall = 0.0F;       // nits, 0 si inconnu
};

struct ColorInfo {
  ColorMatrix matrix = ColorMatrix::Bt709;
  ColorRange range = ColorRange::Limited;
  Transfer transfer = Transfer::Bt1886;
  Primaries primaries = Primaries::Bt709;
  ChromaSiting siting = ChromaSiting::Left;
  std::optional<HdrMetadata> hdr;
};

// --- Mémoire des pixels ---

// Où vivent les pixels d'une image.
enum class FrameMemory : std::uint8_t { Host, Cuda, Vulkan, D3d11, VaApi, VideoToolbox };

// État d'une image Vulkan entre deux soumissions, comme l'AVVkFrame le note.
struct VulkanImageState {
  std::uint32_t layout = 0;                   // VkImageLayout ; 0 : VK_IMAGE_LAYOUT_UNDEFINED
  std::uint32_t queue_family = 0xFFFF'FFFFU;  // VK_QUEUE_FAMILY_IGNORED : image partagée (CONCURRENT)
};

// Ce qu'une soumission qui lit une image Vulkan doit respecter (hwcontext_vulkan.h) : attendre
// wait_value, partir de state par sa première barrière, signaler signal_value.
struct VulkanImageAccess {
  std::uintptr_t semaphore = 0;    // VkSemaphore timeline de l'image
  std::uint64_t wait_value = 0;    // valeur courante de l'image
  std::uint64_t signal_value = 0;  // wait_value + 1
  VulkanImageState state;
  // Comment l'image a été créée (AVVulkanFramesContext) : ses usages (VkImageUsageFlags), ses
  // drapeaux (VkImageCreateFlags) et son format (VkFormat). Un lecteur en lit les plans en place
  // quand elle est échantillonnable à format mutable ; 0 : inconnu, il la copie.
  std::uint32_t usage = 0;
  std::uint32_t flags = 0;
  std::uint32_t format = 0;
};

// Propriétaire des pixels. media l'implémente autour d'une référence AVFrame ;
// la dernière copie de DecodedFrame relâchée rend le tampon à son pool.
class FrameData {
 public:
  virtual ~FrameData() = default;
  virtual FrameMemory memory() const = 0;
  virtual int plane_count() const = 0;
  // Mémoire hôte seulement : octets et pas de ligne du plan i.
  virtual std::span<const std::byte> host_plane(int plane) const = 0;
  virtual std::size_t host_stride(int plane) const = 0;
  // Mémoire GPU : pointeur natif du plan i (CUdeviceptr, VkImage, ID3D11Texture2D…).
  virtual std::uintptr_t native_plane(int plane) const = 0;
  // Mémoire GPU linéaire (Cuda) : pas de ligne du plan i, en octets. 0 pour une mémoire
  // opaque, dont le pilote seul connaît la disposition (VkImage, texture D3D11, surface
  // VA-API non exportée, CVPixelBuffer), et pour l'hôte, qui a host_stride.
  virtual std::size_t native_pitch(int plane) const = 0;
  // Ce qu'il faut attendre côté GPU avant de lire, 0 si rien : CUevent du flux de décodage
  // (Cuda), ou VkSemaphore timeline de l'AVVkFrame (Vulkan).
  virtual std::uintptr_t ready_event() const = 0;
  // Vulkan : la valeur du sémaphore timeline de ready_event qui marque la fin du décodage,
  // lue à la livraison. 0 pour un CUevent ou sans attente. Le lecteur garde l'image tant que
  // sa propre lecture n'est pas achevée côté GPU : FFmpeg peut la réécrire dès qu'elle revient
  // au pool. Ce n'est qu'un instantané : une lecture Vulkan passe par begin_vulkan_access.
  virtual std::uint64_t ready_value() const = 0;

  // Vulkan : ouvre l'accès à l'image le temps d'une soumission, sous le verrou de l'AVVkFrame.
  // Le décodeur peut garder l'image comme référence et la relire pendant que le lecteur la
  // tient : chaque soumission suit donc l'état noté dans l'image (valeur, disposition, file),
  // jamais l'instantané de la livraison. Chaque appel est suivi, sur le même thread, d'un
  // end_vulkan_access juste après vkQueueSubmit, sans attendre la fin du travail soumis.
  // Refus : image qui n'est pas en mémoire Vulkan (FormatUnsupported).
  virtual std::expected<VulkanImageAccess, Refusal> begin_vulkan_access() const {
    return std::unexpected(Refusal{RefusalCode::FormatUnsupported, "image sans accès Vulkan"});
  }
  // Ferme l'accès et rend le verrou. submitted : la soumission signale signal_value, qui
  // devient la valeur de l'image, et la laisse dans after. false : rien n'a été soumis, l'image
  // garde sa valeur et son état, sans quoi le décodeur attendrait une valeur jamais signalée.
  virtual void end_vulkan_access(const VulkanImageState& /*after*/, bool /*submitted*/) const {}

  // Mémoire native : le lot d'images (pool du décodeur) d'où vient celle-ci. Deux images du
  // même lot rendent le même numéro ; une poignée d'image ne désigne un autre objet qu'une fois
  // son lot détruit. native_pool garde le lot vivant tant que le pointeur rendu l'est : tant
  // qu'on le tient, aucun autre lot ne peut prendre son numéro. 0 et nul : image hôte.
  virtual std::uintptr_t native_pool_id() const { return 0; }
  virtual std::shared_ptr<const void> native_pool() const { return nullptr; }
};

// --- Image décodée et livraison ---

// Le repli de décodage travaille sur des dimensions paires (chroma 4:2:0, noyaux Vulkan et CUDA) : une
// source impaire perd sa dernière colonne ou ligne à l'ingestion. TrackInfo garde sa dimension logique ;
// seule la géométrie des pixels traités utilise cette conversion, dont le lecteur signale le recadrage.
constexpr int chain_dimension(int n) {
  return n - (n & 1);
}

// Le grain de synthèse AV1 d'une image (AV1 §6.8.20) : retiré au décodage, rendu à l'écran
// (docs/grain-av1.md). Les champs suivent la syntaxe d'AV1, comme AVFilmGrainAOMParams et pl_av1_grain_data.
struct FilmGrainAv1 {
  std::uint64_t seed = 0;
  int bit_depth = 8;  // de la source : l'amplitude du grain d'AV1 se compte à cette profondeur
  int num_points_y = 0;
  std::array<std::array<std::uint8_t, 2>, 14> points_y{};  // [n][0] : valeur, [n][1] : amplitude
  bool chroma_scaling_from_luma = false;
  std::array<int, 2> num_points_uv{};
  std::array<std::array<std::array<std::uint8_t, 2>, 10>, 2> points_uv{};
  int scaling_shift = 8;
  int ar_coeff_lag = 0;
  std::array<std::int8_t, 24> ar_coeffs_y{};
  std::array<std::array<std::int8_t, 25>, 2> ar_coeffs_uv{};
  int ar_coeff_shift = 6;
  int grain_scale_shift = 0;
  std::array<std::int8_t, 2> uv_mult{};
  std::array<std::int8_t, 2> uv_mult_luma{};
  std::array<std::int16_t, 2> uv_offset{};
  bool overlap = false;
};

struct DecodedFrame {
  SourceId id;  // identité explicite : le pool recycle les adresses
  int width = 0;
  int height = 0;
  PixelFormat format = PixelFormat::Nv12;
  ColorInfo color;
  std::int64_t pts_us = kNoPts;  // horodatage de présentation, microsecondes ; kNoPts si inconnu
  std::int64_t duration_us = 0;  // durée nominale, microsecondes
  std::uint32_t epoch = 0;       // incrémenté à chaque Flush ; une image d'une époque passée est jetée
  std::shared_ptr<const FrameData> data;
  // Abîmée au décodage (AV_FRAME_FLAG_CORRUPT, decode_error_flags) : montrée, mais ni reprise ni ancre de la
  // reprise de SPAN (chain/run/upscale_reuse.h).
  bool corrupt = false;
  // Le grain AV1 que le décodeur n'a pas appliqué (DecoderOptions::export_grain) ; nul : aucun.
  std::shared_ptr<const FilmGrainAv1> grain;
};

// Ce que media appelle pour livrer une image ; gpu l'implémente par sa boîte.
// false : la borne est atteinte, le producteur attend un Credit.
class FrameSink {
 public:
  virtual ~FrameSink() = default;
  virtual bool try_push(DecodedFrame&& frame) = 0;
};

}  // namespace kirari
