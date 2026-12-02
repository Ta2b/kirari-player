// Sections : Réseau natif fusionné ; Réseau natif par paire ; IFNet natif.
//
// Le GridNet de la fusion de GMFSS Fortuna Union par les noyaux de nets/rife/native.cuh (--gmfss-native,
// docs/gmfss-natif.md), à la place de sa part du moteur TensorRT de la fusion ; l'IFNet (RIFE 4.26) reste un
// moteur TensorRT et lui donne son image. Les entrées sont celles de la fusion, en plans FP16 ; la sortie,
// les trois plans de l'image au double de la taille, bornés à [0, 1]. En-tête sans std::expected : il est lu
// par nvcc en C++20.

#pragma once

#include <array>
#include <cuda_runtime_api.h>
#include <memory>
#include <string>

#include "gpu/nvidia/nets/gmfss/parts.h"
#include "gpu/nvidia/nets/rife/net.h"
#include "prepare/gmfss_grid.h"
#include "prepare/gmfss_pair_grid.h"

// --- Réseau natif fusionné ---

namespace kirari::gpu::cuda {

// Les plans des entrées : warped0_1..3 et warped1_1..3 (3 + 64, 128 et 192 plans à la taille de la fusion,
// sa moitié et son quart), puis l'image de l'IFNet (3 plans).
struct GmfssNativeInputs {
  std::array<const void*, 3> warped0{};
  std::array<const void*, 3> warped1{};
  const void* rife = nullptr;
  bool packed_features = false;  // les splats ont écrit les six tranches de x1 à x3
};

// Les morceaux (GmfssNativeParts) : ligne 0, ligne 1 et ligne 2 (les convolutions qui écrivent un tenseur de
// ce niveau : 64 canaux à la taille de la fusion, 128 à la moitié, 192 au quart), puis la queue (la
// convolution d'avant le PixelShuffle, celle du PixelShuffle et conv_last, la tête).
class GmfssNativeNet : public GmfssNativeParts {
 public:
  // height × width : la taille de la fusion (multiples de 32). Les activations sont rangées une fois (deux
  // tenseurs qui vivent ensemble ne se recouvrent pas) dans une zone allouée ici ; chaque convolution est
  // réglée au banc sur stream pour les trois sommes, celles posées étant f32 partout. Rien et error rempli si
  // une convolution sort de ce que les noyaux font, ou sur une erreur CUDA (mémoire, banc).
  static std::unique_ptr<GmfssNativeNet> create(const prepare::GmfssGrid& grid, int height, int width,
                                                cudaStream_t stream, std::string& error,
                                                bool features_c8 = false, bool autotune = true,
                                                std::span<const GmfssConvTuned> known = {});
  // Le réseau sur stream : out reçoit 3 plans FP16 de 2·height × 2·width.
  virtual cudaError_t run(cudaStream_t stream, const GmfssNativeInputs& in, void* out) const = 0;
  // x1 à x3, avec les canaux de A puis B dans chaque pixel.
  virtual std::array<void*, 3> feature_inputs() const = 0;
  // Le placement par anneaux est essayé après le choix des précisions et de l'IFNet.
  virtual bool join_ready() const = 0;
  virtual void use_join(bool enabled) = 0;
  virtual bool tail_ready() const = 0;
  virtual void use_tail(bool enabled) = 0;
  virtual bool folded_tail_ready() const = 0;
  virtual void use_folded_tail(bool enabled) = 0;
  virtual bool planar_head_ready() const = 0;
  virtual void use_planar_head(bool enabled) = 0;
  virtual bool planar_ring_ready() const = 0;
  virtual std::string planar_ring_report() const = 0;
  virtual void use_planar_ring(bool enabled) = 0;
  // Les convolutions d'un morceau seul, sur ce que la zone garde : pour son temps.
  // La queue peut écrire dans un tampon externe, comme en lecture.
  virtual cudaError_t run_piece(cudaStream_t stream, int piece, void* out = nullptr) const = 0;
};

}  // namespace kirari::gpu::cuda

// --- Réseau natif par paire ---

// Le FeatureNet et le MetricNet natifs de GMFSS (--gmfss-native, docs/gmfss-natif.md), à la place de leur
// part du moteur TensorRT de la paire ; GMFlow et l'entrée du MetricNet restent le moteur du « flot »
// (prepare/gmfss_pair_split.h). Les entrées et les sorties sont celles de la paire, en plans FP16, pour que
// les splats et la fusion les lisent comme avant. En-tête sans std::expected : il est lu par nvcc en C++20.
//
// Les caractéristiques d'une image ne dépendent que d'elle : le moteur peut reprendre les trois sorties
// d'une image déjà passée dans features() si le lecteur a identifié la même source.

namespace kirari::gpu::cuda {

// Les sorties du FeatureNet pour une image : feature_1 (64 plans à la taille de la fusion), source_2 (128
// plans à la moitié) et source_3 (192 au quart).
struct GmfssPairFeatures {
  std::array<void*, prepare::kGmfssFeatureLevels> levels{};
};

// Les mouvements motion{k}_{l} de la paire (3 plans : le flot, que le moteur du flot écrit, puis la métrique,
// que metric() écrit), rangés k · 3 + l - 1.
struct GmfssPairMotion {
  std::array<void*, 6> motion{};
};

// Les morceaux (GmfssNativeParts) : le FeatureNet (0), dont la tête écrit les trois sorties, et le MetricNet
// (1), dont la tête est metric_out.
class GmfssPairNativeNet : public GmfssNativeParts {
 public:
  static constexpr int kFeatureNet = 0;
  static constexpr int kMetricNet = 1;
  // height × width : la taille de la fusion (multiples de 32), les images étant au double. Une zone pour les
  // deux réseaux, qui tournent l'un après l'autre sur un même flux ; chaque convolution est réglée au banc
  // sur stream pour les trois sommes, celles posées étant f32 partout. Rien et error rempli si une
  // convolution sort de ce que les noyaux font, ou sur une erreur CUDA (mémoire, banc).
  static std::unique_ptr<GmfssPairNativeNet> create(const prepare::GmfssPairNets& nets, int height, int width,
                                                    cudaStream_t stream, std::string& error,
                                                    bool autotune = true,
                                                    std::span<const GmfssConvTuned> known = {});
  // Le FeatureNet d'une image : trois plans FP16 de 2·height × 2·width (frames, ou frames + 3 plans pour la
  // seconde image).
  virtual cudaError_t features(cudaStream_t stream, const void* image,
                               const GmfssPairFeatures& out) const = 0;
  // Le MetricNet : in, les 14 plans de height × width que rend le moteur du flot ; la métrique, tanh × 10, va
  // au troisième plan des six mouvements, réduite de moitié (moyenne 2 × 2) et au quart (moyenne des quatre
  // pixels du centre de chaque 4 × 4) comme le Resize linéaire de la paire.
  virtual cudaError_t metric(cudaStream_t stream, const void* in, const GmfssPairMotion& motion) const = 0;
};

}  // namespace kirari::gpu::cuda

// --- IFNet natif ---

namespace kirari::gpu::cuda {

// IFNet de la fusion GMFSS. Entrées A/B et sortie en trois plans FP16, instant scalaire FP16.
class GmfssIfnetNative {
 public:
  virtual ~GmfssIfnetNative() = default;
  static std::unique_ptr<GmfssIfnetNative> create(const std::array<RifeNativePiece, 4>& pieces, int height,
                                                  int width, cudaStream_t stream, std::string& error,
                                                  bool autotune = true);
  virtual cudaError_t run(cudaStream_t stream, const void* a, const void* b, const void* time,
                          void* out) const = 0;
};

}  // namespace kirari::gpu::cuda
