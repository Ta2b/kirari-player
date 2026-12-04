// Noyaux GLSL de kernels/spec.h enregistrés dans un Recorder : chaque appel vérifie ses vues,
// prépare ses tables, puis ajoute ses dispatchs (barrières comprises). Rien ne s'exécute avant
// la soumission de l'enregistrement, qui peut ensuite être rejoué sans rien recalculer.
// Refus communs : InputMismatch (taille, format ou disposition hors contrat), FieldOutOfRange
// (instant, pic ou noir hors de leur plage), FeatureUnavailable (float16 sans stockage 16 bits),
// ceux du Recorder et du cache de pipelines.
#pragma once

#include <cstdint>
#include <span>

#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/image.h"
#include "gpu/vulkan/compute/kernel_types.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"
#include "gpu/vulkan/compute/refuse.h"
#include "gpu/vulkan/compute/weights.h"
#include "kernels/spec/frame_stats.h"
#include "kernels/spec/resample.h"
#include "kernels/spec/rife.h"
#include "kernels/spec/warp.h"

namespace kirari::gpu::vk {

class KernelRunner {
 public:
  KernelRunner(const VkContext& context, PipelineCache& pipelines)
      : context_(&context), pipelines_(&pipelines) {}

  // YUV → tenseur RGB 3 plans de mêmes dimensions (ref yuv_to_rgb) : chroma 4:2:0 rééchantillonnée
  // par chroma, depuis le siting de color.
  Done ingest(Recorder& recorder, const YuvView& src, const ColorSpec& color, const TensorView& dst,
              kernels::Filter chroma = kernels::kChainChromaFilter);
  // Même ingestion depuis les plans d'une image décodée lus en place (kernels_planes.cpp) : mêmes
  // résultats que depuis sa copie serrée. Les plans sont lus en VK_IMAGE_LAYOUT_GENERAL.
  Done ingest(Recorder& recorder, const YuvPlanes& src, const ColorSpec& color, const TensorView& dst,
              kernels::Filter chroma = kernels::kChainChromaFilter);

  // Tenseur RGB → YUV quantifié du format de dst (ref rgb_to_yuv), chroma réduite vers le siting
  // de color (kOutputSiting pour la chaîne, kRifeSiting pour RIFE).
  Done output_yuv(Recorder& recorder, const TensorView& src, const ColorSpec& color, const YuvView& dst,
                  kernels::Filter chroma = kernels::kChainChromaFilter);

  // Tenseur RGB → image RGBA16 UNORM de mêmes dimensions, alpha opaque (ref to_rgba16).
  Done output_rgba16(Recorder& recorder, const TensorView& src, const StorageImage& dst);

  // Rééchantillonnage séparable d'un tenseur (ref resize) : dimensions paires dans [2, 16384].
  Done resize(Recorder& recorder, const TensorView& src, const TensorView& dst, kernels::Filter filter);
  // Même passe avec les tables de l'appelant (wx : largeurs, wy : hauteurs), par exemple celles de
  // la réduction fusionnée à l'ingestion ; des tables d'autres dimensions sont refusées.
  Done resize(Recorder& recorder, const TensorView& src, const TensorView& dst, const WeightTable& wx,
              const WeightTable& wy);

  // Remplissage mod-64 centré, bords noir studio (ref rife_pad) : padded a la taille remplie
  // de rife_geometry(src) et le format de src.
  Done rife_pad(Recorder& recorder, const YuvView& src, const YuvView& padded);
  Done rife_pad(Recorder& recorder, const YuvPlanes& src, const YuvView& padded);
  // Recadrage de la fenêtre de rife_geometry(dst) dans une sortie remplie (ref rife_crop).
  Done rife_crop(Recorder& recorder, const YuvView& padded, const YuvView& dst);
  Done rife_crop(Recorder& recorder, const TensorView& padded, const TensorView& dst);
  // Plans constants 6 à 10 du tenseur d'entrée de RIFE (11 plans pw × ph), t dans [0, 1].
  Done rife_constants(Recorder& recorder, const TensorView& input, float t);
  // Le plan 6 seul, à l'instant t de ]0, 1[ : l'instant suivant d'une entrée déjà remplie, les
  // images et le maillage laissés tels quels.
  //
  // L'instant de ces noyaux et de warp_blend est un mot de
  // paramètre de l'enregistrement (Recorder::parameter), dans l'ordre de leurs appels : le
  // backend le réécrit pour rejouer l'enregistrement à un autre instant.
  Done rife_time(Recorder& recorder, const TensorView& input, float t);

  // a et b déformés par le mouvement et mélangés à l'instant t de ]0, 1[ (ref warp_blend_at ;
  // t = 1/2 : warp_blend). Tous les tenseurs de même précision.
  // poses.keep : l'instant de chaque pixel réglé d'après poses.previous (ref warp_blend_poses).
  Done warp_blend(Recorder& recorder, const TensorView& a, const TensorView& b, const MotionView& motion,
                  float t, const TensorView& dst, const PoseView& poses = {});
  // Le même, écrit dans le slot du ring par sa vue de stockage R16G16B16A16_UNORM (VK_IMAGE_LAYOUT_GENERAL,
  // de la taille de a) : les codes que ring_store écrirait du tenseur de warp_blend, au bit près.
  Done warp_blend_ring(Recorder& recorder, const TensorView& a, const TensorView& b, const MotionView& motion,
                       float t, VkImageView slot, const PoseView& poses = {});

  // Extensions de la tranche verticale (gpu/kernel_ops.h), sur des tenseurs RGB déjà ingérés.
  //
  // Plans 0 à 5 de l'entrée de RIFE : a et b (w × h) dans la fenêtre de rife_geometry(w, h) de
  // input (planes plans : 11 pour RIFE, dont les plans 6 à 10 restent à rife_constants), black autour, ou
  // le pixel le plus proche de l'image si replicate (l'entrée de la paire de GMFSS).
  Done rife_frames(Recorder& recorder, const TensorView& a, const TensorView& b, const TensorView& input,
                   float black, std::uint32_t planes = kernels::kRifeInputChannels, bool replicate = false);
  // GMFSS Fortuna Union (kernels_gmfss.cpp, kernels/spec/gmfss.h). Le softmax splatting de source par motion
  // (3 plans fx, fy, z de même taille, pour t = 1) à l'instant s de [0, 1], dans out (les plans de source,
  // une tranche d'un tenseur plus grand possible) : sums (au moins splat_sums_bytes) remis à zéro, les sommes
  // atomiques, puis la normalisation. s est un mot de paramètre.
  Done soft_splat(Recorder& recorder, const TensorView& source, const TensorView& motion, float s,
                  const TensorView& out, const BufferView& sums);
  // L'entrée « time » de la fusion : chaque élément de time à t de [0, 1], mot de paramètre.
  Done gmfss_time(Recorder& recorder, const TensorView& time, float t);
  // Octets des sommes de soft_splat pour une source de planes plans w × h : ses plans et les poids, en float.
  static VkDeviceSize splat_sums_bytes(std::uint32_t width, std::uint32_t height, std::uint32_t planes);
  // Écarts de luma BT.709 tirée du RGB par bloc 32 × 32 : sums reçoit la somme de chaque bloc
  // (block_count float), worst[0] le pire bloc en 1/256 de niveau (levels pas entre noir et
  // blanc), remis à zéro à chaque exécution.
  Done rgb_pair_diff(Recorder& recorder, const TensorView& a, const TensorView& b, const BufferView& sums,
                     const BufferView& worst, float levels);
  // Plus grand |déplacement| du mouvement dans sa fenêtre, en bits de float dans result[0].
  Done flow_max(Recorder& recorder, const MotionView& motion, const BufferView& result);
  // L'analyse d'une image RGB pour le grade (kernels/spec/frame_stats.h) : counts reçoit FrameCounts.
  Done frame_stats(Recorder& recorder, const TensorView& rgb, kernels::FrameTransfer transfer,
                   const BufferView& counts);
  // Le débandage de la source avant SPAN, sur place (ref::deband, au décalage près de ref/deband.h) : deux
  // passes par un tampon de travail de l'enregistrement.
  Done deband(Recorder& recorder, const TensorView& rgb);
  // Le même débandage de in dans out, de même forme et même précision, en une passe (l'ingestion qui
  // débande, KernelOps::debands_on_ingest).
  Done deband_into(Recorder& recorder, const TensorView& in, const TensorView& out);
  // Le plus grand |valeur| de la fenêtre area de tous les plans de t, cumulé (atomicMax, motif de float) dans
  // le mot slot de result, sans remise à zéro : la calibration du SPAN FP8 (nets/span/derive.cpp).
  Done tensor_peak(Recorder& recorder, const TensorView& t, const kernels::Window& area,
                   const BufferView& result, std::uint32_t slot);

  // Fonction de transfert ou conversion de primaires, pixel par pixel (ref transfer).
  Done transfer(Recorder& recorder, TransferOp op, const TensorView& src, const TensorView& dst,
                const DisplayParams& display = {});

  // Coupe de scène sur les lumas de a et b : une somme partielle float par groupe 16 × 16 dans
  // partials (scene_partial_count valeurs), à additionner par scene_sum après l'exécution.
  Done scene_diff(Recorder& recorder, const YuvView& a, const YuvView& b, const BufferView& partials);
  Done scene_diff(Recorder& recorder, const YuvPlanes& a, const YuvPlanes& b, const BufferView& partials);
  // Dessins tenus : result[0] reçoit le pire écart, result[1 + by × blocs_x + bx] celui de
  // chaque bloc 32 × 32 (1 + block_count valeurs uint32) ; result[0] est remis à 0 à chaque
  // exécution.
  Done block_diff(Recorder& recorder, const YuvView& a, const YuvView& b, const BufferView& result);
  Done block_diff(Recorder& recorder, const YuvPlanes& a, const YuvPlanes& b, const BufferView& result);

  static std::uint32_t scene_partial_count(std::uint32_t width, std::uint32_t height);
  static std::uint32_t block_count(std::uint32_t width, std::uint32_t height);

 private:
  // rife_constants sur ses planes premiers plans : 11, ou 7 pour l'instant seul.
  Done rife_constant_planes(Recorder& recorder, const TensorView& input, float t, std::uint32_t planes);
  // warp_blend vers dst, ou vers le slot quand dst est nul.
  Done warp(Recorder& recorder, const TensorView& a, const TensorView& b, const MotionView& motion, float t,
            const TensorView* dst, VkImageView slot, const PoseView& poses);

  const VkContext* context_;
  PipelineCache* pipelines_;
};

// Somme en double des sommes partielles de scene_diff. Le score de RIFE la divise par l'aire
// remplie pw × ph (kernels::rife_geometry), puis se compare avec kernels::is_scene_cut.
double scene_sum(std::span<const float> partials);

}  // namespace kirari::gpu::vk
