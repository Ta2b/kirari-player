// La parité croisée des réseaux (décision Q2 de l'audit) : chaque réseau d'interpolation et de stabilisation
// passe de bout en bout dans le backend CUDA et dans le backend Vulkan en mode référence
// (gpu::kReferenceKernels : le direct de chaque couche, sommes en float), sur le même modèle ONNX et les
// mêmes images, par l'interface publique que le lecteur emploie (gpu::Backend, gpu::KernelOps), les deux
// modules chargés par dlopen. Les sorties se jugent comme le verdict des noyaux natifs
// (app/play/engines/kernel_verdict.h) : PSNR sur toute l'image et pire tuile 64 × 64, au seuil global plus
// strict de la parité. Le verdict du lecteur ne voit que SPAN ; ces tests voient RIFE, DistilDRBA,
// TemporalFix et GMFSS.
//
// Chaque jugement écrit une ligne dans le rapport KIRARI_PARITE_REPORT (node_parity.h), aux colonnes
// rangées comme celles des nœuds : réseau, PSNR (dB), seuil (dB), écart absolu maximal, pixels, PSNR de la
// pire tuile (dB).
#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

#include "backend_fixture.h"
#include "gpu/backend.h"
#include "kernels/image.h"

namespace kirari::test::cross {

// Au-dessus du verdict du lecteur (30 dB) : deux calculs du même réseau en FP16 doivent rester bien plus
// proches qu'un noyau faux (déduit, à mesurer sur la carte).
inline constexpr double kMinDb = 40.0;
inline constexpr double kTileMinDb = 25.0;

// La taille de travail des mesures, remplie en 640 × 384 (multiple de 64 comme de 128) : la fenêtre de RIFE
// y a un bord, que le recadrage retire comme en lecture.
inline constexpr int kWidth = 640;
inline constexpr int kHeight = 360;

// Vulkan : le backend Vulkan tel que le lecteur l'ouvre (le banc croisé, cross_bench_test.cpp).
enum class Side : std::uint8_t { VulkanReference, Cuda, Vulkan };

// Ce qui manque pour mesurer (le GPU NVIDIA, le module Vulkan) ; vide : tout est là.
std::string missing_backends();

// Le backend d'un côté, tel que le lecteur l'ouvre ; trials : les bits d'essai (BackendInit::trials) des
// côtés CUDA et Vulkan, sans effet sur la référence.
std::unique_ptr<Loaded> open_side(Side side, std::uint32_t trials = 0);

// Le dossier des modèles dérivés (manifestes et morceaux), commun aux deux côtés.
std::filesystem::path derived_dir();

// Construit puis charge model à la forme fixe shape, ses activations sur lane comme prepare_engine.
std::unique_ptr<gpu::Engine> build_engine(gpu::Backend& backend, const std::filesystem::path& model,
                                          const gpu::Shape& shape, gpu::Lane lane);

// Un tenseur F16 1 × channels × height × width.
std::unique_ptr<gpu::TensorBuffer> alloc(gpu::Backend& backend, int channels, int width, int height);

// Les octets d'une image RGB envoyés dans un tenseur 1 × 3 × h × w, puis relus après tout le travail enfilé
// sur chaque voie (KernelOps::write_tensor, read_tensor : le même chemin sur les deux backends).
void put(gpu::Backend& backend, const gpu::Tensor& tensor, const kernels::RgbImage& image);
kernels::RgbImage take(gpu::Backend& backend, const gpu::Tensor& tensor);

// L'image index d'une courte scène d'anime : le fond de verdict_image qui glisse, une forme cernée qui le
// traverse en sens inverse (deux mouvements, des occlusions, des traits fins).
kernels::RgbImage scene_frame(int index, int width = kWidth, int height = kHeight);

// La sortie CUDA contre la référence Vulkan : PSNR global (crête 1,0) au moins kMinDb et pire tuile au moins
// kTileMinDb ; la ligne du rapport s'écrit dans tous les cas.
void judge(const std::string& network, const kernels::RgbImage& reference, const kernels::RgbImage& cuda);

}  // namespace kirari::test::cross
