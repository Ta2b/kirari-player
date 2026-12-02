// Ring de sortie : les images finales que gpu écrit et que render (thread main) présente.
// Fait partie de core_types : bibliothèque standard seulement.
//
// Protocole d'un slot. Chaque slot a son sémaphore timeline, dont les valeurs alternent :
//   1. gpu attend la valeur de libération (0 au premier tour), écrit le slot, puis signale
//      ready_value, impaire, et envoie RingFrame au thread main ;
//   2. main attend ready_value côté GPU, échantillonne le slot, signale ready_value + 1 à la
//      fin de son rendu, puis renvoie release_of(frame) à gpu : SlotFree{slot,
//      ready_value + 1, generation} ;
//   3. gpu attend cette valeur avant de réécrire le slot.
// Un seul écrivain à la fois par slot : la suite des valeurs croît donc toujours, comme un
// sémaphore timeline l'exige, sans qu'aucun côté n'attende sur l'hôte.
//
// Chaque RingFrame reçu rend son slot, même une image jetée (époque passée, retard) : main
// soumet alors l'attente de ready_value et le signal de ready_value + 1 sans rien dessiner,
// puis renvoie le SlotFree. Un slot jamais rendu affame gpu, qui n'écrit que dans un slot
// libre ; un signal depuis l'hôte, avant celui du GPU, casserait l'ordre croissant.
//
// Passage d'un slot entre main et gpu, dans les deux sens : l'image est en kRingLayout
// (VK_IMAGE_LAYOUT_GENERAL). Vers une autre API (CUDA), main la cède à
// VK_QUEUE_FAMILY_EXTERNAL et la reprend de lui ; sur le même VkDevice, render la crée en
// partage concurrent entre les familles de GpuDevice::vulkan, sans transfert de propriété.
// render la crée échantillonnable et inscriptible (VK_IMAGE_USAGE_STORAGE_BIT) : gpu l'écrit.
//
// Un ring recréé (taille ou format de sortie changés par un nouveau Plan) prend la
// génération suivante. gpu cesse d'écrire l'ancienne dès qu'il reçoit la nouvelle et ignore
// un SlotFree d'une autre génération. main ne présente plus un RingFrame d'une génération
// ancienne mais attend quand même sa ready_value ; il ne détruit l'ancien ring qu'après le
// premier RingFrame de la nouvelle génération (gpu envoie dans l'ordre : tout RingFrame de
// l'ancienne l'a précédé), une fois ces attentes achevées côté GPU.
#pragma once

#include <cstdint>
#include <memory>

#include "core/frame.h"
#include "core/messages.h"
#include "core/types.h"

namespace kirari {

// Rgba16Unorm par défaut ; Rgb10a2Unorm (VK_FORMAT_A2B10G10R10_UNORM_PACK32, moitié moins de mémoire) sous
// TensorRT avec --ring-rgb10a2 (étape 5.5a) ; Yuv444p16 reste réservé au contrat des slots, sans chemin qui
// l'écrive. Rgb10a2Unorm vient en dernier : les valeurs des deux autres restent celles qu'elles ont.
enum class RingFormat : std::uint8_t { Rgba16Unorm, Yuv444p16, Rgb10a2Unorm };

// Disposition d'un slot quand il passe de main à gpu ou de gpu à main : VK_IMAGE_LAYOUT_GENERAL.
inline constexpr std::uint32_t kRingLayout = 1;

// Handle système exporté par Vulkan pour une autre API (CUDA, D3D11, autre VkDevice).
enum class HandleKind : std::uint8_t {
  None,
  OpaqueFd,     // Linux : descripteur (VK_EXTERNAL_*_HANDLE_TYPE_OPAQUE_FD_BIT)
  OpaqueWin32,  // Windows : HANDLE NT (VK_EXTERNAL_*_HANDLE_TYPE_OPAQUE_WIN32_BIT)
};

// Le créateur du ring possède l'original et le ferme à la destruction du ring ; un module qui
// l'importe en importe une copie (dup, DuplicateHandle), car l'import d'un fd en prend la
// propriété.
struct ExportedHandle {
  HandleKind kind = HandleKind::None;
  std::uintptr_t value = 0;  // OpaqueFd : le descripteur ; OpaqueWin32 : le HANDLE
};

// Un slot du ring, tel que render l'a alloué et exporté.
struct RingSlotDesc {
  std::uint32_t index = 0;
  std::uint32_t generation = 0;
  int width = 0;
  int height = 0;
  RingFormat format = RingFormat::Rgba16Unorm;
  std::uint64_t image = 0;          // VkImage, handle non dispatchable de 64 bits
  ExportedHandle memory;            // la mémoire de l'image
  std::uint64_t memory_size = 0;    // octets de l'allocation exportée
  std::uint64_t memory_offset = 0;  // début de l'image dans l'allocation
  // L'allocation est dédiée à l'image (VkMemoryDedicatedAllocateInfo) : CUDA ne prend le drapeau
  // cudaExternalMemoryDedicated que dans ce cas. Sous Windows, le pilote l'accepte aussi sur une mémoire
  // partagée par plusieurs images (décalage 0) et lit alors l'image avec une mauvaise disposition.
  bool dedicated = false;
  std::uint64_t semaphore = 0;      // VkSemaphore timeline du slot
  ExportedHandle semaphore_handle;  // le même sémaphore, exporté
};

// Une image écrite dans le ring, envoyée par gpu au thread main.
struct RingFrame {
  std::uint32_t slot = 0;
  std::uint32_t generation = 0;
  std::int64_t pts_us = kNoPts;  // horodatage de présentation, microsecondes
  // La paire d'où vient l'image : left == right pour une source montrée telle quelle.
  SourceId left;
  SourceId right;
  // Instant dans la paire, t = t_num / t_den dans [0, 1[ : 0 est la source left.
  std::int64_t t_num = 0;
  std::int64_t t_den = 1;
  bool repeated = false;   // REPEATED : l'image d'un instant déjà calculé, rien de recalculé
  bool scene_cut = false;  // coupe de scène entre left et right : aucune interpolation
  // La paire qui finit sur cette image est restée sans images intermédiaires, à dessein (coupe
  // de scène, dessin tenu) : l'écart de pts qui la précède n'est pas un manque.
  bool uninterpolated = false;
  // Mode Rapide : l'écart de pts que le producteur a planifié depuis l'instant d'avant (sauté en retard
  // compris) ; 0 : inconnu, l'écart attendu est alors la période de sortie. Un pas lourd, une paire affamée
  // ou un vsync de plus voulus par la grille libre ne sont pas des images manquées.
  std::int64_t planned_gap_us = 0;
  // Les sources de l'image ont été débandées avant SPAN (KernelOps::deband) : l'écran ne débande plus.
  bool debanded = false;
  // Les sources de l'image ont été gradées à leur sortie de SPAN (chain/run/source_grade.h) :
  // l'écran la montre telle quelle, dans l'espace de couleur de sa sortie, sans repasser par le grade.
  bool graded = false;
  std::uint32_t epoch = 0;        // d'une époque passée : main ne la présente pas, mais rend le slot
  std::uint64_t ready_value = 0;  // valeur du sémaphore du slot à attendre avant lecture
  // Instant hôte (host_now_us) où gpu a soumis l'écriture du slot ; 0 : inconnu. main en tire le
  // retard des images (chain/run/frame_latency.h).
  std::int64_t submitted_us = 0;
  // Le grain AV1 de la source left, laissé de côté au décodage (DecodedFrame::grain) : l'écran le
  // resynthétise sur l'image montrée (render/film_grain.h). Rien sans --grain-split ou sans grain.
  std::shared_ptr<const Av1Grain> grain;
};

// Le SlotFree qui rend le slot d'une image reçue, présentée ou jetée (étape 2 du protocole).
constexpr SlotFree release_of(const RingFrame& frame) {
  return SlotFree{
      .slot = frame.slot, .semaphore_value = frame.ready_value + 1, .generation = frame.generation};
}

}  // namespace kirari
