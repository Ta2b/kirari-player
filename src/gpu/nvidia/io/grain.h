// Le grain AV1 rendu à l'écriture de l'anneau (docs/grain-av1.md) : synthèse de la spécification AV1
// (§7.18.3), portée de libplacebo (src/shaders/film_grain_av1.c, licence MIT). L'hôte prépare, par image
// source, les gabarits filtrés et les fonctions d'échelle (prepare) ; le noyau (grain_kernels.cu) ajoute le
// grain à chaque pixel de l'emplacement, en YCbCr BT.709 à niveaux réduits, à la taille de la source : un
// pixel de grain couvre ainsi autant d'image qu'à la source, quel que soit l'agrandissement.
#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>

#include "core/frame.h"
#include "gpu/nvidia/io/grain_kernels.h"

namespace kirari::gpu::cuda::grain {

// Les paramètres d'une image à percent % de l'amplitude, pour une source source_w × source_h ; faux si rien
// n'est à ajouter (aucun point d'échelle, ou percent nul).
bool prepare(const FilmGrainAv1& g, int percent, int source_w, int source_h, Params& out);

}  // namespace kirari::gpu::cuda::grain
