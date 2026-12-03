// Les clés d'Artifact des moteurs fusionnés du backend TensorRT (RIFE, DistilDRBA, TemporalFix, GMFSS) : ce
// que load() doit savoir, écrit et relu sans CUDA (kirari::cuda_fused_keys, testé sur toutes les plateformes,
// B03-09).
#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "kernels/spec/drba_fused.h"
#include "kernels/spec/rife_fused.h"
#include "kernels/spec/tfix_fused.h"

namespace kirari::gpu::cuda {

// La clé d'un Artifact de ce moteur : « rife-fused:<h>x<w>:<image|motion|image-cubic>:<d0,d1…>:<moteur0>,… »,
// les moteurs étant les fichiers du cache, dans l'ordre encodeur, blocs 0 à N-1. Artifact ne porte que la clé
// et un chemin : la clé dit tout ce que load() doit savoir.
struct RifeFusedKey {
  int height = 0;
  int width = 0;
  bool motion = false;
  kernels::RifeWarp warp = kernels::RifeWarp::Bilinear;  // le warp de l'image (sortie « image-cubic »)
  kernels::RifeFusedPlan plan;
  std::vector<std::string> engines;
  std::string encode_body;  // éventuel moteur hybride, après les moteurs obligatoires
};
std::string rife_fused_artifact_key(const RifeFusedKey& key);
// Rien si la clé est celle d'un autre moteur ou illisible.
std::optional<RifeFusedKey> rife_fused_artifact_key_parse(std::string_view text);

// La clé d'un Artifact de ce moteur : « drba-fused:<h>x<w>:<t>:<moteur0>,<moteur1>,<moteur2>,<moteur3> », les
// moteurs étant les fichiers du cache, dans l'ordre encodeur, blocs 0 à 2. Artifact ne porte que la clé et un
// chemin : la clé dit tout ce que load() doit savoir.
struct DrbaFusedKey {
  int height = 0;
  int width = 0;
  kernels::DrbaFusedPlan plan;
  std::vector<std::string> engines;
};
std::string drba_fused_artifact_key(const DrbaFusedKey& key);
// Rien si la clé est celle d'un autre moteur ou illisible.
std::optional<DrbaFusedKey> drba_fused_artifact_key_parse(std::string_view text);

// La clé d'un Artifact de TemporalFix fusionné (kernels/spec/tfix_fused.h) : « tfix-fused:<encoder|window>:
// <h>x<w>:<half 0|1>:<moteur0>,…[:hwc8] », la taille étant celle du réseau, les moteurs les fichiers du cache
// dans l'ordre du manifeste (encodeur ; ou blocs 0 à 2 et tête de confiance). « hwc8 » : les moteurs de la
// fenêtre ont leurs E/S par pixel ; une clé d'avant, sans lui, reste lisible (moteurs en plans). Un seul
// moteur kTfixCudaTag : aucun moteur TensorRT, les poids lus du manifeste dans les noyaux natifs (« Toujours
// utiliser CUDA natif »).
inline constexpr std::string_view kTfixCudaTag = "cuda-direct-v1";
struct TfixFusedKey {
  bool window = true;
  int height = 0;
  int width = 0;
  bool half = false;
  std::vector<std::string> engines;
  bool hwc8 = false;
};
std::string tfix_fused_artifact_key(const TfixFusedKey& key);
std::optional<TfixFusedKey> tfix_fused_artifact_key_parse(std::string_view text);

// La clé d'un Artifact de la fusion native de GMFSS (prepare/gmfss_fused.h) : « gmfss-fused:<h>x<w>:<fusion>,
// <ifnet> », la taille étant celle de la fusion (la moitié des plans remplis, multiples de 32), les moteurs
// les fichiers du cache de la fusion entière puis de son IFNet. Les poids du GridNet sont relus dans l'ONNX
// que nomme le manifeste, chemin de l'Artifact.
struct GmfssFusedKey {
  int height = 0;
  int width = 0;
  std::vector<std::string> engines;
};
std::string gmfss_fused_artifact_key(const GmfssFusedKey& key);
std::optional<GmfssFusedKey> gmfss_fused_artifact_key_parse(std::string_view text);

// La clé d'un Artifact de la paire native de GMFSS (prepare/gmfss_pair_split.h) : «
// gmfss-pair:<h>x<w>:<paire>, <flot> », mêmes champs que la fusion (la taille est celle de la fusion, les
// images au double). La coupe et les poids du FeatureNet et du MetricNet se relisent dans le manifeste,
// chemin de l'Artifact.
std::string gmfss_pair_artifact_key(const GmfssFusedKey& key);
std::optional<GmfssFusedKey> gmfss_pair_artifact_key_parse(std::string_view text);

}  // namespace kirari::gpu::cuda
