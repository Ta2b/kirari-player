// Ce que partagent les essais au chargement du GMFSS natif (gmfss_fused_trial.cpp, gmfss_pair_trial.cpp,
// docs/moteurs.md) : un dessin de test, des tampons d'appareil libérés quoi qu'il arrive, et le contrôle
// commun (gmfss_trial.cpp) du mélange fixé des sommes de chaque morceau (nets/gmfss/mix.h), sans chrono.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <expected>
#include <filesystem>
#include <format>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/nets/gmfss/parts.h"

namespace kirari::gpu::cuda::gmfss_trial {

// Un dessin lisse, de rectangles francs sur des ondes, décalé de shift pixels vers la droite : deux images
// décalées donnent à GMFlow et à l'IFNet un mouvement à trouver.
inline float drawing(float x, float y, int c, float shift) {
  x -= shift;
  const float wave = 0.5F + 0.22F * std::sin(0.071F * x + 0.043F * y + static_cast<float>(c)) +
                     0.12F * std::sin(0.017F * x - 0.029F * y);
  const bool square = std::fmod(std::abs(x), 80.F) < 32.F && std::fmod(std::abs(y), 64.F) < 24.F;
  return std::clamp(square ? 0.9F - 0.2F * static_cast<float>(c) : wave, 0.F, 1.F);
}

// Des tampons d'appareil et un flux, libérés quoi qu'il arrive.
struct Scratch {
  std::vector<void*> buffers;
  cudaStream_t stream = nullptr;
  Scratch() = default;
  Scratch(const Scratch&) = delete;
  Scratch& operator=(const Scratch&) = delete;
  ~Scratch() {
    if (stream != nullptr) cudaStreamDestroy(stream);
    for (void* buffer : buffers) cudaFree(buffer);
  }
};

// Ce que l'essai d'une unité (la fusion, la paire) donne au choix commun. Les passes et les morceaux tournent
// sur stream ; une passe native lance le réseau aux sommes posées (parts->use).
struct Unit {
  std::string name;           // « fusion », « paire »
  int width = 0, height = 0;  // les images, pour le journal
  GmfssNativeParts* parts = nullptr;
  cudaStream_t stream = nullptr;
  std::size_t outputs = 0;  // les sorties de l'unité, chacune jugée à part
  // Une passe en file : TensorRT (native faux) ou le natif.
  std::function<std::expected<void, Refusal>(bool native)> pass;
  // La sortie i de la dernière passe, relue sur l'hôte.
  std::function<std::expected<std::vector<__half>, Refusal>(std::size_t i)> fetch;
};

// Ce que l'essai retient : les lignes du journal, la dernière étant le verdict ; keep : le natif gardé, ses
// sommes posées et les poids qu'elles n'emploient pas libérés.
struct Outcome {
  std::vector<std::string> lines;
  bool keep = false;
};

// Écart de deux sorties FP16. Toute valeur non finie invalide la comparaison.
double output_db(const std::vector<__half>& reference, const std::vector<__half>& candidate);

// Fichier du choix de précision par carte, pilote, runtime, sources natives, plans et recette exacts.
// Chemin vide si l'identité ne peut pas être établie ou si un forçage de banc est actif.
std::filesystem::path mix_hint_path(const std::filesystem::path& cache, const cudaDeviceProp& device,
                                    int driver, int runtime, std::string_view artifact,
                                    const std::filesystem::path& manifest, std::span<const std::string> plans,
                                    std::string_view route, double min_db);
// Même identité que le verdict de mélange ; cache séparé et non indispensable au réglage.
std::vector<GmfssConvTuned> read_conv_hints(const std::filesystem::path& hint_path);
void discard_failed_conv_hints(const std::filesystem::path& hint_path, bool had_hint, bool drain_clean,
                               Refusal& reason);
// Un résultat de l'essai n'est gardé qu'après son drainage réussi.
void finish_conv_hints(const std::filesystem::path& hint_path, const GmfssTuning& tuning, Outcome& out);

// Une référence TensorRT, puis le mélange fixé (le même pour toutes les architectures), gardé si chaque
// sortie tient min_db contre TensorRT ; sans chrono (ADR 0017 §10.4). tuning : les secondes du réglage. Refus
// : l'essai n'a pas pu tourner.
std::expected<Outcome, Refusal> try_mix(const Unit& unit, double min_db, double tuning,
                                        const std::filesystem::path& hint_path = {});

}  // namespace kirari::gpu::cuda::gmfss_trial
