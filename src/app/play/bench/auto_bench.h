// « Calibrer cette machine » (docs/ARCHITECTURE.md, 4.7) : la décision. Le lecteur joue quelques secondes de
// vidéo avec la chaîne d'un niveau (auto_config.h) et relève ce que la présentation en a fait ; la
// recherche monte d'un niveau tant que la machine tient, redescend sinon, et garde le plus haut niveau qui
// tient. Le résultat remplace la tranche estimée de la carte (gpu_tier.h) et se garde dans bench.toml.
// Ici rien ne joue : ce sont les mesures, la règle de décision et le fichier. Le lancement des essais est
// dans auto_bench_run.h.
#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "chain/plan/gpu_tier.h"
#include "core/types.h"
#include "gpu/gpu_profile.h"

namespace kirari::app::play {

// Ce qu'un essai a mesuré (les chiffres de FrameStats, frame_stats.h, sur toute la durée de l'essai).
struct BenchRun {
  Tier level = Tier::Normal;
  std::int64_t presents = 0;    // présentations de l'écran pendant l'essai
  std::int64_t dropped = 0;     // images arrivées trop tard, jamais montrées
  std::int64_t missing = 0;     // images manquées (GPU en retard), hors celles volontaires
  std::int64_t lag_p95_us = 0;  // retard de présentation, 95e centile
  std::int64_t period_us = 0;   // période de l'écran ; 0 : inconnue (60 Hz)
  // C07-06 : le verdict de la calibration (trial_holds, machine_calibration.h) a dit non : pertes par image
  // visée au-dessus du seuil, ou RIFE coupé par l'Auto. Posé par celui qui lance l'essai, pas lu du fichier.
  bool short_of_target = false;
};

inline constexpr double kMaxLossRate = 0.02;       // images perdues ou manquées, par présentation
inline constexpr int kMaxLagPeriods = 2;           // retard p95 toléré, en périodes de l'écran
inline constexpr std::int64_t kMinPresents = 120;  // sous ce nombre, l'essai ne dit rien

// La machine tient-elle ce niveau ? Un essai trop court, ou en deçà de sa cadence visée, ne tient pas.
bool holds(const BenchRun& run);

// Le prochain niveau à essayer : l'estimé d'abord ; après un essai qui tient, le niveau au-dessus ; après un
// qui ne tient pas, celui en dessous ; fini (nullopt) quand le plus haut niveau qui tient est connu.
std::optional<Tier> next_level(const std::vector<BenchRun>& runs, Tier estimated);

// Le plus haut niveau qui tient ; Économe si aucun ne tient.
Tier best_level(const std::vector<BenchRun>& runs);

// Ce qu'un essai (un « kirari play --bench-out ») rend à celui qui le lance : la carte et le pilote qui ont
// joué, et les mesures. Le niveau de la mesure est celui que l'essai a vraiment joué (le niveau estimé, pour
// un essai demandé « auto »).
struct BenchReading {
  std::string gpu;
  std::string driver;
  BenchRun run;
  std::int64_t interval_median_us = 0;  // temps par image (écart entre deux images neuves), médiane
  std::int64_t interval_p95_us = 0;
  std::int64_t interval_p99_us = 0;   // les 1 % d'images les plus lentes : le « 1 % low »
  std::int64_t interval_mean_us = 0;  // moyenne : les images par seconde moyennes
  std::int64_t render_median_us = 0;  // composition et soumission, médiane
  int work_height = 0;                // la hauteur de travail de la chaîne jouée ; 0 : inconnue
  std::string rife_model;  // le modèle RIFE joué (« rife_v4.25.onnx ») ; vide : inconnu ou autre moteur
  // La variante de SPAN jouée : « FP16 native », « FP32 native » (span_variants.h, variant_text), « FP16 » ;
  // vide : sans SPAN ou lecteur plus ancien.
  std::string span_variant;
  // Le moteur qui a joué (« cuda », « vulkan ») ; vide : lecteur plus ancien.
  std::string engine;
  // Les images neuves montrées, et les instants laissés sans image à dessein (coupes, dessins tenus :
  // FrameStats::uninterpolated) ; 0 image neuve : lecteur plus ancien. Le verdict d'un essai avec RIFE s'en
  // sert (machine_calibration.h : credited_fps).
  std::int64_t new_frames = 0;
  std::int64_t uninterpolated = 0;
  // Le profil GPU de l'essai (0.2) : une table [[gpu_stage]] par étape ; vide : backend sans profil.
  std::vector<gpu::GpuStageSummary> gpu_stages;
};

std::string format_reading(const BenchReading& reading);
std::expected<BenchReading, Refusal> parse_reading(std::string_view toml);
std::expected<BenchReading, Refusal> load_reading(const std::filesystem::path& file);
std::expected<void, Refusal> save_reading(const std::filesystem::path& file, const BenchReading& reading);

// Le résultat gardé : pour cette carte et ce pilote, ce niveau, à cette date.
struct BenchResult {
  std::string gpu;
  std::string driver;  // vide : pilote inconnu ; une mesure n'est reprise que pour le même pilote
  Tier level = Tier::Normal;
  std::string date;  // AAAA-MM-JJ, donnée par l'appelant
  // Ce que l'exploration a trouvé de mieux que la chaîne du niveau, sur cette machine (auto_config.h) ; 0 ou
  // vide : la chaîne du niveau telle quelle.
  int work_height = 0;
  std::string rife_model;
  // Le moteur qui a joué les essais (« cuda », « vulkan ») : un niveau mesuré sous un autre moteur
  // ne vaut pas ici (C07-06, même règle que calibration_use). Vide : inconnu.
  std::string engine;
};

// Les essais d'exploration après le niveau : le prochain palier de hauteur de travail au-dessus de celle qui
// vient de tenir (nullopt : le plus haut est atteint ou la source n'est pas plus haute), et le modèle RIFE
// au-dessus du modèle léger. Purs : le lancement est dans auto_bench_run.h.
std::optional<int> next_work_height(int tenue, int source_height);
std::optional<std::string> next_rife_model(const std::string& tenu);

// La version de bench.toml : à relever quand les chaînes des niveaux changent (modèles, hauteurs), pour
// qu'une mesure faite avec d'autres chaînes ne décide plus (B07-06). 2 : les chaînes actuelles des niveaux ;
// 3 : le verdict de la calibration et le moteur noté (C07-06). 4 : Vulkan deux fois plus rapide, sa mesure
// de version 3 sous-estime la carte ; celle du moteur NVIDIA reste valable (kCudaBenchVersion).
// 5 : chaînes des niveaux en SPAN FP16, sans promotion du modèle destiné au FP8.
// 6 : RIFE Vulkan entier calculé en float, sans découpage ni warp mouvement ; le débit change.
// 7 : RIFE Vulkan fusionné en mouvement, le warp hors du réseau ; le débit change.
// 8 : Vulkan porte les recettes du natif (RIFE, SPAN, DistilDRBA), le débit change ; sans unités
// matricielles, le niveau joue ArtCNN C4F16 à la place de SPAN, comme l'Auto (une version 7 y a mesuré SPAN).
// CUDA 6 : noyaux natifs seuls, sans TensorRT (ADR 0018, Q12).
inline constexpr std::int64_t kBenchVersion = 8;
inline constexpr std::int64_t kCudaBenchVersion = 6;
std::string format_bench(const BenchResult& result);
std::expected<BenchResult, Refusal> parse_bench(std::string_view toml);
std::expected<BenchResult, Refusal> load_bench(
    const std::filesystem::path& file);  // absent ou illisible : refus FileUnreadable
std::expected<void, Refusal> save_bench(const std::filesystem::path& file, const BenchResult& result);

// A37-09 : une seule règle pour bench.toml et calibration.toml. Une mesure vaut à travers une mise à jour
// mineure du pilote et se marque « à refaire » quand sa branche change : la majeure de driverVersion, codée
// au bit 22 par NVIDIA (580.82) comme par Mesa (25.2.4). Pilote inconnu d'un côté : rien n'a changé.
bool driver_branch_changed(std::string_view measured, std::string_view now);
// La mesure est-elle de cette carte, de cette branche de pilote et de ce moteur ? on_cuda : CUDA joue
// l'agrandissement ici (CalibrationHost::on_cuda).
bool measured_here(const BenchResult& measured, const GpuFacts& gpu, bool on_cuda);
// La tranche à appliquer : la mesure si elle est de cette carte, de cette branche de pilote et de ce moteur,
// sinon l'estimation.
Tier effective_tier(const GpuFacts& gpu, const std::optional<BenchResult>& measured, bool on_cuda);

}  // namespace kirari::app::play
