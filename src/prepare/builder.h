// Construction d'un moteur TensorRT par trtexec en sous-processus.
//
// Repris de animejanai-inference-rtx@118c272 src/aji_trt.cpp:542-582
// (engine_path_for), 691-760 (run_build_process), 762-806 (run_build_spec) et
// 862-890 (make_build_spec). Un trtexec à la fois par GPU, entre threads et
// processus (device_timing_cache). Un plantage de trtexec devient un refus et
// épargne le lecteur ; un moteur n'est publié dans le cache que complet et
// vérifié, et le timing cache seulement après une construction réussie.
#pragma once

#include <chrono>
#include <expected>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>

#include "core/types.h"
#include "gpu/backend.h"
#include "gpu/prebuilt_plan.h"
#include "prepare/identity.h"
#include "prepare/model_source.h"
#include "prepare/process.h"
#include "prepare/trtexec_command.h"

namespace spdlog {
class logger;
}

namespace kirari::prepare {

// Classe de recette certifiée : identité distincte et garde d'import obligatoire, même sur le cache local.
enum class CertifiedRecipe { None, GmfssFusion115, Drba4k115 };

struct TrtexecConfig {
  std::filesystem::path trtexec;    // exécutable acquis avec le backend TensorRT
  std::filesystem::path cache_dir;  // dossier des moteurs
  TrtRuntime runtime;               // 11.3 au moins
  CudaDevice device;
  // L'ordinal CUDA de device dans ce processus, passé à trtexec (--device, C37-01) ; négatif : aucun.
  int cuda_device = -1;
  std::chrono::milliseconds timeout = std::chrono::minutes(20);
  std::string input_name = "input";  // nom de l'entrée des modèles livrés
  // SHA-256 de trtexec relevé à l'ouverture du moteur : revérifié juste avant chaque lancement, pour
  // qu'un trtexec remplacé depuis (mise à jour à moitié faite) ne construise rien (A05-05). Vide : pas
  // de vérification (tests).
  std::string trtexec_sha256;
  // Entrées et sorties au format HWC8 (FP16, canaux par pixel arrondis au multiple de 8) au lieu des plans :
  // les blocs du RIFE fusionné, dont les noyaux de colle écrivent et lisent ce format
  // (nets/rife/kernels.h). Haché dans la clé : un moteur en plans ne sert pas à sa place.
  bool hwc8_io = false;
  // Seulement la sortie en HWC8, l'entrée RGB reste en plans.
  bool hwc8_output = false;
  bool cache_only = false;  // le constructeur reste interdit, même s'il est présent ; le plan peut être relu
  // Empreinte du constructeur prévu par le module, même s'il n'est pas présent sur le poste.
  std::string prebuilt_builder_sha256;
  int prebuilt_runtime_build = 0;  // getInferLibBuildVersion de la bibliothèque chargée, pas des en-têtes
  // Seulement les entrées autorisées pour cette instance par le lecteur (manifeste signé).
  std::shared_ptr<const std::vector<gpu::PrebuiltPlan>> prebuilt_plans;
  // Le premier passage chronomètre les tactiques sans sérialiser sur disque le plan froid.
  // TensorRT 11.x peut sinon produire des plans disproportionnés avec de grands tenseurs pointwise.
  bool prewarm_cache = false;
  bool classic_prewarm = false;  // recette 3/0, cache de tactiques isolé, taille contrôlée
  // Constructeur Linux brut : l'empreinte attendue ci-dessus distingue ses caches locaux, même cache seul.
  bool raw_vendor = false;
  // Dossier du backend authentifié, seul chemin de bibliothèques ajouté à chaque processus enfant.
  std::filesystem::path raw_runtime_dir;
  CertifiedRecipe certified_recipe = CertifiedRecipe::None;
  // Le constructeur dans le processus (mêmes arguments que trtexec, chaque étape de TensorRT rapportée) ;
  // vide, ou pour le constructeur brut et une recette certifiée : trtexec en sous-processus.
  InProcessRun in_process;
  [[nodiscard]] constexpr int maximum_build_attempts() const { return prewarm_cache ? 3 : 2; }
};

// Vérifie un moteur avant sa publication, par exemple en le désérialisant.
using EngineCheck = std::function<std::expected<void, Refusal>(const std::filesystem::path& engine)>;

// Ce que la construction fera, calculé sans rien lancer.
struct BuildPlan {
  std::string settings;              // hachés dans la clé, ceux du fork
  SanitizedSettings command;         // réglages de la ligne de commande, TensorRT 11
  std::string engine_file;           // « aji-v3-<clé>.engine »
  std::string prebuilt_file;         // clé de classe, indépendante de l'UUID local
  std::filesystem::path engine;      // cache_dir / engine_file
  std::filesystem::path log_file;    // « <moteur>.build.log », gardé pour le diagnostic
  std::filesystem::path layer_info;  // « <moteur>.layers.json », rapport des couches (trtexec_command.h)
  std::string label;                 // « 1920x1080 » pour l'OSD
};

// Timing cache de l'appareil (étude 4, 6.2) : « aji-timing-<16 hex>.cache » dans le dossier des
// moteurs, un par GPU et par version de TensorRT et de CUDA (les jetons de la clé des moteurs),
// partagé par tous les modèles et toutes les tailles, avec un espace distinct pour le constructeur brut.
// Une nouvelle taille reprend les temps déjà mesurés. Le verrou historique « <cache>.build-lock » reste
// commun aux constructeurs et ne laisse tourner qu'un trtexec à la fois sur ce GPU :
// la copie de travail se publie sans perdre les temps d'une
// autre construction, et deux constructions simultanées fausseraient chacune les mesures de
// l'autre (le GPU alterne entre leurs contextes pendant les chronométrages). Le fork gardait un
// cache par moteur (aji_trt.cpp:876-889).
std::filesystem::path device_timing_cache(const TrtexecConfig& config);
std::filesystem::path recipe_timing_cache(const TrtexecConfig& config);

std::expected<BuildPlan, Refusal> plan_build(const TrtexecConfig& config, const gpu::ModelSpec& model,
                                             const ModelSource& source, const gpu::ShapeSet& shapes);

class TrtexecBuilder {
 public:
  // check vérifie la construction locale ; seul import_check, avec le contrat complet du plan,
  // autorise l'import ou l'annonce d'un plan livrable. Ne pas confondre les deux callbacks.
  explicit TrtexecBuilder(TrtexecConfig config, EngineCheck check = {}, EngineCheck import_check = {});

  // Contrat de Backend::build : un backend TensorRT y délègue sa construction.
  std::expected<gpu::Artifact, Refusal> build(const gpu::ModelSpec& model, const gpu::ShapeSet& shapes,
                                              gpu::Progress& progress) const;

 private:
  std::expected<void, Refusal> run(const BuildPlan& plan, const gpu::ModelSpec& model,
                                   const ModelSource& source, const std::filesystem::path& output,
                                   gpu::Progress& progress) const;

  TrtexecConfig config_;
  EngineCheck check_;
  EngineCheck import_check_;
  std::shared_ptr<spdlog::logger> log_;
};

}  // namespace kirari::prepare
