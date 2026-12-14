// Construction et rechargement des réseaux du moteur Vulkan. build_network importe l'ONNX,
// fixe la forme d'entrée, applique les passes de lower, choisit un noyau par nœud (autotuner
// ou choix par défaut) et abaisse le graphe : tout refus arrive ici, jamais à l'exécution.
// check_artifact dit sans rien abaisser si un artefact relu a été fait pour cet appareil, ces
// shaders et cette version de l'abaissement ; verify_artifact rend en plus son programme.
#pragma once

#include <chrono>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <span>
#include <stop_token>
#include <string>

#include "core/types.h"
#include "gpu/vulkan/backend/device/profile.h"
#include "gpu/vulkan/backend/net/artifact.h"
#include "gpu/vulkan/backend/net/program.h"
#include "gpu/vulkan/backend/tune/autotune.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::net {

struct BuildRequest {
  std::filesystem::path onnx;
  std::string model_id;
  std::string model_sha256;
  lower::Dims
      input_shape;         // NCHW de l'entrée d'un modèle à une entrée ; H et W des entrées libres des autres
  bool fp16 = true;        // false : tous les tenseurs en float
  bool strict = false;     // la porte stricte (BackendOptions::strict_precision) : un autre artefact
  bool unchecked = false;  // « Vérifier les noyaux » décoché (TunerOptions::verify) : un autre artefact
  // L'entrée que seules des Conv lisent arrive déjà en Nhwc16, écrite ainsi par l'appelant (la colle du RIFE
  // fusionné, nets/rife/fused_engine.cpp) : ni copie, ni entrée Nchw.
  bool nhwc_input = false;
  // > 0 : la première Conv coupée sur ce nombre de canaux d'entrée (net/head_split.h), partie fixe
  // (head_fixed) ou suite ; une entrée Nhwc16 (nhwc_input) l'est alors quelle que soit sa largeur, et celle
  // de la suite arrondie à 16 canaux, de poids nuls.
  int head_channels = 0;
  bool head_fixed = false;
  // La première Conv et sa LeakyRelu retirées (net/head_split.h, drop_head) : la colle du RIFE fusionné les
  // calcule elle-même ; l'entrée est leur sortie, Nhwc16 quelle que soit sa largeur avec nhwc_input.
  bool head_dropped = false;
  // > 0 : la sortie réduite à ses premiers canaux (net/head_split.h, keep_output_channels).
  int output_channels = 0;
  // La ConvTranspose finale retirée (net/head_split.h, drop_tail) : la fin du RIFE fusionné la calcule
  // elle-même ; la sortie est son entrée.
  bool tail_dropped = false;
  // > 0 : la sortie rangée par phases en groupes de tant de canaux, déclarée Nhwc16 (net/head_split.h,
  // output_by_phase) : les blocs du RIFE fusionné que lit une colle.
  int output_phase_group = 0;
  // La sortie déclarée Nhwc16 quand la Conv qui l'écrit le permet (lower::outputs_as_nhwc_external) : F du
  // dernier bloc du RIFE fusionné, que la fin par matrices lit par paquets de huit canaux.
  bool nhwc_output = false;
};

using BuildReport = std::function<void(float fraction, const std::string& stage)>;

// Refus : ceux de lower (import, formes, passes), InputMismatch (modèle à plusieurs entrées),
// FeatureUnavailable (float16 sans stockage 16 bits), OperatorUnknown et ShapeInvalid de
// l'abaissement, Cancelled (stop demandé), ceux de l'autotuner. tuner nul : choix par défaut.
std::expected<ArtifactData, Refusal> build_network(const BuildRequest& request, const DeviceProfile& profile,
                                                   Autotuner* tuner, const BuildReport& report,
                                                   const std::stop_token& stop);

// Les passes du moteur sur un graphe aux formes connues : grille des GridSample en float, passes de lower
// (ConvTranspose réécrites pour les matrices coopératives), précision demandée, Cast entre flottants
// retirés, réductions remontées. Ce que prepare_graph joue après l'inférence des formes ; kirari_onnx_info
// --vulkan l'appelle aussi, pour décrire le graphe qui tourne (A44-10). fold_casts = false garde les Cast
// entre flottants : le graphe reste exécutable par l'interpréteur, qui exige des types égaux (C44-01).
std::expected<void, Refusal> engine_passes(lower::Graph& graph, const std::string& model_id, bool fp16,
                                           const Target& target, bool fold_casts = true,
                                           bool nhwc_input = false, bool nhwc_any_width = false,
                                           bool nhwc_output = false);

// Le graphe du modèle ONNX request.onnx, importé, à cette forme, optimisé, dans la précision demandée.
std::expected<lower::Graph, Refusal> prepare_graph(const BuildRequest& request, const Target& target);

// Hachages SPIR-V des shaders que le programme utilise, un par nom.
std::vector<ShaderHash> shader_hashes(std::span<const Dispatch> dispatches);

// Ce qui se vérifie sans ranger un seul poids : versions, appareil, shaders, graphe valide, un
// choix par nœud parmi ses candidats d'aujourd'hui. Refus : DeviceMismatch (artefact d'un autre
// appareil ou pilote), FormatVersion (autre abaissement, autres shaders, choix inconnu), ceux de
// lower::validate et de candidates.
std::expected<void, Refusal> check_artifact(const ArtifactData& data, const DeviceProfile& profile);

// check_artifact, puis l'abaissement, qui doit refaire les dispatchs à l'identique. Refus : ceux
// de check_artifact et de l'abaissement, FormatVersion (programme qui ne se refait pas).
std::expected<Program, Refusal> verify_artifact(const ArtifactData& data, const DeviceProfile& profile);

// Clé de cache de l'artefact : modèle, forme, précision, appareil et versions.
std::uint64_t artifact_key(const BuildRequest& request, const DeviceProfile& profile);

// Écriture atomique (core::write_atomic : temporaire écrit sur le disque, puis renommage) et lecture.
// Refus CacheIo.
std::expected<void, Refusal> write_file(const std::filesystem::path& path, std::span<const std::byte> bytes);
// Retire du dossier les temporaires qu'une écriture interrompue a laissés (un artefact fait des dizaines
// de Mo), s'ils ont plus de older_than : un temporaire récent peut être celui d'un autre écrivain en
// cours. Renvoie le nombre de fichiers retirés ; un dossier absent ou illisible n'est pas une erreur.
int purge_stale_temporaries(const std::filesystem::path& folder,
                            std::chrono::seconds older_than = std::chrono::hours(1));
std::expected<std::vector<std::byte>, Refusal> read_file(const std::filesystem::path& path);

// Retire du dossier les artefacts que plus rien ne relira sur cette machine : ceux d'un autre format, et ceux
// de cette carte sous son même pilote mais d'une autre version de celui-ci ou d'un autre abaissement (la clé
// d'un artefact contient l'une et l'autre : une mise à jour en construit de nouveaux). Les artefacts d'une
// autre carte ou d'un essai qui change la clé (« :sans-matrices »…) restent. Lit les premiers octets de
// chaque fichier. Renvoie le nombre de fichiers retirés et leurs octets.
struct Purged {
  int files = 0;
  std::uintmax_t bytes = 0;
};
Purged purge_stale_artifacts(const std::filesystem::path& folder, const DeviceProfile& profile);

}  // namespace kirari::gpu::vk::net
