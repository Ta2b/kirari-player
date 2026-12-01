// L'essai du RIFE natif morceau par morceau (RifeFusedEngine::try_native, docs/rife-natif.md). Un morceau :
// l'encodeur sur l'image A de la paire de test, ou un bloc sur le X_k que la passe de TensorRT a laissé dans
// la zone (les morceaux seuls n'écrivent que l'encodage et les Y_k ; un bloc dont un réseau natif sait
// refaire l'entrée à la volée passe colle comprise, et cette colle réécrit son X_k depuis les encodages et
// les Y de la zone : ceux de la dernière variante passée pendant times, ceux de TensorRT pendant quality, qui
// les remet en place après chaque morceau). Chacun passe par TensorRT puis par chaque réseau natif : son
// temps seul (un graphe de quelques passes, rejoué en tours intercalés comme span_timing.h), sa sortie contre
// celle de TensorRT, et le temps de chaque couche.
#pragma once

#include <cuda_runtime_api.h>
#include <expected>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "gpu/cuda/backend/rife_fused_engine.h"

namespace kirari::gpu::cuda {

class RifeNativeTrial {
 public:
  // engine : la chaîne passée une fois par TensorRT sur input (la paire de test), dans la zone shared.
  RifeNativeTrial(RifeFusedEngine& engine, cudaStream_t stream, std::shared_ptr<SharedActivations> shared,
                  const Tensor& input);

  // Deux images comparées au bit, puis chronométrage intercalé de l'encodeur seul.
  std::expected<std::string, Refusal> hybrid_encoder();

  int pieces() const { return engine_.plan_.blocks + 1; }
  static std::string piece_name(int piece);

  // La justesse de chaque réseau, morceau par morceau : [morceau][réseau], en dB contre TensorRT sur la même
  // entrée, le rôle le plus bas (flot, masque, traits ; rife_mix::piece_db), -infini sur une valeur non
  // finie, avec la colle que chaque réseau garde au moment de l'appel.
  std::expected<std::vector<std::vector<double>>, Refusal> quality(
      std::span<const RifeNativeNet* const> nets);
  // Le temps seul de chaque morceau, en millisecondes : [morceau][option], l'option 0 TensorRT, puis nets.
  // Un réseau qui sait refaire l'entrée d'un bloc à la volée (le dernier, l'avant-dernier) y est aussi
  // chronométré sans elle (la colle à part) : il garde, bloc par bloc, la plus rapide des deux (use_glue),
  // dont le temps est le sien ; une note de journal par tel réseau et tel bloc, nommé par names, donne les
  // deux.
  std::expected<std::vector<std::vector<double>>, Refusal> times(std::span<RifeNativeNet* const> nets,
                                                                 std::span<const char* const> names);
  // Compare les deux tuiles D1 sur les Y déjà produits par la passe de référence.
  std::expected<void, Refusal> tune_staged_glue(RifeNativeNet& net);
  // Le temps de chaque couche de net (rejoué en graphe, le meilleur de trois) : une ligne de journal par
  // couche, name nommant le réseau ; une ligne par morceau dont le profil échoue sans perte du contexte.
  std::expected<std::vector<std::string>, Refusal> profile(const RifeNativeNet& net, std::string_view name);
  // Ce que l'essai note de sa mesure (un morceau chronométré sans graphe, la colle gardée bloc par bloc) :
  // des lignes de journal.
  const std::vector<std::string>& notes() const { return notes_; }

 private:
  struct ExecDelete {
    void operator()(cudaGraphExec_t exec) const { static_cast<void>(cudaGraphExecDestroy(exec)); }
  };
  using NativeExec = std::unique_ptr<std::remove_pointer_t<cudaGraphExec_t>, ExecDelete>;
  // Un graphe de morceau peut contenir TensorRT : il garde son registre propriétaire jusqu'au drain
  // de l'essai, jamais un cudaGraphExec nu. Toute erreur de drain interdit le repli sur le parent.
  struct Exec {
    std::unique_ptr<FusedCapturedGraphs> graph;
    RifeFusedEngine* owner = nullptr;
    cudaStream_t stream = nullptr;
    Exec() = default;
    Exec(RifeFusedEngine& engine, cudaStream_t scratch);
    Exec(const Exec&) = delete;
    Exec& operator=(const Exec&) = delete;
    Exec(Exec&&) noexcept;
    Exec& operator=(Exec&&) noexcept;
    ~Exec();
    void reset() noexcept;
    FusedCapturedGraphs* get() const { return graph.get(); }
  };
  struct Io {
    const void* in = nullptr;
    void* out = nullptr;
  };

  Io io(int piece) const;
  // La sortie du morceau par net (nul : TensorRT), ses canaux utiles copiés vers l'hôte.
  std::expected<std::vector<float>, Refusal> output(int piece, const RifeNativeNet* net);
  // Un graphe de kReps passes du morceau par net ; nul si la capture est refusée sans perte du contexte (une
  // note de journal nomme alors who, le réseau et sa variante).
  std::expected<Exec, Refusal> capture(int piece, const RifeNativeNet* net, std::string_view who);
  // Le temps d'une passe du morceau par net : un lot de chauffe, puis deux entre deux événements ; un lot,
  // le graphe exec, ou ses kReps passes lancées une à une s'il est nul.
  std::expected<double, Refusal> time(int piece, const RifeNativeNet* net, FusedCapturedGraphs* exec);
  std::expected<std::vector<std::string>, Refusal> profile_piece(const RifeNativeNet& net,
                                                                 std::string_view name, int p);

  RifeFusedEngine& engine_;
  cudaStream_t stream_;
  std::shared_ptr<SharedActivations> shared_;
  Tensor input_;
  std::vector<std::string> notes_;
};

}  // namespace kirari::gpu::cuda
