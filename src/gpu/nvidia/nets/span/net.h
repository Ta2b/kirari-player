// Sections : Façade ; Corps par largeur.
//
// Le SPAN entier par nos noyaux, vu de l'extérieur : le FP16 natif (nets/span/native16.cu). Dégroupage,
// conv_1, les blocs SPAB, conv_cat, to_pixel (DepthToSpace fondu à son épilogue), lancés l'un après l'autre
// sur le flux donné.
// Entrée 1×3×H×W et sortie 1×3×2H×2W en FP16 NCHW, comme le SPAN en ONNX.
//
// Cette interface n'emploie ni std::expected ni <format> : nvcc (EDG) ne les lit pas, et le .cu qui
// l'implémente est compilé par lui. nets/span/engine.cpp la convertit en Refusal.

#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>
#include <memory>
#include <string>

#include "gpu/nvidia/io/ring_surface.h"
#include "kernels/spec/span_tiles.h"

// --- Façade ---

namespace kirari::gpu::cuda {

// Une convolution vue sans copie : poids FP16 (motifs binaires) rangés [sortie][ligne][colonne][entrée],
// biais f32.
struct SpanFp8ConvView {
  const std::uint16_t* weights = nullptr;
  const float* bias = nullptr;
};

// Les sommes du SPAN FP16 natif (nets/span/native.cuh, Acc) : en f16 ; en f32, au débit moitié des
// tensor cores des GeForce. Les sommes promues (16 produits en f16 par mma, total en f32) ont perdu au banc
// (docs/decisions.md).
enum class SpanNativeSums : std::uint8_t { F16, F32 };
// Poids partagés du FP16 natif (SpanFp8Weights::shared_weights) : Auto les prend à 48 canaux seulement.
enum class SpanSharedWeights : std::uint8_t { Auto, On, Off };
// Winograd du FP16 natif : On force F(2×2, 3×3) et Vertical la transformée par paires de lignes.
// Auto laisse le choix au chargement de SpanFp8Engine.
enum class SpanWinograd : std::uint8_t {
  Auto,
  On,
  Off,
  Vertical,
  VerticalUnrolled,
  VerticalSecondDirect,
  VerticalDirectRelu
};

inline bool span_ada_device() {
  int device = 0;
  cudaDeviceProp props{};
  if (cudaGetDevice(&device) != cudaSuccess || cudaGetDeviceProperties(&props, device) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return false;
  }
  return props.major == 8 && props.minor == 9;
}

// Le contenu d'un gpu/span_fp8/package.h, sans ses vecteurs. Les pointeurs ne servent que pendant create().
struct SpanFp8Weights {
  static constexpr int kBlocks = 8;
  int blocks = kBlocks;  // 2 à kBlocks (étape 3.2c : le b5f48 en a 5)
  SpanFp8ConvView first;
  SpanFp8ConvView conv[kBlocks][3];
  SpanFp8ConvView attention[kBlocks];
  SpanFp8ConvView concat;
  SpanFp8ConvView pixel;
  // Canaux réels du modèle (span_fp8::Package::real_channels) : 64, ou 48 pour un b5f48, dont le paquet
  // range les poids en 64 avec des zéros. Les poids ci-dessus sont toujours ceux du paquet, rangés en 64.
  int channels = 64;
  // Les sommes. F32 au cran Qualité du lecteur (drapeau acc32 du paquet) et avec
  // kirari_span_fp8_run --acc32 ; sinon en f16, comme AnimeJaNai.
  SpanNativeSums sums = SpanNativeSums::F16;
  // Le corps en bandes de band lignes de demi-résolution
  // (archive/docs-avant-tri:docs/span-native16.md, « Bandes ») ; ce qu'une couche lit tient encore en L2. 0 :
  // chaque couche sur l'image entière ; kBandAuto : le plus de lignes que le L2 de la carte tient (auto_band,
  // nets/span/native16.cu) ; kirari_span_fp8_run --band N au banc. Les bandes ne changent aucune somme,
  // seulement l'ordre des tuiles.
  static constexpr int kBandAuto = -1;
  int band = kBandAuto;
  // Les poids de chaque pas k en mémoire partagée, une fois par bloc de noyau au lieu
  // d'une fois par warp depuis le L2 (archive/docs-avant-tri:docs/span-native16.md, « Poids partagés »). Même
  // sortie au bit près. Auto : à 48 canaux (b5f48, −3,7 % au banc), pas à 64 (b8f64, +4,1 %) ;
  // kirari_span_fp8_run --shared-weights ou --no-shared-weights pour forcer.
  SpanSharedWeights shared_weights = SpanSharedWeights::Auto;
  // Sommes f16 : les 3×3 par Winograd, F(2×2) en C64 ou vertical en C48 et C64.
  // Sans essai du moteur, Auto lance les convolutions directes.
  SpanWinograd winograd = SpanWinograd::Auto;
  // Zone de travail compacte du SPAN FP16 C64, demandée après un refus de mémoire au chargement.
  bool compact_workspace = false;
  // En bandes, image entière, sm 8.0 et plus : les lignes de T1, T2, X0 et X1 que plus personne
  // ne lit sont abandonnées dans le L2 (discard.global.L2) au lieu d'être réécrites en mémoire à leur
  // éviction (nets/span/l2_discard.cuh). Même sortie au bit près. --span-l2-discard, kirari_span_fp8_run
  // --l2-discard.
  bool l2_discard = false;
};

// Un masque par couche du corps, dans l'ordre de lancement, puis le cœur de la queue.
inline constexpr std::size_t kSpanBodyLayers = 2 + 3 * SpanFp8Weights::kBlocks;
inline constexpr std::size_t kSpanBodyMaskWords = kSpanBodyLayers * kernels::kSpanTileMaskWords;

// Un emplacement RGBA16 UNORM de l'anneau où to_pixel écrit aussi (étape 3.4a) : surface 0, pas d'anneau.
// Seuls les pixels de 0 à width-1 et de 0 à height-1 sont écrits.
struct SpanFp8Ring {
  RingSurface surface{};  // emplacement de l'anneau (ring_surface.h) ; object 0 : aucun
  int width = 0;
  int height = 0;
};

enum class SpanFp8Status : std::uint8_t { Ok, OutOfMemory, Failed };

class SpanFp8Net {
 public:
  // Le SPAN FP16 natif (SpanFp8Weights::fp16) : sm 7.5, 8.6, 8.7, 8.9 et 12.0, les architectures de la
  // bibliothèque des noyaux. Le chargement les juge sur la carte contre le calcul du processeur
  // (span_fp8_check.h) : hors 8.9, personne ne les a vus tourner.
  static bool supported_fp16_device(int major, int minor);
  // Envoie les poids sur l'appareil courant et prépare les lancements. height et width
  // sont déjà jugés par span_fp8::size_refusal. Nul si l'envoi échoue ; status et error disent pourquoi.
  static std::unique_ptr<SpanFp8Net> create(const SpanFp8Weights& weights, int height, int width,
                                            SpanFp8Status& status, std::string& error);
  ~SpanFp8Net();
  SpanFp8Net(const SpanFp8Net&) = delete;
  SpanFp8Net& operator=(const SpanFp8Net&) = delete;

  // Octets de travail que launch() demande (tampons intermédiaires), à fournir 256 octets alignés.
  std::int64_t workspace_bytes() const;

  // Pose la zone de travail : les paramètres des lancements portent ses adresses. À refaire quand la zone
  // change ; sans appel aux fonctions CUDA de flux, donc sans effet sur une capture de graphe en cours.
  void bind(void* workspace);

  // Lance les noyaux sur stream. input : 3×H×W FP16, output : 3×2H×2W FP16 (adresses d'appareil). Faux si un
  // lancement échoue (cudaGetLastError), avec le motif dans error.
  bool launch(cudaStream_t stream, const void* input, void* output, std::string& error);
  // launch en deux parts (étape 3.3) : le corps (dégroupage, conv_1, blocs, conv_cat ; 3·blocs + 3
  // lancements) ne dépend que de l'entrée et de la zone, une capture de graphe le prend par adresse d'entrée
  // ; la queue (to_pixel, DepthToSpace fondu : 1 lancement) écrit la sortie, lancée en direct avec son
  // adresse. output peut être nul si ring porte une surface : l'image ne va alors qu'à l'anneau, au bit près
  // de ce que write_rgba16 écrirait de la sortie FP16.
  bool launch_body(cudaStream_t stream, const void* input, std::string& error);
  bool launch_tail(cudaStream_t stream, void* output, const SpanFp8Ring& ring, std::string& error);

  // Tuiles qui bougent (kernels/spec/span_tiles.h, SpanFp8Body) : la grille du corps, les masques d'appareil
  // des lancements suivants (nuls : l'image entière) et le décalage de la sortie d'avant.
  kernels::SpanTileGrid tile_grid() const;
  void pack_tile_layers(std::span<const std::uint8_t> core, std::uint32_t* body) const;
  void set_tile_masks(const std::uint32_t* region, const std::uint32_t* core, bool layered = false);
  bool shift_output(cudaStream_t stream, const void* from, void* to, int dx, int dy, std::string& error);

 private:
  struct Impl;
  explicit SpanFp8Net(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace kirari::gpu::cuda

// --- Corps par largeur ---

// Le corps du réseau derrière SpanFp8Net : le SPAN FP16 natif, à 64 ou 48 canaux. Comme nets/span/net.h,
// sans std::expected ni <format> (nvcc).

namespace kirari::gpu::cuda {

class SpanFp8Body {
 public:
  SpanFp8Body() = default;
  virtual ~SpanFp8Body() = default;
  SpanFp8Body(const SpanFp8Body&) = delete;
  SpanFp8Body& operator=(const SpanFp8Body&) = delete;

  // Envoie les poids (déjà réduits à la largeur du corps) ; faux avec status et error si un envoi échoue.
  virtual bool upload(const SpanFp8Weights& weights, SpanFp8Status& status, std::string& error) = 0;
  virtual std::int64_t workspace_bytes() const = 0;
  virtual void bind(void* workspace) = 0;
  virtual bool launch_body(cudaStream_t stream, const void* input, std::string& error) = 0;
  virtual bool launch_tail(cudaStream_t stream, void* output, const SpanFp8Ring& ring,
                           std::string& error) = 0;
  // Tuiles qui bougent (kernels/spec/span_tiles.h). Un corps qui ne sait calculer que l'image entière
  // garde ces défauts.
  virtual kernels::SpanTileGrid tile_grid() const { return {}; }
  // Masques d'appareil (kSpanTileMaskWords mots chacun) des lancements suivants : region pour le corps, core
  // pour la queue ; nuls : l'image entière. Sans appel CUDA.
  virtual void pack_tile_layers(std::span<const std::uint8_t> /*core*/, std::uint32_t* /*body*/) const {}
  virtual void set_tile_masks(const std::uint32_t* /*region*/, const std::uint32_t* /*core*/,
                              bool /*layered*/) {}
  // La sortie FP16 NCHW (3 × 4fh × 4fw) from copiée dans to, décalée de (dx, dy) pixels de sortie : to(x, y)
  // = from(x − dx, y − dy) là où ce point est dans l'image, rien ailleurs. from et to distincts.
  virtual bool shift_output(cudaStream_t /*stream*/, const void* /*from*/, void* /*to*/, int /*dx*/,
                            int /*dy*/, std::string& error) {
    error = "ce corps ne décale pas sa sortie";
    return false;
  }
};

// height, width : l'image d'entrée, déjà jugée par span_fp8::size_refusal. Le SPAN FP16 natif
// (nets/span/native16.cu, noyaux écrits sans CUTLASS) : 64 ou 48 canaux ; sommes en f16, ou en f32
// (SpanNativeSums).
std::unique_ptr<SpanFp8Body> make_span_fp8_body16(int height, int width, int channels, SpanNativeSums sums);

}  // namespace kirari::gpu::cuda
