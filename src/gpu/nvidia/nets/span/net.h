// Sections : Façade ; Corps par largeur.
//
// Le SPAN entier par nos noyaux, vu de l'extérieur. Le lecteur ne charge que le FP16 natif
// (nets/span/native16.cu, sans CUTLASS) ; le FP8 de CUTLASS (nets/span/fp8_64.cu, aucun de ses en-têtes ici)
// reste compilé, mais aucun paquet FP8 n'est plus produit (docs/decisions.md). Dégroupage, conv_1, les blocs
// SPAB, conv_cat, to_pixel (DepthToSpace fondu à son épilogue), lancés l'un après l'autre sur le flux donné.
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

// Comment calculer un modèle à 48 canaux (kKernelsVersion 4, chantier SPAN 1). Native : noyaux de 48
// colonnes, K des convolutions 3×3 mis à plat (9 × 48 = 432, en tuiles de 64 sans queue par position) ;
// PerTap : 48 colonnes, K par position du filtre (le quart des tuiles K reste masqué) ; Padded : l'ancien
// calcul en 64 canaux dont 16 nuls. Les deux derniers ne servent qu'à la mesure (kirari_span_fp8_run).
enum class SpanFp8Width : std::uint8_t { Native, PerTap, Padded };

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
  static constexpr int kScales = 1 + 3 * kBlocks;
  int blocks = kBlocks;           // 2 à kBlocks (étape 3.2c : le b5f48 en a 5)
  const float* scales = nullptr;  // 1 + 3·blocks échelles E4M3 d'activation (kScales places)
  SpanFp8ConvView first;
  SpanFp8ConvView conv[kBlocks][3];
  SpanFp8ConvView attention[kBlocks];
  SpanFp8ConvView concat;
  SpanFp8ConvView pixel;
  bool acc16 =
      false;  // conv_cat, to_pixel (étape 3.5a) et les blocs FP8 (kKernelsVersion 3) accumulent en f16
  // Canaux réels du modèle (span_fp8::Package::real_channels) : 64, ou 48 pour un b5f48, dont le paquet
  // range les poids en 64 avec des zéros. Les poids ci-dessus sont toujours ceux du paquet, rangés en 64.
  int channels = 64;
  SpanFp8Width width48 = SpanFp8Width::Native;
  // Le SPAN entier en FP16, sans quantification, par nos noyaux natifs (docs/moteurs.md). Les échelles
  // sont alors ignorées, acc16 aussi (le natif somme selon sums).
  bool fp16 = false;
  // FP16 natif seulement : les sommes. F32 au cran Qualité du lecteur (drapeau acc32 du paquet) et avec
  // kirari_span_fp8_run --acc32 ; sinon en f16, comme AnimeJaNai.
  SpanNativeSums sums = SpanNativeSums::F16;
  // FP16 natif seulement : le corps en bandes de band lignes de demi-résolution
  // (archive/docs-avant-tri:docs/span-native16.md, « Bandes ») ; ce qu'une couche lit tient encore en L2. 0 :
  // chaque couche sur l'image entière ; kBandAuto : le plus de lignes que le L2 de la carte tient (auto_band,
  // nets/span/native16.cu) ; kirari_span_fp8_run --band N au banc. Les bandes ne changent aucune somme,
  // seulement l'ordre des tuiles.
  static constexpr int kBandAuto = -1;
  int band = kBandAuto;
  // FP16 natif seulement : les poids de chaque pas k en mémoire partagée, une fois par bloc de noyau au lieu
  // d'une fois par warp depuis le L2 (archive/docs-avant-tri:docs/span-native16.md, « Poids partagés »). Même
  // sortie au bit près. Auto : à 48 canaux (b5f48, −3,7 % au banc), pas à 64 (b8f64, +4,1 %) ;
  // kirari_span_fp8_run --shared-weights ou --no-shared-weights pour forcer.
  SpanSharedWeights shared_weights = SpanSharedWeights::Auto;
  // FP16 natif, sommes f16 : les 3×3 par Winograd, F(2×2) en C64 ou vertical en C48 et C64.
  // Sans essai du moteur, Auto lance les convolutions directes.
  SpanWinograd winograd = SpanWinograd::Auto;
  // FP8 seulement : conv_1 (dégroupage fondu), conv_cat et to_pixel par les noyaux du FP16 natif
  // (nets/span/fp8_body.cuh) au lieu de CUTLASS ; les blocs restent en CUTLASS FP8. --span-native-edges.
  bool native_edges = false;
  // FP8 C64 ou C48 en K à plat : c1 et c2 en E4M3 natif, ainsi que c3 en C48 à sommes f32.
  bool native_relu = false;
  // Zone de travail compacte du SPAN FP16 C64, demandée après un refus de mémoire au chargement.
  bool compact_workspace = false;
  // FP16 natif en bandes, image entière, sm 8.0 et plus : les lignes de T1, T2, X0 et X1 que plus personne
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

// Ce que SpanFp8Net::poll_accumulator a changé.
enum class SpanFp8AccChange : std::uint8_t { None, ToF32, ToF16 };

class SpanFp8Net {
 public:
  // Vrai pour sm 8.9 (Ada) seulement : les noyaux emploient les mma FP8 de cette architecture. CMake les
  // compile aussi pour sm 12.0 (CUDA_ARCHITECTURES « 89-real;120 »), mais ils n'y sont pas pris : le FP8
  // reste éteint sur RTX 50 tant qu'aucune mesure ne l'y a jugé.
  static bool supported_device(int major, int minor);
  // Le SPAN FP16 natif (SpanFp8Weights::fp16) : sm 7.5, 8.6, 8.7, 8.9 et 12.0, les architectures de la
  // bibliothèque des noyaux. Le chargement les juge sur la carte contre le calcul du processeur
  // (span_fp8_check.h) : hors 8.9, personne ne les a vus tourner.
  static bool supported_fp16_device(int major, int minor);
  // La version des noyaux, écrite au reçu (étape 3.7b) : à augmenter à chaque changement de ce qu'ils
  // calculent (un paquet validé avec d'autres noyaux se revalide). 1 : état après les étapes 3.1 à 3.5 ;
  // 2 : poids FP8 des blocs à une échelle par canal de sortie (étape 10.3) ; 3 : la variante acc16 accumule
  // aussi les blocs FP8 en f16, poids rangés 16 fois plus bas (deuxième passe TensorRT, N3) ; 4 : un modèle à
  // 48 canaux se calcule en 48 (SpanFp8Width::Native) et non plus en 64 dont 16 nuls ; 5 : les tuiles de 48
  // colonnes chargent toutes leurs lignes (Cfg::kTM) et to_pixel reprend sa tuile de 64 : un paquet jugé par
  // la version 4 l'a été avec un troisième plan faux ; 6 : l'accumulateur f16 borne une somme débordée et
  // passe au f32, la porte juge aussi le blanc plein et la mire saturée. Le retour au f16 après un temps
  // (poll_accumulator) ne change pas la version : chaque image se calcule comme avant.
  static constexpr int kKernelsVersion = 6;

  // Envoie les poids sur l'appareil courant (FP8 pour les blocs) et prépare les lancements. height et width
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

  // Accumulateur f16 (SpanFp8Weights::acc16) : une image dont une somme déborde sort avec cette somme bornée
  // au plus grand f16 (rien d'infini ni de NaN). poll_accumulator, une fois avant chaque corps, la compte et
  // applique span_fp8::Acc16Policy : des débordements rapprochés passent le réseau au f32 pour un temps, puis
  // il revient au f16. Autre chose que None : les lancements ont changé, un graphe capturé avant est à
  // refaire. Toujours None sans acc16. launch l'appelle.
  SpanFp8AccChange poll_accumulator();
  // Les images débordées depuis la création (exact une fois le flux attendu) ; 0 sans acc16.
  int overflow_frames() const;

  // Tuiles qui bougent (kernels/spec/span_tiles.h, SpanFp8Body) : la grille du corps (tile_w nul : le corps
  // CUTLASS ne calcule que l'image entière), les masques d'appareil des lancements suivants (nuls : l'image
  // entière) et le décalage de la sortie d'avant.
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

// Le réseau SPAN FP8 d'une largeur donnée (64 canaux, ou 48 sans rembourrage), derrière SpanFp8Net. Les
// largeurs sont des instanciations d'un même gabarit (nets/span/fp8_body.cuh) réparties sur deux unités de
// compilation (nets/span/fp8_64.cu pour 64, nets/span/fp8_48.cu pour 48) : chacune reste sous la taille visée
// et se compile en parallèle. Comme nets/span/net.h, sans std::expected ni <format> (nvcc).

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
  virtual SpanFp8AccChange poll_accumulator() = 0;  // SpanFp8Net::poll_accumulator
  virtual int overflow_frames() const = 0;
  // Tuiles qui bougent (kernels/spec/span_tiles.h). Un corps qui ne sait calculer que l'image entière
  // (CUTLASS) garde ces défauts.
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

// height, width : l'image d'entrée, déjà jugée par span_fp8::size_refusal.
std::unique_ptr<SpanFp8Body> make_span_fp8_body64(int height, int width);
// flat : K mis à plat (kFewChannels, sans queue masquée par position du filtre) ; sinon K par position
// (kOptimized : seules les colonnes de sortie sont réduites à 48). La mesure sur la carte tranche.
std::unique_ptr<SpanFp8Body> make_span_fp8_body48(int height, int width, bool flat);
// Le SPAN FP16 natif (nets/span/native16.cu, noyaux écrits sans CUTLASS) : 64 ou 48 canaux ; sommes en f16,
// ou en f32 (SpanNativeSums).
std::unique_ptr<SpanFp8Body> make_span_fp8_body16(int height, int width, int channels, SpanNativeSums sums);

}  // namespace kirari::gpu::cuda
