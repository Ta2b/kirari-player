// Sections : Plan des lancements ; Couches.
//
// Ce que partagent le réseau du RIFE natif (nets/rife/net.cu), ses lancements (nets/rife/pick.cu) et le
// rangement de ses poids (nets/rife/weights.cu) : les façons de lancer une couche, la forme qu'un réglage
// au chargement choisit pour chacune, et ses poids en FP16. Les convolutions du GMFSS natif
// (nets/gmfss/conv_plan.cu) prennent les mêmes noyaux et le même rangement. Lu par nvcc seulement (C++20).

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "gpu/nvidia/kernels/conv/stream.h"
#include "gpu/nvidia/nets/rife/kernels.h"
#include "gpu/nvidia/nets/rife/native.cuh"
#include "gpu/nvidia/nets/rife/net.h"

// --- Plan des lancements ---

namespace kirari::gpu::cuda::rife_native {

// Les façons de lancer une couche.
enum class Kind : std::uint8_t {
  kSame,     // 3 × 3, pas 1
  kHalf,     // 3 × 3, pas 2
  kImage,    // 3 × 3, pas 2, depuis les trois plans d'une image (première couche de l'encodeur)
  kPhase,    // transposée 4 × 4 de pas 2, une phase par blockIdx.z, sortie par pixel
  kPlanes4,  // transposée de l'encodeur, 3 × 3 aux 16 sorties phase · 4 + c, sortie en quatre plans
  kShuffle,  // GMFSS natif (nets/gmfss/plan.cuh) : 3 × 3 de pas 1 suivie du PixelShuffle(2), par phases
};

// La forme d'une couche : tranche des canaux d'entrée (kc), tuile des canaux de sortie (ct), lignes par
// warp (rows : la tuile de pixels fait 4 · rows lignes sur 32 colonnes), parts de K (ksplit), poids de toute
// la prise suivante chargés pendant la prise courante (ahead), au prix d'un second jeu de registres. bands :
// la forme en flux (kernels/conv/stream.cuh), bands bandes au plus par bloc ; 0, la tuile de conv_kernel.
struct Config {
  int kc = 16;
  int ct = 16;
  int rows = 2;
  int ksplit = 1;
  bool ahead = false;
  int bands = 0;
  bool compact_encoder = false;
  bool resident_residual = false;
};

constexpr int kernel_size(Kind kind) {
  return kind == Kind::kPhase ? 2 : 3;
}
constexpr int stride_of(Kind kind) {
  return kind == Kind::kHalf || kind == Kind::kImage ? 2 : 1;
}

using Launch = void (*)(dim3 grid, int smem, cudaStream_t stream, const Params& p);

// Ce qui borne les formes d'une couche : canaux d'entrée et de sortie (complétés à 16), grille de sortie,
// phases (4 pour une transposée de bloc).
struct Extent {
  int cin = 16;
  int cout = 16;
  int oh = 0;
  int ow = 0;
  int phases = 1;
};

// Le noyau de cette forme, ou nul s'il n'existe pas : tuile de 64 colonnes hors sommes f16 (ses 128
// registres d'accumulateurs f32 débordent), une ligne par warp en f32 ou en pas 2 (non construits), poids à
// l'avance seulement en pas 1 (kSame), tranche de 32 ou 64, hors f32 : les ResConv des blocs, où les poids
// d'une couche large viennent du L2.
Launch pick_for(RifeNativeSums sums, Kind kind, int kc, int ct, int rows, bool ahead = false);
// ResConv K32 et C32 : une ligne par warp en sommes FP16, deux en sommes FP32.
// Voir can_reside pour l'interface.
Launch pick_resident_residual(RifeNativeSums sums);
// Formes exactes de l'encodeur : RGB sans rembourrage en mémoire partagée, transposée sans prises nulles.
Launch pick_compact_encoder(RifeNativeSums sums, Kind kind, const Config& cfg);
// Les trois premières convolutions du GridNet peuvent lire les plans de groupes de huit canaux.
Launch pick_blocked8(RifeNativeSums sums, const Config& cfg);
// Les formes à essayer au réglage : toute tranche, tuile, hauteur et avance qu'un noyau fait, chacune sans
// découpe de K, et découpée assez pour deux vagues sur sms multiprocesseurs quand sa grille en fait moins
// (les blocs grossiers, 30 × 17 pixels au 1/32 de 1080p), au plus une part par prise et tranche. Ni
// l'encodeur ni une couche lue dans l'image ne découpent K : pleine taille, leur grille remplit déjà la
// carte.
std::vector<Config> configs(RifeNativeSums sums, Kind kind, const Extent& extent, int sms);
// La forme en flux (Config::bands > 0) : son noyau, ou nul s'il n'existe pas (3 × 3 de pas 1, tranche de 64
// et une ligne par warp ; tuile de 64 en sommes f16, de 32 en f16 ou mixtes) ; ses formes à essayer, quand
// toute l'entrée tient en une tranche (bandes par bloc : conv_stream::band_counts). Le GMFSS natif et les
// ResConv 64 du RIFE natif les ajoutent à celles de configs.
Launch pick_stream(RifeNativeSums sums, Kind kind, const Config& cfg);
std::vector<Config> stream_configs(RifeNativeSums sums, Kind kind, const Extent& extent, int sms);
const char* sums_name(RifeNativeSums sums);
// La fin d'une couche à K découpé (reduce_kernel), width : canaux de la grille z.
void launch_reduce(bool phase, int width, cudaStream_t stream, const Params& p);

// La première couche du dernier bloc en pleine résolution (d = 1), ou de l'avant-dernier à moitié (d = 2) :
// une convolution 3 × 3 de pas 2 sur les 28 canaux de X (32 rangés), que nets/rife/glue.cu calcule à la
// volée au lieu de les lire (la colle, nets/rife/fused.cuh). La tuile d'entrée d'une ligne par warp fait 65 ×
// 9 pixels de X, 65d × 9d points pleine résolution ; le relèvement de chaque source (le Y d'un bloc
// précédent, d'échelle scale) y prend au plus glue_capacity(scale, d) pixels de Y. Sur len + 1 points pleine
// résolution, le Z agrandi couvre au plus ⌈len / scale⌉ + 2 points (coarse_span), le Y la moitié arrondie
// au-dessus, plus un.
__host__ __device__ constexpr int glue_span(int len, int scale) {
  const int z = (len + scale - 1) / scale + 1;
  return (z + 1) / 2 + 1;
}
__host__ __device__ constexpr int glue_capacity(int scale, int reduce) {
  return glue_span(65 * reduce - 1, scale) * glue_span(9 * reduce - 1, scale);
}
using GlueLaunch = void (*)(dim3 grid, int smem, cudaStream_t stream, const Params& p,
                            const FusedGlueParams& g);
// Le noyau de cette première couche : flows blocs d'avant, réduction reduce (le dernier bloc de 4.25 ou du
// lite après 4 ou 3 flots, d = 1 ; l'avant-dernier après 3 ou 2, d = 2), une tuile de ct sorties (16 ou 32,
// la couche entière) ; nul sinon. Sa grille : (⌈ow / 32⌉, ⌈oh / 4⌉, 1).
GlueLaunch pick_glue(RifeNativeSums sums, int flows, int reduce, int ct);
// D2 en FP16 sur Ada : les sources multiples de 4 partagent des texels par carré 2×2.
GlueLaunch pick_d2_taps(std::span<const int> scales);
// D2 en CUDA direct FP32 : plans fixes du Lite (8, 4) et du 4.25 (8, 8, 4).
GlueLaunch pick_d2_direct32(std::span<const int> scales);
// Ces deux découpages D1 en 1080p gardent les sommes FP32, avec les échelles et les pas connus.
GlueLaunch pick_d1_direct32(std::span<const int> scales);
// Ses octets de mémoire partagée, pour des sources d'échelles scales (la dernière porte 52 canaux).
int glue_smem(std::span<const int> scales, int reduce);
// D1 en FP16 sur Ada : la tuile étroite sépare le flot et le warp dans le même bloc CUDA.
inline constexpr int kStagedGlueWidth = 16;
// Les échelles fixes ne sont retenues que pour les plans mesurés et l'encodage rangé par pixel.
GlueLaunch pick_staged_glue(std::span<const int> scales);
int staged_glue_smem(std::span<const int> scales);

// La dernière couche du dernier bloc (la transposée), fin comprise (nets/rife/finish.cu) : sa première
// tuile de 32 canaux seulement (le flot du bloc et le masque y sont), puis fused_finish dans son épilogue au
// lieu d'écrire Y. Le noyau de la tranche kc et de rows lignes par warp, pour des sommes de tête (f16 ou f32,
// une ligne par warp en f16 seulement) ; nul sinon. Sa grille : (⌈ow / 32⌉, ⌈oh / (4 · rows)⌉, 4) ; ses
// paramètres ceux de la couche, poids rangés pour une tuile de 32, sans découpe de K.
using FinishLaunch = void (*)(dim3 grid, int smem, cudaStream_t stream, const Params& p,
                              const FusedFinishParams& f);
// shared_phases : les quatre phases dans un CTA, réservé à la tête Lite K32 mesurée en 1080p.
FinishLaunch pick_finish(RifeNativeSums sums, int kc, int rows, bool shared_phases = false);

// Les poids d'une couche en FP16, [phase][cout][prise][cin] (cout et cin complétés à 16 par des zéros), le
// bêta d'un résiduel replié (w · s, b · s), et ses biais [phase][cout]. Une seule phase hors transposée de
// bloc ; la transposée de l'encodeur en 16 sorties phase · 4 + c sur 9 prises.
struct Dense {
  int phases = 1;
  int cout = 0;
  int taps = 9;
  int cin = 0;
  std::vector<__half> w;
  std::vector<float> bias;
};
Dense dense_weights(const RifeNativeConv& conv, Kind kind, int cin);
// Les poids rangés dans l'ordre des fragments B du mma pour une tuile de ct sorties : un paquet par phase et
// par tuile.
std::vector<std::uint32_t> packed_weights(const Dense& dense, int ct);

}  // namespace kirari::gpu::cuda::rife_native

// --- Couches ---

// Une couche du RIFE natif telle que le réseau (nets/rife/net.cu) la lance, et le banc qui règle sa forme
// au chargement (nets/rife/bench.cu). Lu par nvcc seulement (C++20).

namespace kirari::gpu::cuda::rife_native {

constexpr std::int64_t align256(std::int64_t bytes) {
  return (bytes + 255) / 256 * 256;
}

// Mémoire d'appareil possédée.
class Buffer {
 public:
  Buffer() = default;
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  Buffer(Buffer&& other) noexcept : ptr_(std::exchange(other.ptr_, nullptr)) {}
  Buffer& operator=(Buffer&&) = delete;
  ~Buffer() { release(); }
  cudaError_t allocate(std::size_t bytes) {
    release();
    const cudaError_t error = cudaMalloc(&ptr_, bytes);
    if (error != cudaSuccess) ptr_ = nullptr;
    return error;
  }
  // Sur la voie stream, que les noyaux du banc suivent : une copie synchrone depuis la mémoire paginée peut
  // rendre la main avant la fin de son transfert, qu'une voie non bloquante ne suit pas.
  cudaError_t upload(const void* host, std::size_t bytes, cudaStream_t stream) {
    const cudaError_t error = allocate(bytes);
    return error != cudaSuccess ? error : cudaMemcpyAsync(ptr_, host, bytes, cudaMemcpyHostToDevice, stream);
  }
  template <class T>
  T* as() const {
    return static_cast<T*>(ptr_);
  }
  void release() {
    if (ptr_ != nullptr) static_cast<void>(cudaFree(ptr_));
    ptr_ = nullptr;
  }

 private:
  void* ptr_ = nullptr;
};

class Event {
 public:
  Event() {
    if (cudaEventCreate(&event_) != cudaSuccess) event_ = nullptr;
  }
  Event(const Event&) = delete;
  Event& operator=(const Event&) = delete;
  ~Event() {
    if (event_ != nullptr) static_cast<void>(cudaEventDestroy(event_));
  }
  cudaEvent_t get() const { return event_; }

 private:
  cudaEvent_t event_ = nullptr;
};

struct Layer {
  Kind kind = Kind::kSame;
  RifeNativeSums sums = RifeNativeSums::kF16;
  Config cfg;
  Launch launch = nullptr;
  int phases = 1, cout = 16, tiles = 1;  // cout : complété à 16, tiles = cout / cfg.ct
  int ih = 0, iw = 0, oh = 0, ow = 0;
  int in_ld = 0, out_ld = 0, out_ch = 0, cin = 0;
  bool residual = false;
  bool activation = false;
  int rejected = 0;  // formes écartées au réglage : sortie différente de la référence
  Buffer w, bias, slope;
  dim3 grid;
  int smem = 0;
  // La première couche du dernier bloc en pleine résolution ou de l'avant-dernier à moitié, entrée calculée
  // à la volée (pick_glue) : son noyau (nul sinon), ses poids rangés pour une tuile de toute la couche, sa
  // grille, sa mémoire partagée, les échelles des sources de la colle qui la dimensionnent et la réduction
  // de son X.
  GlueLaunch glue = nullptr;
  Buffer glue_w;
  dim3 glue_grid;
  int glue_smem = 0;
  std::vector<int> glue_scales;
  int glue_reduce = 1;
  GlueLaunch staged_glue = nullptr;
  dim3 staged_glue_grid;
  int staged_glue_smem = 0;
  bool stage_motion = false;
  // La dernière couche du dernier bloc, fin comprise (pick_finish) : son noyau (nul sinon), ses poids rangés
  // pour une tuile de 32, ses tuiles de 32 par phase, sa grille et sa mémoire partagée.
  FinishLaunch finish = nullptr;
  Buffer finish_w;
  int finish_tiles = 0;
  dim3 finish_grid;
  int finish_smem = 0;

  std::int64_t in_bytes() const { return std::int64_t{ih} * iw * (in_ld == 0 ? 3 : in_ld) * 2; }
  std::int64_t out_bytes() const {
    const std::int64_t cells = std::int64_t{oh} * ow;
    if (kind == Kind::kPlanes4) return 16 * cells * 2;
    return (kind == Kind::kPhase ? 4 : 1) * cells * out_ld * 2;
  }
  std::int64_t partial_bytes() const {
    return cfg.ksplit > 1 ? align256(std::int64_t{cfg.ksplit} * oh * ow * phases * cout * 4) : 0;
  }
};

// Le flux ne change le calendrier que des ResConv 3 × 3 sur 64 canaux, hors phases et bordures transposées.
inline bool can_stream(const Layer& layer) {
  return layer.kind == Kind::kSame && layer.residual && layer.cin == 64 && layer.cout == 64 &&
         layer.phases == 1 && layer.ih == layer.oh && layer.iw == layer.ow;
}

inline bool can_reside(const Layer& layer, const Config& cfg) {
  const int channels = layer.cin;
  const bool sums_fit = (layer.sums == RifeNativeSums::kF16 && cfg.rows == 1) ||
                        (layer.sums == RifeNativeSums::kF32 && cfg.rows == 2);
  return layer.kind == Kind::kSame && sums_fit && layer.residual && layer.activation && channels == 32 &&
         layer.cout == channels && layer.in_ld == channels && layer.out_ld == channels &&
         layer.out_ch == channels && layer.phases == 1 && layer.ih == layer.oh && layer.iw == layer.ow &&
         cfg.kc == 32 && cfg.ct == channels && cfg.ksplit == 1 && !cfg.ahead && cfg.bands == 0 &&
         !cfg.compact_encoder;
}

// La forme cfg pour cette couche : lancement, grille, mémoire partagée ; faux si aucun noyau ne la fait.
inline bool shape(Layer& layer, const Config& cfg) {
  const bool stream = cfg.bands > 0;
  if (stream && !can_stream(layer)) return false;
  if (cfg.resident_residual && !can_reside(layer, cfg)) return false;
  const Launch launch = cfg.resident_residual ? pick_resident_residual(layer.sums)
                        : cfg.compact_encoder ? pick_compact_encoder(layer.sums, layer.kind, cfg)
                        : stream              ? pick_stream(layer.sums, layer.kind, cfg)
                                 : pick_for(layer.sums, layer.kind, cfg.kc, cfg.ct, cfg.rows, cfg.ahead);
  if (launch == nullptr || layer.cin % cfg.kc != 0 || layer.cout % cfg.ct != 0) return false;
  layer.cfg = cfg;
  layer.launch = launch;
  layer.tiles = layer.cout / cfg.ct;
  const int th = kWarps * cfg.rows;
  const int tiles_y = (layer.oh + th - 1) / th;
  const int grid_y = stream ? conv_stream::strips_for(tiles_y, cfg.bands) : tiles_y;
  layer.grid = dim3(static_cast<unsigned>((layer.ow + kTW - 1) / kTW), static_cast<unsigned>(grid_y),
                    static_cast<unsigned>(layer.phases * layer.tiles * cfg.ksplit));
  if (cfg.compact_encoder && layer.kind == Kind::kImage) {
    using Input = Geometry<3, 2, 1>;
    layer.smem = std::max(Input::kIR * Input::kIC * static_cast<int>(sizeof(uint2)),
                          th * kTW * (cfg.ct + 8) * static_cast<int>(sizeof(__half)));
  } else {
    layer.smem = stream
                     ? conv_stream::smem_bytes(cfg.kc, cfg.rows)
                     : smem_bytes(cfg.kc, cfg.ct, kernel_size(layer.kind), stride_of(layer.kind), cfg.rows);
  }
  return true;
}

// Les paramètres d'un lancement : de from vers to, poids w (rangés pour la tuile de la forme posée).
inline Params params(const Layer& layer, const __half* from, __half* to, float* partial, const void* w) {
  Params p;
  p.in = from;
  p.in_ld = layer.in_ld;
  p.in_plane = static_cast<long>(layer.ih) * layer.iw;
  p.ih = layer.ih;
  p.iw = layer.iw;
  p.out = to;
  p.out_ld = layer.out_ld;
  p.out_ch = layer.out_ch;
  p.out_plane = 4L * layer.oh * layer.ow;
  p.oh = layer.oh;
  p.ow = layer.ow;
  p.w = static_cast<const uint4*>(w);
  p.bias = layer.bias.as<const float>();
  p.slope = layer.activation ? layer.slope.as<const float>() : nullptr;
  p.skip = layer.residual ? from : nullptr;
  p.skip_ld = layer.in_ld;
  p.cin = layer.cin;
  p.tiles = layer.tiles;
  p.ksplit = layer.cfg.ksplit;
  p.partial = layer.cfg.ksplit > 1 ? partial : nullptr;
  return p;
}

inline void enqueue(const Layer& layer, cudaStream_t stream, const Params& p) {
  layer.launch(layer.grid, layer.smem, stream, p);
  if (layer.cfg.ksplit > 1) launch_reduce(layer.kind == Kind::kPhase, layer.phases * layer.cout, stream, p);
}

// La colle g convient-elle au noyau à entrée calculée de layer : même réduction, X à la taille de l'entrée
// de la couche et l'image d fois plus grande, X au pas 32 ou flot compact en pleine résolution,
// sources aux échelles prévues, rangées au pas 56 ?
inline bool glue_fits(const Layer& layer, const FusedGlueParams& g) {
  const int d = layer.glue_reduce;
  const bool valid_pitch = g.x_pitch == 32 || (d == 1 && g.x_pitch == kRifeCompactFlowPitch);
  if (layer.glue == nullptr || g.reduce != d || !valid_pitch || g.out_height != layer.ih ||
      g.out_width != layer.iw || g.height != d * layer.ih || g.width != d * layer.iw ||
      g.flows != static_cast<int>(layer.glue_scales.size()))
    return false;
  for (int j = 0; j < g.flows; ++j)
    if (g.source[j].scale != layer.glue_scales[static_cast<std::size_t>(j)] || g.source[j].pitch != 56)
      return false;
  return true;
}

// La fin f convient-elle au noyau de layer : la pleine résolution de sa sortie (Z, le double de Y, lui-même
// le double de la grille de chaque phase) ?
inline bool finish_fits(const Layer& layer, const FusedFinishParams& f) {
  return layer.finish != nullptr && f.height == 4 * layer.oh && f.width == 4 * layer.ow &&
         (f.x_pitch == 0 || f.x_pitch == 32 || f.x_pitch == kRifeCompactFlowPitch);
}

// Le banc du réglage, sur la voie stream : une entrée de valeurs variées entre -1 et 1 (un défaut de
// rangement ne passe pas inaperçu, comme il passerait sur une entrée uniforme) et une sortie à la taille de
// la plus grande couche vue, la sortie de la forme de référence, les sommes partielles. Il règle les couches
// du RIFE natif et celles du GMFSS natif (nets/gmfss/conv_plan.cu) : une forme lui est un lancement (Shot).
class Bench {
 public:
  struct Timing {
    float ms = std::numeric_limits<float>::infinity();  // infini : la forme ne se lance pas (ressources)
    bool differs = false;  // sa sortie s'écarte de la référence plus que l'ordre des sommes ne l'explique
  };
  // Une forme d'une couche : les octets qu'elle lit (in sert aussi de résiduel), écrit et somme en partie
  // (K découpé), ses sommes, et son lancement de in vers out sur la voie donnée.
  struct Shot {
    std::int64_t in_bytes = 0;
    std::int64_t out_bytes = 0;
    std::int64_t partial_bytes = 0;
    RifeNativeSums sums = RifeNativeSums::kF16;
    bool bit_exact = false;  // mêmes bits FP16 pour les changements d'ordonnancement
    std::function<void(cudaStream_t, const __half* in, __half* out, float* partial)> enqueue;
  };
  explicit Bench(cudaStream_t stream) : stream_(stream) {}
  bool ready() const { return start_.get() != nullptr && stop_.get() != nullptr; }
  // La sortie de la forme : la référence des formes suivantes.
  bool reference(const Shot& shot, std::string& error);
  // Le temps de la forme, en millisecondes : trois lancements capturés en un graphe, comme en lecture (un
  // lancement direct pénaliserait la découpe de K, deux noyaux par couche), le meilleur de trois rejeux
  // après un de chauffe ; avant, un lancement sur une sortie remplie de NaN, comparé à la référence (une
  // valeur non écrite ne passe pas). Rien et error rempli sur une erreur CUDA.
  std::optional<Timing> time(const Shot& shot, std::string& error);
  // Les mêmes pour une couche du RIFE natif, de la forme posée (shape), poids w.
  bool reference(const Layer& layer, const void* w, std::string& error) {
    return reference(shot_of(layer, w), error);
  }
  std::optional<Timing> time(const Layer& layer, const void* w, std::string& error) {
    return time(shot_of(layer, w), error);
  }

 private:
  static Shot shot_of(const Layer& layer, const void* w) {
    return Shot{.in_bytes = layer.in_bytes(),
                .out_bytes = layer.out_bytes(),
                .partial_bytes = layer.partial_bytes(),
                .sums = layer.sums,
                // Toute forme retenue rend les mêmes bits que la référence : le réglage choisit la vitesse,
                // jamais l'image (une modification des noyaux ne change pas l'export par un autre réglage).
                .bit_exact = true,
                .enqueue = [&layer, w](cudaStream_t stream, const __half* in, __half* out, float* partial) {
                  rife_native::enqueue(layer, stream, params(layer, in, out, partial, w));
                }};
  }
  bool reserve(const Shot& shot, std::string& error);
  cudaError_t poison(const Buffer& out, const Shot& shot);
  // La sortie du dernier lancement s'écarte-t-elle de la référence ? Rien sur une erreur CUDA.
  std::optional<bool> differs(const Shot& shot, std::string& error);
  static bool failed(const char* what, cudaError_t result, std::string& error);

  cudaStream_t stream_;
  Buffer in_, out_, ref_, partial_, stats_;
  std::int64_t in_bytes_ = 0, out_bytes_ = 0, partial_bytes_ = 0;
  Event start_, stop_;
};

}  // namespace kirari::gpu::cuda::rife_native
