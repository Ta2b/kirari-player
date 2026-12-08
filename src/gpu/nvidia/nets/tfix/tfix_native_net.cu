// Sections : Tampons et tailles ; Choix et lancement des convolutions ; Noyaux propres à TemporalFix ;
// Couches et morceaux ; Le réseau.
//
// TemporalFix natif (tfix_native_net.h) : les couches de chaque morceau planifiées une fois (tranche des
// canaux d'entrée, tuile des canaux de sortie, K découpé, grille), leurs poids rangés dans l'ordre des
// fragments B du mma (conv_native::pack), puis un lancement par couche. Les six appuis d'un bloc passent en
// un lot (Params::batch). Les activations entre deux couches alternent entre deux tampons de la zone de
// travail ; l'entrée d'un ResConv reste donc lisible pour son addition résiduelle. Les sommes partielles
// d'une couche à K découpé vont dans un troisième tampon, après les deux.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "gpu/nvidia/kernels/conv/conv.cuh"
#include "gpu/nvidia/nets/rife/plan.h"
#include "gpu/nvidia/nets/tfix/tfix_fused.cuh"
#include "gpu/nvidia/nets/tfix/tfix_glue_conv.h"
#include "gpu/nvidia/nets/tfix/tfix_head.h"
#include "gpu/nvidia/nets/tfix/tfix_native_net.h"
#include "kernels/spec/tfix_fused.h"

namespace kirari::gpu::cuda {
namespace {

namespace cn = conv_native;

// --- Tampons et tailles ---

// L'entrée de la tête au pas de 24 (--tfix-conf-fused) : ses 25 canaux sans le temps ni le rembourrage.
constexpr int kHeadCompactLd = 24;

constexpr int pad16(int c) {
  return (c + 15) / 16 * 16;
}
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
  ~Buffer() {
    if (ptr_ != nullptr) static_cast<void>(cudaFree(ptr_));
  }
  cudaError_t upload(const void* host, std::size_t bytes) {
    const cudaError_t error = cudaMalloc(&ptr_, bytes);
    if (error != cudaSuccess) {
      ptr_ = nullptr;
      return error;
    }
    return cudaMemcpy(ptr_, host, bytes, cudaMemcpyHostToDevice);
  }
  template <class T>
  const T* as() const {
    return static_cast<const T*>(ptr_);
  }

 private:
  void* ptr_ = nullptr;
};

// Les façons de lancer une couche : 3 × 3 de pas 1, de pas 2, ou de pas 2 depuis les trois plans d'une image
// (la première couche de l'encodeur).
enum class Kind : std::uint8_t { kSame, kHalf, kImage };

using Launch = void (*)(dim3 grid, int smem, cudaStream_t stream, const cn::BatchParams& p);

// --- Choix et lancement des convolutions ---

template <int Kc, int CT, int S, int Rows, cn::In I, cn::Acc A>
void launch_one(dim3 grid, int smem, cudaStream_t stream, const cn::BatchParams& p) {
  cn::conv_kernel<Kc, CT, 3, S, Rows, I, cn::Out::kNhwc, A, false, true>
      <<<grid, cn::kThreads, static_cast<std::size_t>(smem), stream>>>(p);
}

// La tuile de 64 colonnes n'existe qu'en sommes f16 : en f32 ou mixtes, ses 128 registres d'accumulateurs
// f32 débordent. Celle de 48 (--tfix-tile48, le même conv_kernel que la queue de DistilDRBA) aussi : seules
// les sommes f16 de la fenêtre la prennent.
template <int Kc, int S, int Rows, cn::In I, cn::Acc A>
Launch by_tile(int ct) {
  if (ct == 16) return launch_one<Kc, 16, S, Rows, I, A>;
  if (ct == 32) return launch_one<Kc, 32, S, Rows, I, A>;
  if constexpr (A == cn::Acc::kF16) {
    if (ct == 48) return launch_one<Kc, 48, S, Rows, I, A>;
    if (ct == 64) return launch_one<Kc, 64, S, Rows, I, A>;
  }
  return nullptr;
}

template <cn::Acc A>
Launch pick(Kind kind, int kc, int ct) {
  using cn::In;
  switch (kind) {
    case Kind::kSame:
      if (kc == 16) return by_tile<16, 1, 2, In::kNhwc, A>(ct);
      if (kc == 32) return by_tile<32, 1, 2, In::kNhwc, A>(ct);
      if (kc == 64) return by_tile<64, 1, 2, In::kNhwc, A>(ct);
      return nullptr;
    case Kind::kHalf:
      if (kc == 16) return by_tile<16, 2, 1, In::kNhwc, A>(ct);
      if (kc == 32) return by_tile<32, 2, 1, In::kNhwc, A>(ct);
      return nullptr;
    case Kind::kImage:
      return kc == 16 ? by_tile<16, 2, 1, In::kImage, A>(ct) : nullptr;
  }
  return nullptr;
}

// Lignes par warp : 1 en pas 2 (tuile d'entrée de 8 × 32 sorties sous 48 Ko), 2 en pas 1.
int rows_of(Kind kind) {
  return kind == Kind::kSame ? 2 : 1;
}
int stride_of(Kind kind) {
  return kind == Kind::kSame ? 1 : 2;
}

// La fin d'une couche à K découpé (conv_native::reduce_kernel), une image du lot par blockIdx.y ; width :
// canaux de la grille z d'une image.
void launch_reduce(int width, int batch, cudaStream_t stream, const cn::BatchParams& p) {
  const long count = static_cast<long>(p.oh) * p.ow * (width / 8);
  const dim3 grid(static_cast<unsigned>((count + 255) / 256), static_cast<unsigned>(batch));
  cn::reduce_kernel<cn::Out::kNhwc, true><<<grid, 256, 0, stream>>>(p, width);
}

// Les traits de l'encodeur : sa dernière convolution (par pixel au pas 8, 4 canaux, ih × iw) agrandie à
// h × w, Resize linéaire demi-pixel du graphe, en quatre plans.
// --- Noyaux propres à TemporalFix ---

__global__ void traits_kernel(const __half* in, int ih, int iw, __half* out, int h, int w) {
  const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (x >= w || y >= h) return;
  const tfix::Axis ax = tfix::resize_axis(x, iw, w);
  const tfix::Axis ay = tfix::resize_axis(y, ih, h);
  const tfix::View v{const_cast<__half*>(in), 1, 8};  // NOLINT(cppcoreguidelines-pro-type-const-cast) lu
  const long long plane = static_cast<long long>(h) * w;
  for (int c = 0; c < kernels::kTfixTraits; ++c)
    out[c * plane + static_cast<long long>(y) * w + x] = __float2half_rn(tfix::resized(v, c, iw, ax, ay));
}

// La dernière couche de la tête (un canal, sans activation ni résiduel), sommes f32 sur les cœurs CUDA ; la
// tuile de 16 canaux des tensor cores y ferait seize fois le travail utile. Quatre fils par point, chacun
// huit canaux lus en 16 octets : les lectures d'une chaîne sont contiguës (un fil par point les éparpillait
// au pas de 64 octets). Les quatre sommes se rejoignent par échanges de chaîne ; le premier fil écrit le
// point (le canal puis sept zéros). w : [9][32], in au pas 32, out au pas 8.
constexpr int kSingleCin = 32;
constexpr int kSingleLanes = kSingleCin / 8;
constexpr int kSingleRow = 128;  // fils par ligne de bloc : 32 points
constexpr int kSingleRows = 2;
static_assert(kernels::tfix_out_ld(1, true) == 8, "single_kernel écrit 8 canaux par point");

__global__ void __launch_bounds__(kSingleRow* kSingleRows)
    single_kernel(const __half* in, __half* out, const float* w, float bias, int h, int width) {
  __shared__ float taps[9 * kSingleCin];
  const int tid = static_cast<int>(threadIdx.y * blockDim.x + threadIdx.x);
  for (int i = tid; i < 9 * kSingleCin; i += static_cast<int>(blockDim.x * blockDim.y)) taps[i] = w[i];
  __syncthreads();
  const int lane = static_cast<int>(threadIdx.x) % kSingleLanes;
  const int x = static_cast<int>(blockIdx.x) * (kSingleRow / kSingleLanes) +
                static_cast<int>(threadIdx.x) / kSingleLanes;
  const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  const bool inside = x < width && y < h;
  const long plane = static_cast<long>(h) * width;
  const __half* image = in + static_cast<long>(blockIdx.z) * plane * kSingleCin + lane * 8;
  float sum = 0.F;
  if (inside) {
#pragma unroll
    for (int tap = 0; tap < 9; ++tap) {
      const int sy = y + tap / 3 - 1;
      const int sx = x + tap % 3 - 1;
      if (sy < 0 || sy >= h || sx < 0 || sx >= width) continue;
      const uint4 v =
          *reinterpret_cast<const uint4*>(image + (static_cast<long>(sy) * width + sx) * kSingleCin);
      const auto* pairs = reinterpret_cast<const __half2*>(&v);
      const float* t = taps + tap * kSingleCin + lane * 8;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 f = __half22float2(pairs[k]);
        sum += f.x * t[2 * k] + f.y * t[2 * k + 1];
      }
    }
  }
  // Toute la chaîne échange, dehors compris (sommes nulles) : les quatre fils d'un point sont voisins.
  sum += __shfl_xor_sync(0xFFFFFFFFU, sum, 1);
  sum += __shfl_xor_sync(0xFFFFFFFFU, sum, 2);
  if (!inside || lane != 0) return;
  const __half2 first = __halves2half2(__float2half_rn(sum + bias), __float2half_rn(0.F));
  const __half2 zero = __float2half2_rn(0.F);
  uint4 point;
  auto* pairs = reinterpret_cast<__half2*>(&point);
  pairs[0] = first;
  pairs[1] = zero;
  pairs[2] = zero;
  pairs[3] = zero;
  *reinterpret_cast<uint4*>(out + static_cast<long>(blockIdx.z) * plane * 8 +
                            (static_cast<long>(y) * width + x) * 8) = point;
}

// --- Couches et morceaux ---

struct Layer {
  Kind kind = Kind::kSame;
  Launch launch = nullptr;
  int kc = 16, ct = 16, tiles = 1, ksplit = 1;
  int ih = 0, iw = 0, oh = 0, ow = 0;
  int in_ld = 0, out_ld = 0, cin = 0;
  bool residual = false;
  bool activation = false;
  bool single = false;  // single_kernel : poids f32 [9][cin] dans w, biais dans single_bias
  float single_bias = 0.F;
  Buffer w, bias, slope;
  dim3 grid;
  int smem = 0;
  // La première couche des blocs 1 et 2, colle comprise (tfix_glue_conv.h) ; nul : la colle écrit X.
  TfixGlueConvLaunch glue = nullptr;
};

// Les couches d'un morceau et sa zone de travail : deux tampons de peak octets, puis les sommes partielles.
struct Piece {
  std::vector<Layer> layers;
  int batch = 1;
  std::int64_t peak = 0;
  std::int64_t partial = 0;
  std::int64_t bytes() const { return 2 * peak + partial; }
};

// Les poids et le biais d'une couche, le facteur du résiduel replié : w[o] · s, b[o] · s ; zéros dans le
// rembourrage des canaux.
struct Folded {
  const RifeNativeConv& conv;
  float factor(int o) const { return conv.scale.empty() ? 1.F : conv.scale[static_cast<std::size_t>(o)]; }
  float weight(int o, int tap, int c) const {
    if (o >= conv.cout || c >= conv.cin) return 0.F;
    return conv.weights[(static_cast<std::size_t>(o) * 9 + tap) * conv.cin + c] * factor(o);
  }
  float bias(int o) const {
    return o >= conv.cout ? 0.F : conv.bias[static_cast<std::size_t>(o)] * factor(o);
  }
};

// Un envoi de poids : faux, avec l'erreur, s'il a échoué.
bool uploaded(cudaError_t result, std::string& error) {
  if (result == cudaSuccess) return true;
  static_cast<void>(cudaGetLastError());
  error = std::string("poids de TemporalFix natif : ") + cudaGetErrorString(result);
  return false;
}

// La dernière couche de la tête (un canal, sans activation ni résiduel, 32 canaux d'entrée au pas 32) va à
// single_kernel.
bool takes_single(const RifeNativeConv& conv, const Layer& layer) {
  return conv.cout == 1 && layer.kind == Kind::kSame && conv.scale.empty() && conv.slope.empty() &&
         layer.cin == kSingleCin && layer.in_ld == kSingleCin;
}

// La dernière couche de la tête par single_kernel : ses poids f32 [9][cin] et son biais.
bool build_single(const Folded& folded, Layer& layer, std::string& error) {
  layer.single = true;
  layer.out_ld = kernels::tfix_out_ld(1, true);
  layer.single_bias = folded.bias(0);
  const int cin = layer.cin;
  std::vector<float> taps(static_cast<std::size_t>(9) * cin);
  for (int tap = 0; tap < 9; ++tap)
    for (int c = 0; c < cin; ++c) taps[static_cast<std::size_t>(tap) * cin + c] = folded.weight(0, tap, c);
  return uploaded(layer.w.upload(taps.data(), taps.size() * sizeof(float)), error);
}

// --- Le réseau ---

class Net final : public TfixNativeNet {
 public:
  Net(ConvSums sums, TfixNativeTrials trials) : sums_(sums), trials_(trials) {
    int device = 0;
    if (cudaGetDevice(&device) == cudaSuccess)
      static_cast<void>(cudaDeviceGetAttribute(&sms_, cudaDevAttrMultiProcessorCount, device));
    sms_ = std::max(sms_, 1);
  }

  // Les couches d'un morceau : entrée ih × iw au pas in_ld (0 : l'image en plans), lot de batch images,
  // sortie attendue out_h × out_w à out_channels canaux.
  bool plan(const RifeNativePiece& piece, int ih, int iw, int in_ld, int batch, int out_h, int out_w,
            int out_channels, std::string& error) {
    Piece planned;
    planned.batch = batch;
    if (piece.empty()) {
      error = "morceau vide";
      return false;
    }
    planned.layers = std::vector<Layer>(piece.size());
    for (std::size_t i = 0; i < piece.size(); ++i) {
      const RifeNativeConv& conv = piece[i];
      Layer& layer = planned.layers[i];
      const bool last = i + 1 == piece.size();
      const bool image = in_ld == 0 && i == 0;
      if (conv.transposed || (conv.stride != 1 && conv.stride != 2)) {
        error = "couche " + std::to_string(i) + " : ni 3 × 3 de pas 1 ni de pas 2";
        return false;
      }
      layer.cin = pad16(conv.cin);
      layer.in_ld = image ? 0 : in_ld;
      if (image ? conv.cin != 3 || conv.stride != 2 : layer.cin != in_ld) {
        error = "couche " + std::to_string(i) + " : " + std::to_string(conv.cin) + " canaux pour un pas de " +
                std::to_string(in_ld);
        return false;
      }
      layer.kind = image ? Kind::kImage : conv.stride == 2 ? Kind::kHalf : Kind::kSame;
      layer.ih = ih;
      layer.iw = iw;
      layer.oh = conv.stride == 2 ? (ih - 1) / 2 + 1 : ih;
      layer.ow = conv.stride == 2 ? (iw - 1) / 2 + 1 : iw;
      if (!build(conv, layer, last, batch, planned.partial, error)) return false;
      ih = layer.oh;
      iw = layer.ow;
      in_ld = layer.out_ld;
      const std::int64_t bytes = std::int64_t{batch} * layer.oh * layer.ow * layer.out_ld * 2;
      if (!last) planned.peak = std::max(planned.peak, align256(bytes));
      if (last && (layer.oh != out_h || layer.ow != out_w || conv.cout != out_channels)) {
        error = "taille ou canaux de la sortie";
        return false;
      }
    }
    pieces_.push_back(std::move(planned));
    return true;
  }
  // La place d'un morceau absent (l'encodeur d'une fenêtre) : run le refuse.
  void skip() { pieces_.emplace_back(); }

  // L'encodeur : sa zone, puis la sortie de sa dernière couche (h × w au pas 8) avant son agrandissement.
  std::int64_t encoder_bytes() const {
    if (pieces_.empty() || pieces_[0].layers.empty()) return 0;
    const Layer& last = pieces_[0].layers.back();
    return pieces_[0].bytes() + align256(std::int64_t{last.oh} * last.ow * last.out_ld * 2);
  }
  std::int64_t encoder_workspace_bytes() const override { return encoder_bytes(); }
  std::int64_t workspace_bytes() const override {
    std::int64_t most = encoder_bytes();
    for (std::size_t i = 1; i < pieces_.size(); ++i) {
      if (!uses_fused_head(i)) most = std::max(most, pieces_[i].bytes());
    }
    return most;
  }
  ConvSums sums() const override { return sums_; }
  // Le pas 24 n'existe que pour la tête fondue en sommes f16 (tfix_head.cu) ; la tête couche par couche lit
  // le pas 32 des convolutions.
  int head_in_ld() const override {
    const bool fused = uses_fused_head(static_cast<std::size_t>(kernels::kTfixLevels) + 1);
    return trials_.conf_fused && fused && sums_ == ConvSums::kF16
               ? kHeadCompactLd
               : kernels::tfix_in_ld(kernels::kTfixConf, true);
  }
  int tile48_layers() const override {
    int count = 0;
    for (const Piece& piece : pieces_)
      count +=
          static_cast<int>(std::ranges::count_if(piece.layers, [](const Layer& l) { return l.ct == 48; }));
    return count;
  }

  cudaError_t encode(cudaStream_t stream, const void* image, void* traits, void* workspace) const override {
    if (pieces_.empty() || pieces_[0].layers.empty()) return cudaErrorInvalidValue;
    const Layer& last = pieces_[0].layers.back();
    auto* low = reinterpret_cast<__half*>(static_cast<std::uint8_t*>(workspace) + pieces_[0].bytes());
    if (cudaError_t e = run(stream, 0, image, low, workspace); e != cudaSuccess) return e;
    const int h = pieces_[0].layers.front().ih;
    const int w = pieces_[0].layers.front().iw;
    const dim3 block(16, 16);
    const dim3 grid(static_cast<unsigned>((w + 15) / 16), static_cast<unsigned>((h + 15) / 16));
    traits_kernel<<<grid, block, 0, stream>>>(low, last.oh, last.ow, static_cast<__half*>(traits), h, w);
    return cudaGetLastError();
  }
  cudaError_t window(cudaStream_t stream, int k, const void* x, void* y, void* workspace) const override {
    if (k < 0 || k > kernels::kTfixLevels) return cudaErrorInvalidValue;
    const auto index = static_cast<std::size_t>(k) + 1;
    if (uses_fused_head(index)) {
      const Layer& first = pieces_[index].layers.front();
      return head_->run(stream, x, y, first.ih, first.iw, pieces_[index].batch, head_in_ld());
    }
    return run(stream, index, x, y, workspace);
  }
  bool glues(int k) const override {
    const auto index = static_cast<std::size_t>(k) + 1;
    return k >= 1 && k < kernels::kTfixLevels && index < pieces_.size() && !pieces_[index].layers.empty() &&
           pieces_[index].layers.front().glue != nullptr;
  }
  cudaError_t window_glued(cudaStream_t stream, int k, const TfixShape& shape, void* y,
                           void* workspace) const override {
    if (!glues(k)) return cudaErrorInvalidValue;
    return run(stream, static_cast<std::size_t>(k) + 1, nullptr, y, workspace, &shape, k);
  }
  // La tête fondue (tfix_head.h), si la tête en a la forme ; sinon, elle passe couche par couche.
  void fuse_head(std::unique_ptr<TfixHead> head) { head_ = std::move(head); }
  // La colle des blocs 1 et 2 fondue dans leur première couche, si elle en a la forme : 3 × 3 de pas 2 sur
  // 32 canaux en une tranche, sans K découpé ni résiduel.
  void fuse_glue() {
    for (int k = 1; k < kernels::kTfixLevels; ++k) {
      const auto index = static_cast<std::size_t>(k) + 1;
      if (index >= pieces_.size() || pieces_[index].layers.empty()) continue;
      Layer& first = pieces_[index].layers.front();
      if (first.kind == Kind::kHalf && first.cin == 32 && first.kc == 32 && first.ksplit == 1 &&
          !first.residual && !first.single)
        first.glue = pick_tfix_glue_conv(sums_, first.ct);
    }
  }

 private:
  // La tête fondue écrit directement dans la sortie, sans les tampons du plan de repli.
  bool uses_fused_head(std::size_t index) const {
    return index == static_cast<std::size_t>(kernels::kTfixLevels) + 1 && head_ != nullptr &&
           index < pieces_.size() && !pieces_[index].layers.empty();
  }

  // Tranche des canaux d'entrée, tuile des canaux de sortie, poids rangés, lancement, K découpé.
  bool build(const RifeNativeConv& conv, Layer& layer, bool last, int batch, std::int64_t& partial,
             std::string& error) {
    const auto sent = [&](cudaError_t result) { return uploaded(result, error); };
    const Folded folded{conv};
    layer.residual = !conv.scale.empty();
    layer.activation = !conv.slope.empty();
    const int cin = layer.cin;
    if (last && takes_single(conv, layer)) return build_single(folded, layer, error);
    const int cout = pad16(conv.cout);
    const bool half = layer.kind != Kind::kSame;
    layer.kc = layer.kind == Kind::kImage ? 16 : (cin % 64 == 0 && !half) ? 64 : cin % 32 == 0 ? 32 : 16;
    layer.ct = choose_tile(layer, cout, batch);
    layer.tiles = cout / layer.ct;
    // La sortie du morceau au pas que la colle lit, celle d'une couche intérieure au pas de 16.
    layer.out_ld = last ? kernels::tfix_out_ld(conv.cout, true) : cout;
    if (layer.residual && layer.out_ld != layer.in_ld) {
      error = "résiduel entre deux pas différents";
      return false;
    }
    cn::Dense dense;
    dense.cout = cout;
    dense.cin = cin;
    dense.w.resize(static_cast<std::size_t>(cout) * 9 * cin);
    for (int n = 0; n < cout; ++n)
      for (int tap = 0; tap < 9; ++tap)
        for (int c = 0; c < cin; ++c)
          dense.w[(static_cast<std::size_t>(n) * 9 + tap) * cin + c] =
              __float2half_rn(folded.weight(n, tap, c));
    const std::vector<std::uint32_t> packed = cn::packed_weights(dense, layer.ct);
    std::vector<float> biases;
    for (int o = 0; o < cout; ++o) biases.push_back(folded.bias(o));
    if (layer.activation) {
      std::vector<float> slope(static_cast<std::size_t>(cout), 0.F);
      std::copy(conv.slope.begin(), conv.slope.end(), slope.begin());
      if (!sent(layer.slope.upload(slope.data(), slope.size() * sizeof(float)))) return false;
    }
    if (!sent(layer.w.upload(packed.data(), packed.size() * sizeof(std::uint32_t))) ||
        !sent(layer.bias.upload(biases.data(), biases.size() * sizeof(float))))
      return false;
    layer.launch = sums_ == ConvSums::kF16     ? pick<cn::Acc::kF16>(layer.kind, layer.kc, layer.ct)
                   : sums_ == ConvSums::kMixed ? pick<cn::Acc::kMixed>(layer.kind, layer.kc, layer.ct)
                                               : pick<cn::Acc::kF32>(layer.kind, layer.kc, layer.ct);
    if (layer.launch == nullptr) {
      error = "aucun noyau pour cette couche";
      return false;
    }
    const int rows = rows_of(layer.kind);
    const int th = cn::kWarps * rows;
    layer.grid = dim3(static_cast<unsigned>((layer.ow + cn::kTW - 1) / cn::kTW),
                      static_cast<unsigned>((layer.oh + th - 1) / th), static_cast<unsigned>(layer.tiles));
    layer.smem = cn::smem_bytes(layer.kc, layer.ct, 3, stride_of(layer.kind), rows);
    layer.ksplit = split_for(layer, batch);
    layer.grid.z *= static_cast<unsigned>(layer.ksplit * batch);
    if (layer.ksplit > 1) {
      partial = std::max(partial, align256(std::int64_t{batch} * layer.ksplit * layer.oh * layer.ow *
                                           layer.tiles * layer.ct * 4));
    }
    return true;
  }

  // Les parts de K d'une couche dont la grille (lot compris) fait moins de deux vagues (le bloc 0, au 1/32
  // de l'image) : assez pour deux vagues, au plus une par prise et tranche. Ni une couche lue dans l'image.
  int split_for(const Layer& layer, int batch) const {
    if (layer.kind == Kind::kImage) return 1;
    const long blocks = static_cast<long>(layer.grid.x) * layer.grid.y * layer.grid.z * batch;
    const long want = 2L * sms_;
    if (blocks >= want) return 1;
    const long units = static_cast<long>(layer.cin / layer.kc) * 9;
    return static_cast<int>(std::min((want + blocks - 1) / blocks, units));
  }

  // La plus large tuile de sortie (64, ou 32 en f32) qui laisse assez de blocs pour remplir la carte (deux
  // vagues), lot compris. Sous --tfix-tile48, 48 après 32 : seules les couches dont 32 ne divise pas les
  // sorties (48 canaux : la conv. de pas 2 du bloc 0, le bloc 2) la prennent, au lieu de trois tuiles de 16
  // qui rechargeaient chacune l'entrée ; celles de 96 gardent leurs trois tuiles de 32. La condition des deux
  // vagues est celle de split_for : une couche qui prend 48 n'a pas de K découpé, pas plus qu'avec 16, et
  // chaque sortie garde ses sommes dans le même ordre (tranche, prise, demi-K), au bit près.
  int choose_tile(const Layer& layer, int cout, int batch) const {
    const int th = cn::kWarps * rows_of(layer.kind);
    const long cells =
        static_cast<long>((layer.ow + cn::kTW - 1) / cn::kTW) * ((layer.oh + th - 1) / th) * batch;
    for (const int ct : {64, 32, 48}) {
      if ((sums_ != ConvSums::kF16 && (ct == 64 || ct == 48)) || (ct == 48 && !trials_.tile48) ||
          cout % ct != 0)
        continue;
      if (cells * (cout / ct) >= 2L * sms_) return ct;
    }
    return 16;
  }

  // glue : la première couche calcule sa colle (niveau level) au lieu de lire in.
  cudaError_t run(cudaStream_t stream, std::size_t index, const void* in, void* out, void* workspace,
                  const TfixShape* glue = nullptr, int level = 0) const {
    if (index >= pieces_.size() || pieces_[index].layers.empty()) return cudaErrorInvalidValue;
    const Piece& piece = pieces_[index];
    auto* ws = static_cast<std::uint8_t*>(workspace);
    __half* const buffers[2] = {reinterpret_cast<__half*>(ws), reinterpret_cast<__half*>(ws + piece.peak)};
    auto* const partial = reinterpret_cast<float*>(ws + 2 * piece.peak);
    const __half* from = static_cast<const __half*>(in);
    for (std::size_t i = 0; i < piece.layers.size(); ++i) {
      const Layer& layer = piece.layers[i];
      const bool last = i + 1 == piece.layers.size();
      __half* to = last ? static_cast<__half*>(out) : buffers[i % 2];
      if (layer.single) {
        constexpr int kPoints = kSingleRow / kSingleLanes;
        const dim3 block(kSingleRow, kSingleRows);
        const dim3 grid(static_cast<unsigned>((layer.ow + kPoints - 1) / kPoints),
                        static_cast<unsigned>((layer.oh + kSingleRows - 1) / kSingleRows),
                        static_cast<unsigned>(piece.batch));
        single_kernel<<<grid, block, 0, stream>>>(from, to, layer.w.as<float>(), layer.single_bias, layer.oh,
                                                  layer.ow);
        from = to;
        continue;
      }
      cn::BatchParams p;
      p.in = from;
      p.in_ld = layer.in_ld;
      p.in_plane = static_cast<long>(layer.ih) * layer.iw;
      p.ih = layer.ih;
      p.iw = layer.iw;
      p.out = to;
      p.out_ld = layer.out_ld;
      p.out_ch = layer.out_ld;
      p.oh = layer.oh;
      p.ow = layer.ow;
      p.w = layer.w.as<uint4>();
      p.bias = layer.bias.as<float>();
      p.slope = layer.activation ? layer.slope.as<float>() : nullptr;
      p.skip = layer.residual ? from : nullptr;
      p.skip_ld = layer.in_ld;
      p.cin = layer.cin;
      p.tiles = layer.tiles;
      p.ksplit = layer.ksplit;
      p.partial = layer.ksplit > 1 ? partial : nullptr;
      p.batch = piece.batch;
      p.in_batch = static_cast<long>(layer.ih) * layer.iw * layer.in_ld;
      p.out_batch = static_cast<long>(layer.oh) * layer.ow * layer.out_ld;
      p.skip_batch = p.in_batch;
      if (i == 0 && glue != nullptr)
        layer.glue(layer.grid, layer.smem, stream, p, *glue, level);
      else
        layer.launch(layer.grid, layer.smem, stream, p);
      if (layer.ksplit > 1) launch_reduce(layer.tiles * layer.ct, piece.batch, stream, p);
      from = to;
    }
    return cudaGetLastError();
  }

  ConvSums sums_;
  TfixNativeTrials trials_;
  int sms_ = 1;
  std::vector<Piece> pieces_;
  std::unique_ptr<TfixHead> head_;
};

}  // namespace

std::unique_ptr<TfixNativeNet> TfixNativeNet::create(const std::vector<RifeNativePiece>& pieces, int height,
                                                     int width, ConvSums sums, std::string& error,
                                                     TfixNativeTrials trials) {
  if (pieces.size() != 2 + kernels::kTfixLevels || !kernels::tfix_size_valid(height, width)) {
    error = "l'encodeur, trois blocs et la tête attendus, à une taille paire";
    return nullptr;
  }
  // Un rôle à la fois : l'encodeur seul, ou les blocs et la tête seuls (les autres morceaux vides).
  std::array<bool, 2 + kernels::kTfixLevels> filled{};
  for (std::size_t i = 0; i < filled.size(); ++i) filled[i] = !pieces[i].empty();
  const std::optional<bool> role = kernels::tfix_native_encoder(filled);
  if (!role) {
    error = "l'encodeur seul, ou les trois blocs et la tête seuls, attendus";
    return nullptr;
  }
  const bool encoder = *role;
  auto net = std::make_unique<Net>(sums, trials);
  if (!encoder) net->skip();
  if (encoder &&
      !net->plan(pieces[0], height, width, 0, 1, height / 2, width / 2, kernels::kTfixTraits, error)) {
    error = "encodeur : " + error;
    return nullptr;
  }
  for (int b = 0; b < kernels::kTfixLevels; ++b) {
    const kernels::TfixDims x = kernels::tfix_block_x(b, height, width);
    const kernels::TfixDims y = kernels::tfix_block_y(b, height, width);
    if (!encoder && !net->plan(pieces[static_cast<std::size_t>(b) + 1], x.height, x.width,
                               kernels::tfix_in_ld(x.channels, true), kernels::kTfixSupports, y.height,
                               y.width, kernels::kTfixY, error)) {
      error = "bloc " + std::to_string(b) + " : " + error;
      return nullptr;
    }
  }
  const kernels::TfixDims half = kernels::tfix_level(2, height, width);
  if (!encoder &&
      !net->plan(pieces.back(), half.height, half.width, kernels::tfix_in_ld(kernels::kTfixConf, true),
                 kernels::kTfixSupports, half.height, half.width, 1, error)) {
    error = "tête : " + error;
    return nullptr;
  }
  if (!encoder) {
    // Une tête d'une autre forme reste couche par couche : la raison n'empêche rien.
    std::string unfused;
    net->fuse_head(TfixHead::create(pieces.back(), sums, unfused));
    net->fuse_glue();
  }
  // Les poids partent par cudaMemcpy, que les flux non bloquants des voies n'attendent pas.
  if (cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) {
    error = std::string("envoi des poids : ") + cudaGetErrorString(e);
    return nullptr;
  }
  return net;
}

}  // namespace kirari::gpu::cuda
