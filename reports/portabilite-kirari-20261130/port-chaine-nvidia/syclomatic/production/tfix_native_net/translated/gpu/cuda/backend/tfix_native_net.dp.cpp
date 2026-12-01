// TemporalFix natif (tfix_native_net.h) : les couches de chaque morceau planifiées une fois (tranche des
// canaux d'entrée, tuile des canaux de sortie, K découpé, grille), leurs poids rangés dans l'ordre des
// fragments B du mma (rife_native::pack), puis un lancement par couche. Les six appuis d'un bloc passent en
// un lot (Params::batch). Les activations entre deux couches alternent entre deux tampons de la zone de
// travail ; l'entrée d'un ResConv reste donc lisible pour son addition résiduelle. Les sommes partielles
// d'une couche à K découpé vont dans un troisième tampon, après les deux.
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "gpu/cuda/backend/rife_native_kernels.dp.hpp"
#include "gpu/cuda/backend/rife_native_plan.h"
#include "gpu/cuda/backend/tfix_fused.dp.hpp"
#include "gpu/cuda/backend/tfix_head.h"
#include "gpu/cuda/backend/tfix_native_net.h"
#include "kernels/spec/tfix_fused.h"
#include <cmath>

namespace kirari::gpu::cuda {
namespace {

namespace rn = rife_native;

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
    if (ptr_ !=
        nullptr) static_cast<void>(DPCT_CHECK_ERROR(dpct::dpct_free(ptr_, dpct::get_in_order_queue())));
  }
  dpct::err0 upload(const void* host, std::size_t bytes) try {
  dpct::device_ext& dev_ct1 = dpct::get_current_device();
  sycl::queue& q_ct1 = dev_ct1.in_order_queue();
    const dpct::err0 error = DPCT_CHECK_ERROR(ptr_ = (void*)sycl::malloc_device(bytes, q_ct1));
    /*
    DPCT1000:25: Error handling if-stmt was detected but could not be rewritten.
    */
    if (error != 0) {
      /*
      DPCT1001:24: The statement could not be removed.
      */
      ptr_ = nullptr;
      return error;
    }
    return DPCT_CHECK_ERROR(q_ct1.memcpy(ptr_, host, bytes).wait());
  }
  catch (sycl::exception const& exc) {
    std::cerr << exc.what() << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
    std::exit(1);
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

using Launch = void (*)(dpct::dim3 grid, int smem, dpct::queue_ptr stream, const rn::BatchParams& p);

template <int Kc, int CT, int S, int Rows, rn::In I, rn::Acc A>
void launch_one(dpct::dim3 grid, int smem, dpct::queue_ptr stream, const rn::BatchParams& p) {
  dpct::has_capability_or_fail(stream->get_device(), {sycl::aspect::fp16});

  stream->submit([&](sycl::handler& cgh) {
    sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(sycl::range<1>(static_cast<std::size_t>(smem)), cgh);

    cgh.parallel_for(
        sycl::nd_range<3>(grid * sycl::range<3>(1, 1, rn::kThreads), sycl::range<3>(1, 1, rn::kThreads)),
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
          rn::conv_kernel<Kc, CT, 3, S, Rows, I, rn::Out::kNhwc, A, false, true>(
              p, dpct_local_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get());
        });
  });
}

// La tuile de 64 colonnes n'existe qu'en sommes f16 : en f32 ou mixtes, ses 128 registres d'accumulateurs
// f32 débordent.
template <int Kc, int S, int Rows, rn::In I, rn::Acc A>
Launch by_tile(int ct) {
  if (ct == 16) return launch_one<Kc, 16, S, Rows, I, A>;
  if (ct == 32) return launch_one<Kc, 32, S, Rows, I, A>;
  if constexpr (A == rn::Acc::kF16) {
    if (ct == 64) return launch_one<Kc, 64, S, Rows, I, A>;
  }
  return nullptr;
}

template <rn::Acc A>
Launch pick(Kind kind, int kc, int ct) {
  using rn::In;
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

// La fin d'une couche à K découpé (rife_native::reduce_kernel), une image du lot par blockIdx.y ; width :
// canaux de la grille z d'une image.
void launch_reduce(int width, int batch, dpct::queue_ptr stream, const rn::BatchParams& p) {
  const long count = static_cast<long>(p.oh) * p.ow * (width / 8);
  const dpct::dim3 grid(static_cast<unsigned>((count + 255) / 256), static_cast<unsigned>(batch));
  {
    dpct::has_capability_or_fail(stream->get_device(), {sycl::aspect::fp16});

    stream->parallel_for(sycl::nd_range<3>(grid * sycl::range<3>(1, 1, 256), sycl::range<3>(1, 1, 256)),
                         [=](sycl::nd_item<3> item_ct1) {
                           rife_native::reduce_kernel<rn::Out::kNhwc, true>(p, width);
                         });
  }
}

// Les traits de l'encodeur : sa dernière convolution (par pixel au pas 8, 4 canaux, ih × iw) agrandie à
// h × w, Resize linéaire demi-pixel du graphe, en quatre plans.
void traits_kernel(const sycl::half* in, int ih, int iw, sycl::half* out, int h, int w) {
  auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  const int x =
      static_cast<int>(item_ct1.get_group(2) * item_ct1.get_local_range(2) + item_ct1.get_local_id(2));
  const int y =
      static_cast<int>(item_ct1.get_group(1) * item_ct1.get_local_range(1) + item_ct1.get_local_id(1));
  if (x >= w || y >= h) return;
  const tfix::Axis ax = tfix::resize_axis(x, iw, w);
  const tfix::Axis ay = tfix::resize_axis(y, ih, h);
  const tfix::View v{const_cast<sycl::half*>(in), 1, 8};  // NOLINT(cppcoreguidelines-pro-type-const-cast) lu
  const long long plane = static_cast<long long>(h) * w;
  for (int c = 0; c < kernels::kTfixTraits; ++c)
    out[c * plane + static_cast<long long>(y) * w + x] =
        sycl::vec<float, 1>(tfix::resized(v, c, iw, ax, ay))
            .convert<sycl::half, sycl::rounding_mode::rte>()[0];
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

/*
DPCT1110:12: The total declared local variable size in device function single_kernel exceeds 128 bytes and may
cause high register pressure. Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
void single_kernel(const sycl::half* in, sycl::half* out, const float* w, float bias, int h, int width,
                   float* taps) {
  auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();

  const int tid =
      static_cast<int>(item_ct1.get_local_id(1) * item_ct1.get_local_range(2) + item_ct1.get_local_id(2));
  for (int i = tid; i < 9 * kSingleCin;
       i += static_cast<int>(item_ct1.get_local_range(2) * item_ct1.get_local_range(1))) taps[i] = w[i];
  item_ct1.barrier(sycl::access::fence_space::local_space);
  const int lane = static_cast<int>(item_ct1.get_local_id(2)) % kSingleLanes;
  const int x = static_cast<int>(item_ct1.get_group(2)) * (kSingleRow / kSingleLanes) +
                static_cast<int>(item_ct1.get_local_id(2)) / kSingleLanes;
  const int y =
      static_cast<int>(item_ct1.get_group(1) * item_ct1.get_local_range(1) + item_ct1.get_local_id(1));
  const bool inside = x < width && y < h;
  const long plane = static_cast<long>(h) * width;
  const sycl::half* image = in + static_cast<long>(item_ct1.get_group(0)) * plane * kSingleCin + lane * 8;
  float sum = 0.F;
  if (inside) {
#pragma unroll
    for (int tap = 0; tap < 9; ++tap) {
      const int sy = y + tap / 3 - 1;
      const int sx = x + tap % 3 - 1;
      if (sy < 0 || sy >= h || sx < 0 || sx >= width) continue;
      const sycl::uint4 v =
          *reinterpret_cast<const sycl::uint4*>(image + (static_cast<long>(sy) * width + sx) * kSingleCin);
      const auto* pairs = reinterpret_cast<const sycl::half2*>(&v);
      const float* t = taps + tap * kSingleCin + lane * 8;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const sycl::float2 f = pairs[k].template convert<float, sycl::rounding_mode::automatic>();
        sum += f.x() * t[2 * k] + f.y() * t[2 * k + 1];
      }
    }
  }
  // Toute la chaîne échange, dehors compris (sommes nulles) : les quatre fils d'un point sont voisins.
  sum += dpct::permute_sub_group_by_xor(sycl::ext::oneapi::this_work_item::get_sub_group(), sum, 1);
  sum += dpct::permute_sub_group_by_xor(sycl::ext::oneapi::this_work_item::get_sub_group(), sum, 2);
  if (!inside || lane != 0) return;
  const sycl::half2 first =
      sycl::half2(sycl::vec<float, 1>(sum + bias).convert<sycl::half, sycl::rounding_mode::rte>()[0],
                  sycl::vec<float, 1>(0.F).convert<sycl::half, sycl::rounding_mode::rte>()[0]);
  const sycl::half2 zero = sycl::float2(0.F).convert<sycl::half, sycl::rounding_mode::rte>();
  sycl::uint4 point;
  auto* pairs = reinterpret_cast<sycl::half2*>(&point);
  pairs[0] = first;
  pairs[1] = zero;
  pairs[2] = zero;
  pairs[3] = zero;
  *reinterpret_cast<sycl::uint4*>(out + static_cast<long>(item_ct1.get_group(0)) * plane * 8 +
                                  (static_cast<long>(y) * width + x) * 8) = point;
}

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
  dpct::dim3 grid;
  int smem = 0;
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
bool uploaded(dpct::err0 result, std::string& error) {
  if (result == 0) return true;
  /*
  DPCT1010:26: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError
  function call was replaced with 0. You need to rewrite this code.
  */
  static_cast<void>(0);
  /*
  DPCT1009:27: SYCL reports errors using exceptions and does not use error codes. Please replace the
  "get_error_string_dummy(...)" with a real error-handling function.
  */
  error = std::string("poids de TemporalFix natif : ") + dpct::get_error_string_dummy(result);
  return false;
}

// La dernière couche de la tête (un canal, sans activation ni résiduel, 32 canaux d'entrée au pas 32) va à
// single_kernel.
bool takes_single(const RifeNativeConv& conv, const Layer& layer) {
  return conv.cout == 1 && layer.kind == Kind::kSame && conv.scale.empty() && conv.slope.empty() &&
         layer.cin == kSingleCin && layer.in_ld == kSingleCin;
}

// La dernière couche de la tête par single_kernel : ses poids f32 [9][cin] et son biais.
bool build_single(const Folded& folded, Layer& layer, std::string& error) try {
  layer.single = true;
  layer.out_ld = kernels::tfix_out_ld(1, true);
  layer.single_bias = folded.bias(0);
  const int cin = layer.cin;
  std::vector<float> taps(static_cast<std::size_t>(9) * cin);
  for (int tap = 0; tap < 9; ++tap)
    for (int c = 0; c < cin; ++c) taps[static_cast<std::size_t>(tap) * cin + c] = folded.weight(0, tap, c);
  return uploaded(layer.w.upload(taps.data(), taps.size() * sizeof(float)), error);
}
catch (sycl::exception const& exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

class Net final : public TfixNativeNet {
 public:
  explicit Net(RifeNativeSums sums) try : sums_(sums) {
    int device = 0;
    if (DPCT_CHECK_ERROR(device = dpct::get_current_device_id()) == 0)
      static_cast<void>(DPCT_CHECK_ERROR(sms_ = dpct::get_device(device).get_max_compute_units()));
    sms_ = std::max(sms_, 1);
  }
  catch (sycl::exception const& exc) {
    std::cerr << exc.what() << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
    std::exit(1);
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
  RifeNativeSums sums() const override { return sums_; }

  dpct::err0 encode(dpct::queue_ptr stream, const void* image, void* traits, void* workspace) const override
      try {
    if (pieces_.empty() || pieces_[0].layers.empty()) return 1;
    const Layer& last = pieces_[0].layers.back();
    auto* low = reinterpret_cast<sycl::half*>(static_cast<std::uint8_t*>(workspace) + pieces_[0].bytes());
    /*
    DPCT1001:28: The statement could not be removed.
    */
    /*
    DPCT1000:29: Error handling if-stmt was detected but could not be rewritten.
    */
    if (dpct::err0 e = run(stream, 0, image, low, workspace); e != 0) return e;
    const int h = pieces_[0].layers.front().ih;
    const int w = pieces_[0].layers.front().iw;
    const dpct::dim3 block(16, 16);
    const dpct::dim3 grid(static_cast<unsigned>((w + 15) / 16), static_cast<unsigned>((h + 15) / 16));
    {
      dpct::has_capability_or_fail(stream->get_device(), {sycl::aspect::fp16});

      stream->submit([&](sycl::handler& cgh) {
        auto last_oh_ct1 = last.oh;
        auto last_ow_ct2 = last.ow;

        cgh.parallel_for(sycl::nd_range<3>(grid * block, block), [=](sycl::nd_item<3> item_ct1) {
          traits_kernel(low, last_oh_ct1, last_ow_ct2, static_cast<sycl::half*>(traits), h, w);
        });
      });
    }
    /*
    DPCT1010:30: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError
    function call was replaced with 0. You need to rewrite this code.
    */
    return 0;
  }
  catch (sycl::exception const& exc) {
    std::cerr << exc.what() << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
    std::exit(1);
  }
  dpct::err0 window(dpct::queue_ptr stream, int k, const void* x, void* y, void* workspace) const override
      try {
    if (k < 0 || k > kernels::kTfixLevels) return 1;
    const auto index = static_cast<std::size_t>(k) + 1;
    if (uses_fused_head(index)) {
      const Layer& first = pieces_[index].layers.front();
      return head_->run(stream, x, y, first.ih, first.iw, pieces_[index].batch);
    }
    return run(stream, index, x, y, workspace);
  }
  catch (sycl::exception const& exc) {
    std::cerr << exc.what() << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
    std::exit(1);
  }
  // La tête fondue (tfix_head.h), si la tête en a la forme ; sinon, elle passe couche par couche.
  void fuse_head(std::unique_ptr<TfixHead> head) { head_ = std::move(head); }

 private:
  // La tête fondue écrit directement dans la sortie, sans les tampons du plan de repli.
  bool uses_fused_head(std::size_t index) const {
    return index == static_cast<std::size_t>(kernels::kTfixLevels) + 1 && head_ != nullptr &&
           index < pieces_.size() && !pieces_[index].layers.empty();
  }

  // Tranche des canaux d'entrée, tuile des canaux de sortie, poids rangés, lancement, K découpé.
  bool build(const RifeNativeConv& conv, Layer& layer, bool last, int batch, std::int64_t& partial,
             std::string& error) {
    const auto sent = [&](dpct::err0 result) { return uploaded(result, error);
    };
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
    rn::Dense dense;
    dense.cout = cout;
    dense.cin = cin;
    dense.w.resize(static_cast<std::size_t>(cout) * 9 * cin);
    for (int n = 0; n < cout; ++n)
      for (int tap = 0; tap < 9; ++tap)
        for (int c = 0; c < cin; ++c)
          dense.w[(static_cast<std::size_t>(n) * 9 + tap) * cin + c] =
              sycl::vec<float, 1>(folded.weight(n, tap, c))
                  .convert<sycl::half, sycl::rounding_mode::rte>()[0];
    const std::vector<std::uint32_t> packed = rn::packed_weights(dense, layer.ct);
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
    layer.launch = sums_ == RifeNativeSums::kF16     ? pick<rn::Acc::kF16>(layer.kind, layer.kc, layer.ct)
                   : sums_ == RifeNativeSums::kMixed ? pick<rn::Acc::kMixed>(layer.kind, layer.kc, layer.ct)
                                                     : pick<rn::Acc::kF32>(layer.kind, layer.kc, layer.ct);
    if (layer.launch == nullptr) {
      error = "aucun noyau pour cette couche";
      return false;
    }
    const int rows = rows_of(layer.kind);
    const int th = rn::kWarps * rows;
    layer.grid =
        dpct::dim3(static_cast<unsigned>((layer.ow + rn::kTW - 1) / rn::kTW),
                   static_cast<unsigned>((layer.oh + th - 1) / th), static_cast<unsigned>(layer.tiles));
    layer.smem = rn::smem_bytes(layer.kc, layer.ct, 3, stride_of(layer.kind), rows);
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
  // vagues), lot compris.
  int choose_tile(const Layer& layer, int cout, int batch) const {
    const int th = rn::kWarps * rows_of(layer.kind);
    const long cells =
        static_cast<long>((layer.ow + rn::kTW - 1) / rn::kTW) * ((layer.oh + th - 1) / th) * batch;
    for (const int ct : {64, 32}) {
      if ((sums_ != RifeNativeSums::kF16 && ct == 64) || cout % ct != 0) continue;
      if (cells * (cout / ct) >= 2L * sms_) return ct;
    }
    return 16;
  }

  dpct::err0 run(dpct::queue_ptr stream, std::size_t index, const void* in, void* out,
                 void* workspace) const {
    if (index >= pieces_.size() || pieces_[index].layers.empty()) return 1;
    const Piece& piece = pieces_[index];
    auto* ws = static_cast<std::uint8_t*>(workspace);
    sycl::half* const buffers[2] = {reinterpret_cast<sycl::half*>(ws),
                                    reinterpret_cast<sycl::half*>(ws + piece.peak)};
    auto* const partial = reinterpret_cast<float*>(ws + 2 * piece.peak);
    const sycl::half* from = static_cast<const sycl::half*>(in);
    for (std::size_t i = 0; i < piece.layers.size(); ++i) {
      const Layer& layer = piece.layers[i];
      const bool last = i + 1 == piece.layers.size();
      sycl::half* to = last ? static_cast<sycl::half*>(out) : buffers[i % 2];
      if (layer.single) {
        constexpr int kPoints = kSingleRow / kSingleLanes;
        const dpct::dim3 block(kSingleRow, kSingleRows);
        const dpct::dim3 grid(static_cast<unsigned>((layer.ow + kPoints - 1) / kPoints),
                              static_cast<unsigned>((layer.oh + kSingleRows - 1) / kSingleRows),
                              static_cast<unsigned>(piece.batch));
        {
          dpct::has_capability_or_fail(stream->get_device(), {sycl::aspect::fp16});

          stream->submit([&](sycl::handler& cgh) {
            /*
            DPCT1101:35: '9 * kSingleCin' expression was replaced with a value. Modify the code to use the
            original expression, provided in comments, if it is correct.
            */
            sycl::local_accessor<float, 1> taps_acc_ct1(sycl::range<1>(288 /*9 * kSingleCin*/), cgh);

            auto layer_w_as_float_ct2 = layer.w.as<float>();
            auto layer_single_bias_ct3 = layer.single_bias;
            auto layer_oh_ct4 = layer.oh;
            auto layer_ow_ct5 = layer.ow;

            cgh.parallel_for(sycl::nd_range<3>(grid * block, block),
                             [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                               single_kernel(from, to, layer_w_as_float_ct2, layer_single_bias_ct3,
                                             layer_oh_ct4, layer_ow_ct5,
                                             taps_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get());
                             });
          });
        }
        from = to;
        continue;
      }
      rn::BatchParams p;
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
      p.w = layer.w.as<sycl::uint4>();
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
      layer.launch(layer.grid, layer.smem, stream, p);
      if (layer.ksplit > 1) launch_reduce(layer.tiles * layer.ct, piece.batch, stream, p);
      from = to;
    }
    /*
    DPCT1010:31: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError
    function call was replaced with 0. You need to rewrite this code.
    */
    return 0;
  }

  RifeNativeSums sums_;
  int sms_ = 1;
  std::vector<Piece> pieces_;
  std::unique_ptr<TfixHead> head_;
};

}  // namespace

std::unique_ptr<TfixNativeNet> TfixNativeNet::create(const std::vector<RifeNativePiece>& pieces, int height,
                                                     int width, RifeNativeSums sums, std::string& error) try {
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
  auto net = std::make_unique<Net>(sums);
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
  }
  // Les poids partent par cudaMemcpy, que les flux non bloquants des voies n'attendent pas.
  /*
  DPCT1000:33: Error handling if-stmt was detected but could not be rewritten.
  */
  if (dpct::err0 e = DPCT_CHECK_ERROR(dpct::get_current_device().queues_wait_and_throw()); e != 0) {
    /*
    DPCT1009:34: SYCL reports errors using exceptions and does not use error codes. Please replace the
    "get_error_string_dummy(...)" with a real error-handling function.
    */
    /*
    DPCT1001:32: The statement could not be removed.
    */
    error = std::string("envoi des poids : ") + dpct::get_error_string_dummy(e);
    return nullptr;
  }
  return net;
}
catch (sycl::exception const& exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

}  // namespace kirari::gpu::cuda
