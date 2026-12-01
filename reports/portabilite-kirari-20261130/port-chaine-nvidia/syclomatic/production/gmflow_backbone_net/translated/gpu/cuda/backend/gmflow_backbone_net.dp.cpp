// Le squelette CNN de GMFlow natif (gmflow_backbone_net.h) : chaque opération du plan de
// prepare/gmflow_backbone.h devient un lancement, planifié une fois (noyau, tuile des canaux de sortie,
// grille, poids rangés pour le mma), et chaque tenseur une place dans une zone, par durée de vie : deux
// tenseurs qui vivent ensemble ne se recouvrent pas, deux qui se suivent partagent la mémoire. Les
// statistiques des InstanceNorm (Σx, Σx² par image et par canal, f32) ont chacune leur place, remises à zéro
// au début de chaque passage.
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "gpu/cuda/backend/gmflow_backbone_kernels.dp.hpp"
#include "gpu/cuda/backend/gmflow_backbone_net.h"
#include <cmath>

namespace kirari::gpu::cuda::gmflow_backbone {
namespace {

constexpr int kNormChannels = 8;
constexpr int kNormGroups = 16;

// Un groupe parcourt toujours les mêmes tuiles, puis les groupes sont réunis dans un ordre fixe.
// Les convolutions et les résiduels partagent le même couple de coefficients par image et canal.
void norm_stats_kernel(const float* partial, sycl::float2* stats, int cells, int channels, int first_image,
                       float inv_count, float eps,
                       sycl::float2 sums[16 /*kNormGroups*/][8 /*kNormChannels*/]) {
  auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();

  const int image = first_image + static_cast<int>(item_ct1.get_group(1));
  const int lane = static_cast<int>(item_ct1.get_local_id(2));
  const int group = lane / kNormChannels;
  const int c = static_cast<int>(item_ct1.get_group(2)) * kNormChannels + lane % kNormChannels;
  const float* base = partial + (static_cast<long>(image) * cells * 2L * channels + c);
  float s = 0.F, s2 = 0.F;
  for (int tile = group; tile < cells; tile += kNormGroups) {
    const float* at = base + static_cast<long>(tile) * 2L * channels;
    s += at[0];
    s2 += at[channels];
  }
  sums[group][lane % kNormChannels] = sycl::float2(s, s2);
  item_ct1.barrier(sycl::access::fence_space::local_space);
  if (group == 0) {
#pragma unroll
    for (int g = 1; g < kNormGroups; ++g) {
      const sycl::float2 v = sums[g][lane];
      s += v.x();
      s2 += v.y();
    }
    const float m = s * inv_count;
    const float var = sycl::fmax(s2 * inv_count - m * m, 0.F);
    stats[static_cast<long>(image) * channels + c] = sycl::float2(m, sycl::rsqrt(var + eps));
  }
}

// La fin d'un bloc résiduel : out = relu(skip' + in'), x' = (x - m) · r (puis Relu si demandé) quand x a des
// statistiques, x sinon. Un fil par pixel et huit canaux ; blockIdx.y : l'image.
struct EndParams {
  const sycl::half* in = nullptr;
  const sycl::float2* in_stats = nullptr;  // nul : lu tel quel
  bool in_relu = false;
  const sycl::half* skip = nullptr;
  const sycl::float2* skip_stats = nullptr;
  bool skip_relu = false;
  sycl::half* out = nullptr;
  int channels = 0;  // au plus kMaxChannels, par 8
  long pixels = 0;   // d'une image
  int first_image = 0;
};

/*
DPCT1110:13: The total declared local variable size in device function block_end_kernel exceeds 128 bytes and
may cause high register pressure. Consult with your hardware vendor to find the total register size available
and adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
void block_end_kernel(EndParams p, sycl::float2 coef[2][128 /*kMaxChannels*/]) {
  auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  // (m, r) de in, puis de skip
  const int image = p.first_image + static_cast<int>(item_ct1.get_group(1)), ld = p.channels;
  for (int c = static_cast<int>(item_ct1.get_local_id(2)); c < ld;
       c += static_cast<int>(item_ct1.get_local_range(2))) {
    const sycl::float2 none = sycl::float2(0.F, 1.F);
    /*
    DPCT1098:35: The '*' expression is used instead of the __ldg call. These two expressions do not provide
    the exact same functionality. Check the generated code for potential precision and/or performance issues.
    */
    coef[0][c] = p.in_stats != nullptr ? *(p.in_stats + static_cast<long>(image) * ld + c) : none;
    /*
    DPCT1098:36: The '*' expression is used instead of the __ldg call. These two expressions do not provide
    the exact same functionality. Check the generated code for potential precision and/or performance issues.
    */
    coef[1][c] = p.skip_stats != nullptr ? *(p.skip_stats + static_cast<long>(image) * ld + c) : none;
  }
  /*
  DPCT1065:34: Consider replacing sycl::nd_item::barrier() with
  sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access
  to global memory.
  */
  item_ct1.barrier();
  const int groups = ld / 8;
  const long i =
      static_cast<long>(item_ct1.get_group(2)) * item_ct1.get_local_range(2) + item_ct1.get_local_id(2);
  if (i >= p.pixels * groups) return;
  const long at = static_cast<long>(image) * p.pixels * ld + i * 8;
  const int c0 = static_cast<int>(i % groups) * 8;
  /*
  DPCT1098:37: The '*' expression is used instead of the __ldg call. These two expressions do not provide the
  exact same functionality. Check the generated code for potential precision and/or performance issues.
  */
  const sycl::uint4 a = *(p.in + at);
  /*
  DPCT1098:38: The '*' expression is used instead of the __ldg call. These two expressions do not provide the
  exact same functionality. Check the generated code for potential precision and/or performance issues.
  */
  const sycl::uint4 b = *(p.skip + at);
  const std::uint32_t av[4] = {a.x(), a.y(), a.z(), a.w()}, bv[4] = {b.x(), b.y(), b.z(), b.w()};
  std::uint32_t w[4];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    sycl::half2 ha, hb;
    *reinterpret_cast<std::uint32_t*>(&ha) = av[j / 2];
    *reinterpret_cast<std::uint32_t*>(&hb) = bv[j / 2];
    const float x = sycl::vec<sycl::half, 1>((j & 1) != 0 ? ha[1] : ha[0])
                        .convert<float, sycl::rounding_mode::automatic>()[0];
    const float y = sycl::vec<sycl::half, 1>((j & 1) != 0 ? hb[1] : hb[0])
                        .convert<float, sycl::rounding_mode::automatic>()[0];
    const sycl::float2 ca = coef[0][c0 + j], cb = coef[1][c0 + j];
    float xa = (x - ca.x()) * ca.y(), yb = (y - cb.x()) * cb.y();
    if (p.in_relu) xa = sycl::fmax(xa, 0.F);
    if (p.skip_relu) yb = sycl::fmax(yb, 0.F);
    // TensorRT matérialise en Half les sorties InorRelu et Inor avant le résiduel AddRelu.
    if (p.in_stats != nullptr) xa =
        sycl::vec<sycl::half, 1>(sycl::vec<float, 1>(xa).convert<sycl::half, sycl::rounding_mode::rte>()[0])
            .convert<float, sycl::rounding_mode::automatic>()[0];
    if (p.skip_stats != nullptr) yb =
        sycl::vec<sycl::half, 1>(sycl::vec<float, 1>(yb).convert<sycl::half, sycl::rounding_mode::rte>()[0])
            .convert<float, sycl::rounding_mode::automatic>()[0];
    const sycl::half h =
        sycl::vec<float, 1>(sycl::fmax(xa + yb, 0.F)).convert<sycl::half, sycl::rounding_mode::rte>()[0];
    if ((j & 1) == 0) {
      w[j / 2] = sycl::bit_cast<unsigned short, sycl::half>(h);
    } else {
      w[j / 2] |= static_cast<std::uint32_t>(sycl::bit_cast<unsigned short, sycl::half>(h)) << 16U;
    }
  }
  *reinterpret_cast<sycl::uint4*>(p.out + at) = sycl::uint4(w[0], w[1], w[2], w[3]);
}

}  // namespace
}  // namespace kirari::gpu::cuda::gmflow_backbone

namespace kirari::gpu::cuda {
namespace {

namespace gb = gmflow_backbone;
using prepare::GmflowBackbone;
using prepare::GmflowConv;
using prepare::GmflowOp;
using prepare::GmflowOpKind;

static_assert(gb::kStemK == prepare::kGmflowStemK && gb::kMaxChannels == prepare::kGmflowMaxChannels);
static_assert(prepare::kGmflowStemTaps <= gb::kStemK);

constexpr int kImages = 2;
constexpr int kStatsCoefficients = kImages * gb::kMaxChannels;  // la place d'une InstanceNorm
constexpr int kSmemLimit = 48 * 1024;

// Les deux branches trident du modèle lisent les mêmes poids 3×3, à des pas de 1 et 2.
// Le pas de 2 sélectionne donc les centres de coordonnées paires de la convolution au quart.
bool same_trident(const GmflowBackbone& b) {
  if (b.ops.size() < 2) return false;
  const GmflowOp& a = b.ops[b.ops.size() - 2];
  const GmflowOp& c = b.ops.back();
  return a.kind == GmflowOpKind::kConv && c.kind == GmflowOpKind::kConv && a.out == b.quarter &&
         c.out == b.eighth && a.stride == 1 && c.stride == 2 && a.conv == c.conv &&
         b.convs[static_cast<std::size_t>(a.conv)].kernel == 3 && a.in.tensor == c.in.tensor &&
         a.in.stats == c.in.stats && a.in.relu == c.in.relu && a.stats < 0 && c.stats < 0;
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
  dpct::err0 allocate(std::size_t bytes) try {
    const dpct::err0 error = DPCT_CHECK_ERROR(
        ptr_ = (void*)sycl::malloc_device(std::max<std::size_t>(bytes, 256), dpct::get_in_order_queue()));
    /*
    DPCT1001:39: The statement could not be removed.
    */
    /*
    DPCT1000:40: Error handling if-stmt was detected but could not be rewritten.
    */
    if (error != 0) ptr_ = nullptr;
    return error;
  }
  catch (sycl::exception const& exc) {
    std::cerr << exc.what() << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
    std::exit(1);
  }
  dpct::err0 upload(const void* host, std::size_t bytes) try {
    /*
    DPCT1001:41: The statement could not be removed.
    */
    /*
    DPCT1000:42: Error handling if-stmt was detected but could not be rewritten.
    */
    if (const dpct::err0 error = allocate(bytes); error != 0) return error;
    return DPCT_CHECK_ERROR(dpct::get_in_order_queue().memcpy(ptr_, host, bytes).wait());
  }
  catch (sycl::exception const& exc) {
    std::cerr << exc.what() << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
    std::exit(1);
  }
  template <class T>
  T* as() const {
    return static_cast<T*>(ptr_);
  }

 private:
  void* ptr_ = nullptr;
};

// Poids FP16 [n][taps][cin] dans l'ordre des fragments B de mma m16n8k16, celui que lit rn::accumulate (le
// même que rn::packed_weights) : pas k (prise, tranche de 16 entrées), paire de tuiles n8, lane ; b0 =
// entrées 2t et 2t + 1 de la sortie 8·tuile + g, b1 = entrées 2t + 8 et 2t + 9.
void pack(const std::vector<sycl::half>& w, int ct, int taps, int cin, std::vector<std::uint32_t>& out) {
  const int kcs = cin / 16, nps = ct / 16;
  const auto bits = [&](int n, int tap, int c) -> std::uint32_t {
    return sycl::bit_cast<unsigned short, sycl::half>(
        w[(static_cast<std::size_t>(n) * taps + tap) * cin + c]);
  };
  for (int ks = 0; ks < taps * kcs; ++ks) {
    const int tap = ks / kcs, kc = ks % kcs;
    for (int np = 0; np < nps; ++np)
      for (int lane = 0; lane < 32; ++lane) {
        const int g = lane >> 2, t = lane & 3, k0 = kc * 16 + 2 * t;
        for (int j = 0; j < 2; ++j) {
          const int n = (2 * np + j) * 8 + g;
          out.push_back(bits(n, tap, k0) | (bits(n, tap, k0 + 1) << 16U));
          out.push_back(bits(n, tap, k0 + 8) | (bits(n, tap, k0 + 9) << 16U));
        }
      }
  }
}

using Launch = void (*)(dpct::dim3 grid, int smem, dpct::queue_ptr stream, const gb::Params& p);

template <int Kc, int CT, int KH, int S, int Rows, gb::In I>
void launch_conv(dpct::dim3 grid, int smem, dpct::queue_ptr stream, const gb::Params& p) {
  dpct::has_capability_or_fail(stream->get_device(), {sycl::aspect::fp16});

  stream->submit([&](sycl::handler& cgh) {
    sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(sycl::range<1>(static_cast<std::size_t>(smem)), cgh);

    cgh.parallel_for(
        sycl::nd_range<3>(grid * sycl::range<3>(1, 1, gb::kThreads), sycl::range<3>(1, 1, gb::kThreads)),
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
          gb::conv_kernel<Kc, CT, KH, S, Rows, I, gb::Acc::kF32>(
              p, dpct_local_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get());
        });
  });
}
template <int CT>
void launch_stem(dpct::dim3 grid, int smem, dpct::queue_ptr stream, const gb::Params& p) {
  dpct::has_capability_or_fail(stream->get_device(), {sycl::aspect::fp16});

  stream->submit([&](sycl::handler& cgh) {
    sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(sycl::range<1>(static_cast<std::size_t>(smem)), cgh);

    cgh.parallel_for(
        sycl::nd_range<3>(grid * sycl::range<3>(1, 1, gb::kThreads), sycl::range<3>(1, 1, gb::kThreads)),
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
          gb::stem_kernel<CT, gb::Acc::kF32>(
              p, dpct_local_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get());
        });
  });
}

// Ce qui choisit le noyau d'une convolution : noyau, pas, tranche des canaux d'entrée, lecture normalisée.
struct Shape {
  int kernel = 3;
  int stride = 1;
  int kc = 32;
  bool norm = false;
};

template <int Kc, int KH, int S, int Rows, gb::In I>
Launch by_tile(int ct) {
  if (ct == 16) return launch_conv<Kc, 16, KH, S, Rows, I>;
  if (ct == 32) return launch_conv<Kc, 32, KH, S, Rows, I>;
  return nullptr;
}

Launch pick(const Shape& s, int ct) {
  using gb::In;
  if (s.kernel == 7) return ct == 64 ? launch_stem<64> : ct == 32 ? launch_stem<32> : nullptr;
  if (s.kernel == 3 && s.stride == 1) {
    if (s.kc == 64)
      return s.norm ? by_tile<64, 3, 1, 2, In::kNorm>(ct) : by_tile<64, 3, 1, 2, In::kPlain>(ct);
    return s.norm ? by_tile<32, 3, 1, 2, In::kNorm>(ct) : by_tile<32, 3, 1, 2, In::kPlain>(ct);
  }
  if (s.norm) return nullptr;
  if (s.kernel == 3) return s.kc == 32 ? by_tile<32, 3, 2, 1, In::kPlain>(ct) : nullptr;
  if (s.kernel != 1) return nullptr;
  if (s.stride == 1)
    return s.kc == 64 ? by_tile<64, 1, 1, 2, In::kPlain>(ct) : by_tile<32, 1, 1, 2, In::kPlain>(ct);
  return s.kc == 64 ? by_tile<64, 1, 2, 2, In::kPlain>(ct) : by_tile<32, 1, 2, 2, In::kPlain>(ct);
}

int rows_of(const Shape& s) {
  if (s.kernel == 7) return gb::kStemRows;
  return s.kernel == 3 && s.stride == 2 ? 1 : 2;
}

// La mémoire partagée d'un bloc : la tuile d'entrée, ou la sortie et la réduction des statistiques.
int smem_of(const Shape& s, int ct) {
  const int th = gb::kWarps * rows_of(s);
  const int out = th * gb::kTW * (ct + 8) * 2 + gb::kReduceBytes;
  if (s.kernel == 7)
    return std::max(gb::kThreads * gb::kStemLds * 2 + 3 * gb::kStemPatchRows * gb::kStemPatchCols * 2, out);
  const int gs = s.kernel == 1 ? 1 : s.stride;
  const int in = ((th - 1) * gs + s.kernel) * ((gb::kTW - 1) * gs + s.kernel) * (s.kc + 8) * 2;
  return std::max(in, out);
}

// Un tenseur placé : sa taille, sa place dans la zone, sa vie (opérations de la première écriture et de la
// dernière lecture), et s'il est donné au lancement (les images, les deux sorties).
struct Placed {
  int height = 0;
  int width = 0;
  int channels = 0;
  std::int64_t bytes = 0;
  std::int64_t offset = 0;
  int first = 0;
  int last = -1;
  bool external = false;
};

struct Layer {
  bool end = false;
  bool decimate = false;
  Launch launch = nullptr;
  gb::Params p;
  gb::EndParams e;
  sycl::float2* out_stats = nullptr;
  float inv_pixels = 0.F;
  float epsilon = 0.F;
  int from = -1, skip = -1, to = -1;
  Buffer w, bias;
  dpct::dim3 grid;
  int smem = 0;
};

class Net final : public GmflowBackboneNet {
 public:
  Net(int height, int width) try : height_(height), width_(width) {
    int device = 0;
    if (DPCT_CHECK_ERROR(device = dpct::get_current_device_id()) == 0)
      static_cast<void>(DPCT_CHECK_ERROR(sms_ = dpct::get_device(device).get_max_compute_units()));
    sms_ = std::max(sms_, 1);
  }
  catch (sycl::exception const& exc) {
    std::cerr << exc.what() << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
    std::exit(1);
  }

  bool plan(const GmflowBackbone& b, std::string& error) try {
    if (!place(b, error)) return false;
    // Les couches gardent les adresses des statistiques dans leurs paramètres.
    if (!sent(stats_.allocate(static_cast<std::size_t>(stats_bytes_)), error)) return false;
    layers_ = std::vector<Layer>(b.ops.size());
    const bool shared = same_trident(b);
    for (std::size_t i = 0; i < b.ops.size(); ++i) {
      if (shared && i + 1 == b.ops.size()) {
        const Placed& o = tensors_[static_cast<std::size_t>(b.eighth)];
        const Placed& q = tensors_[static_cast<std::size_t>(b.quarter)];
        if (o.width * 2 == q.width && o.height * 2 == q.height && o.channels > 0 &&
            o.channels == q.channels && o.channels % 8 == 0) {
          layers_[i].decimate = true;
          continue;
        }
      }
      const bool ok = b.ops[i].kind == GmflowOpKind::kConv ? build_conv(b, b.ops[i], layers_[i], error)
                                                           : build_end(b.ops[i], layers_[i], error);
      if (!ok) {
        error = "opération " + std::to_string(i) + " : " + error;
        return false;
      }
    }
    if (!sent(partial_stats_.allocate(static_cast<std::size_t>(partial_stats_bytes_)), error)) return false;
    return sent(zone_.allocate(static_cast<std::size_t>(zone_bytes_)), error);
  }
  catch (sycl::exception const& exc) {
    std::cerr << exc.what() << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
    std::exit(1);
  }

  std::int64_t workspace_bytes() const override { return zone_bytes_ + stats_bytes_ + partial_stats_bytes_; }

  dpct::err0 run(dpct::queue_ptr stream, const void* images, GmflowFeatures& out,
                 bool reuse_left) const override {
    if (images == nullptr || out.quarter == nullptr || out.eighth == nullptr || out.quarter == out.eighth)
      return 1;
    const bool decimate = !layers_.empty() && layers_.back().decimate;
    const bool reuse = reuse_left && decimate;
    const unsigned batch = reuse ? 1U : kImages;
    // Le transformeur a seulement lu le quart, mais a ajouté la position au huitième sur place.
    const bool swapped = reuse && !out.quarter_swapped;
    for (const Layer& layer : layers_) {
      if (layer.decimate) continue;
      if (layer.end) {
        gb::EndParams e = layer.e;
        e.in = address(layer.from, images, out);
        e.skip = address(layer.skip, images, out);
        e.out = address(layer.to, images, out);
        e.first_image = reuse ? 1 : 0;
        {
          dpct::has_capability_or_fail(stream->get_device(), {sycl::aspect::fp16});

          stream->submit([&](sycl::handler& cgh) {
            /*
            DPCT1101:46: 'kMaxChannels' expression was replaced with a value. Modify the code to use the
            original expression, provided in comments, if it is correct.
            */
            sycl::local_accessor<sycl::float2[2][128 /*kMaxChannels*/], 0> coef_acc_ct1(cgh);

            cgh.parallel_for(
                sycl::nd_range<3>(sycl::range<3>(1, batch, layer.grid.x) * sycl::range<3>(1, 1, 256),
                                  sycl::range<3>(1, 1, 256)),
                [=](sycl::nd_item<3> item_ct1) {
                  gmflow_backbone::block_end_kernel(e, coef_acc_ct1);
                });
          });
        }
      } else {
        gb::Params p = layer.p;
        p.in = address(layer.from, images, out);
        p.out = address(layer.to, images, out);
        p.first_image = reuse ? 1 : 0;
        p.swap_output_images = swapped && layer.to == quarter_;
        p.partial_stats = layer.out_stats != nullptr ? partial_stats_.as<float>() : nullptr;
        layer.launch(dpct::dim3(layer.grid.x, layer.grid.y, batch * static_cast<unsigned>(p.tiles)),
                     layer.smem, stream, p);
        if (p.partial_stats != nullptr) {
          const auto cells = static_cast<int>(layer.grid.x * layer.grid.y);
          const dpct::dim3 blocks(static_cast<unsigned>(p.out_ld / gb::kNormChannels), batch);
          stream->submit([&](sycl::handler& cgh) {
            /*
            DPCT1101:47: 'kNormGroups' expression was replaced with a value. Modify the code to use the
            original expression, provided in comments, if it is correct.
            */
            /*
            DPCT1101:48: 'kNormChannels' expression was replaced with a value. Modify the code to use the
            original expression, provided in comments, if it is correct.
            */
            sycl::local_accessor<sycl::float2[16 /*kNormGroups*/][8 /*kNormChannels*/], 0> sums_acc_ct1(cgh);

            auto layer_out_stats_ct1 = layer.out_stats;
            auto layer_inv_pixels_ct5 = layer.inv_pixels;
            auto layer_epsilon_ct6 = layer.epsilon;

            cgh.parallel_for(
                sycl::nd_range<3>(blocks * sycl::range<3>(1, 1, gb::kNormChannels * gb::kNormGroups),
                                  sycl::range<3>(1, 1, gb::kNormChannels * gb::kNormGroups)),
                [=](sycl::nd_item<3> item_ct1) {
                  gmflow_backbone::norm_stats_kernel(p.partial_stats, layer_out_stats_ct1, cells, p.out_ld,
                                                     p.first_image, layer_inv_pixels_ct5, layer_epsilon_ct6,
                                                     sums_acc_ct1);
                });
          });
        }
      }
    }
    out.quarter_swapped = swapped;
    out.eighth_from_quarter = decimate;
    /*
    DPCT1010:43: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError
    function call was replaced with 0. You need to rewrite this code.
    */
    return 0;
  }

 private:
  static bool sent(dpct::err0 result, std::string& error) {
    if (result == 0) return true;
    /*
    DPCT1010:44: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError
    function call was replaced with 0. You need to rewrite this code.
    */
    static_cast<void>(0);
    /*
    DPCT1009:45: SYCL reports errors using exceptions and does not use error codes. Please replace the
    "get_error_string_dummy(...)" with a real error-handling function.
    */
    error = std::string("mémoire du squelette de GMFlow : ") + dpct::get_error_string_dummy(result);
    return false;
  }

  sycl::half* address(int id, const void* images, const GmflowFeatures& out) const {
    if (id == image_) return static_cast<sycl::half*>(const_cast<void*>(images));
    if (id == quarter_) return static_cast<sycl::half*>(out.quarter);
    if (id == eighth_) return static_cast<sycl::half*>(out.eighth);
    const Placed& t = tensors_[static_cast<std::size_t>(id)];
    return reinterpret_cast<sycl::half*>(zone_.as<std::uint8_t>() + t.offset);
  }

  sycl::float2* stats_at(int id) const {
    return id < 0 ? nullptr : stats_.as<sycl::float2>() + std::int64_t{id} * kStatsCoefficients;
  }

  bool valid(const GmflowBackbone& b, const GmflowOp& op) const {
    const auto count = static_cast<int>(b.tensors.size());
    const auto in_range = [&](int id) { return id >= 0 && id < count; };
    const bool end = op.kind == GmflowOpKind::kBlockEnd;
    return in_range(op.in.tensor) && in_range(op.out) && (!end || in_range(op.skip.tensor)) &&
           (end || (op.conv >= 0 && op.conv < static_cast<int>(b.convs.size()))) && op.in.stats < b.stats &&
           op.skip.stats < b.stats && op.stats < b.stats;
  }

  // Les tailles, la vie et la place de chaque tenseur : les plus grands d'abord, chacun au plus bas de la
  // zone sans recouvrir un tenseur déjà placé qui vit en même temps.
  bool place(const GmflowBackbone& b, std::string& error) {
    image_ = b.image;
    quarter_ = b.quarter;
    eighth_ = b.eighth;
    tensors_.assign(b.tensors.size(), Placed{});
    for (std::size_t i = 0; i < b.tensors.size(); ++i) {
      Placed& t = tensors_[i];
      t.height = height_ >> b.tensors[i].level;
      t.width = width_ >> b.tensors[i].level;
      t.channels = b.tensors[i].channels;
      t.bytes = align256(std::int64_t{kImages} * t.height * t.width * t.channels * 2);
      t.first = static_cast<int>(b.ops.size());
      t.external = static_cast<int>(i) == b.image || static_cast<int>(i) == b.quarter ||
                   static_cast<int>(i) == b.eighth;
    }
    for (std::size_t s = 0; s < b.ops.size(); ++s) {
      const GmflowOp& op = b.ops[s];
      if (!valid(b, op)) {
        error = "plan : opération " + std::to_string(s) + " hors des tenseurs";
        return false;
      }
      const auto now = static_cast<int>(s);
      tensors_[static_cast<std::size_t>(op.out)].first =
          std::min(tensors_[static_cast<std::size_t>(op.out)].first, now);
      tensors_[static_cast<std::size_t>(op.in.tensor)].last = now;
      if (op.kind == GmflowOpKind::kBlockEnd) tensors_[static_cast<std::size_t>(op.skip.tensor)].last = now;
    }
    for (Placed& t : tensors_) t.last = std::max(t.last, t.first);
    std::vector<std::size_t> order;
    for (std::size_t i = 0; i < tensors_.size(); ++i) {
      if (!tensors_[i].external) order.push_back(i);
    }
    std::ranges::stable_sort(
        order, [&](std::size_t a, std::size_t c) { return tensors_[a].bytes > tensors_[c].bytes; });
    std::vector<std::size_t> placed;
    for (const std::size_t i : order) {
      Placed& t = tensors_[i];
      std::vector<std::pair<std::int64_t, std::int64_t>> taken;
      for (const std::size_t j : placed) {
        const Placed& u = tensors_[j];
        if (u.first <= t.last && t.first <= u.last) taken.emplace_back(u.offset, u.offset + u.bytes);
      }
      std::ranges::sort(taken);
      std::int64_t offset = 0;
      for (const auto& [begin, end] : taken) {
        if (offset + t.bytes <= begin) break;
        offset = std::max(offset, end);
      }
      t.offset = offset;
      zone_bytes_ = std::max(zone_bytes_, offset + t.bytes);
      placed.push_back(i);
    }
    stats_bytes_ = align256(std::int64_t{std::max(b.stats, 1)} * kStatsCoefficients * sizeof(sycl::float2));
    return true;
  }

  // La tuile des canaux de sortie : la plus large qui laisse deux vagues de blocs sur la carte.
  int choose_tile(const Shape& s, int cout, long cells) const {
    const int widest = s.kernel == 7 ? 64 : 32;
    for (int ct = widest; ct >= 32; ct /= 2) {
      if (cout % ct == 0 && cells * (cout / ct) >= 2L * sms_) return ct;
    }
    return s.kernel == 7 ? 32 : 16;
  }

  // Les poids d'une convolution, tuile après tuile : [ct][prises][cin] FP16, rangés pour le mma. La 7 × 7 :
  // [ct][160], k = prise · 3 + plan, ce que le dépliage de stem_kernel met en face.
  static void weights(const GmflowConv& c, int ct, std::vector<std::uint32_t>& packed) {
    const bool stem = c.kernel == 7;
    const int taps = stem ? 1 : c.kernel * c.kernel;
    const int k = stem ? gb::kStemK : c.cin;
    const int real = stem ? prepare::kGmflowStemTaps : c.cin;
    for (int tile = 0; tile < c.cout / ct; ++tile) {
      std::vector<sycl::half> w(static_cast<std::size_t>(ct) * taps * k,
                                sycl::vec<float, 1>(0.F).convert<sycl::half, sycl::rounding_mode::rte>()[0]);
      for (int n = 0; n < ct; ++n)
        for (int t = 0; t < taps; ++t)
          for (int i = 0; i < real; ++i) {
            const std::size_t from = (static_cast<std::size_t>(tile * ct + n) * taps + t) * real + i;
            w[(static_cast<std::size_t>(n) * taps + t) * k + i] =
                sycl::vec<float, 1>(c.weights[from]).convert<sycl::half, sycl::rounding_mode::rte>()[0];
          }
      pack(w, ct, taps, k, packed);
    }
  }

  bool build_conv(const GmflowBackbone& b, const GmflowOp& op, Layer& layer, std::string& error) try {
    const GmflowConv& c = b.convs[static_cast<std::size_t>(op.conv)];
    const Placed& in = tensors_[static_cast<std::size_t>(op.in.tensor)];
    const Placed& out = tensors_[static_cast<std::size_t>(op.out)];
    // Le halo du pas 2 porte la tuile d'entrée 3 × 3 au-delà de 48 Kio avec Kc=64.
    const bool strided = c.kernel == 3 && op.stride == 2;
    const Shape shape{.kernel = c.kernel,
                      .stride = op.stride,
                      .kc = !strided && c.cin % 64 == 0 ? 64 : 32,
                      .norm = op.in.stats >= 0};
    const int th = gb::kWarps * rows_of(shape);
    const long cells =
        static_cast<long>((out.width + gb::kTW - 1) / gb::kTW) * ((out.height + th - 1) / th) * kImages;
    const int ct = choose_tile(shape, c.cout, cells);
    layer.launch =
        c.cout % ct == 0 && c.cout <= gb::kMaxChannels && c.cout == out.channels ? pick(shape, ct) : nullptr;
    layer.smem = smem_of(shape, ct);
    const bool stem = c.kernel == 7;
    if (layer.launch == nullptr || layer.smem > kSmemLimit ||
        (stem ? op.in.tensor != image_ : c.cin != in.channels) || out.height * op.stride != in.height ||
        out.width * op.stride != in.width) {
      error = "aucun noyau pour cette convolution";
      return false;
    }
    std::vector<std::uint32_t> packed;
    weights(c, ct, packed);
    if (!sent(layer.w.upload(packed.data(), packed.size() * sizeof(std::uint32_t)), error) ||
        !sent(layer.bias.upload(c.bias.data(), c.bias.size() * sizeof(float)), error))
      return false;
    layer.from = op.in.tensor;
    layer.to = op.out;
    gb::Params& p = layer.p;
    p.in_ld = stem ? 3 : in.channels;
    p.ih = in.height;
    p.iw = in.width;
    p.in_stats = stats_at(op.in.stats);
    p.out_ld = out.channels;
    p.oh = out.height;
    p.ow = out.width;
    p.w = layer.w.as<const sycl::uint4>();
    p.bias = layer.bias.as<const float>();
    p.cin = stem ? gb::kStemK : c.cin;
    p.tiles = c.cout / ct;
    if (stem) {
      p.normalize_image = b.stem_input == prepare::GmflowStemInput::kNormalizeF16;
      for (int i = 0; i < 3; ++i) {
        p.pad[i] = b.stem_input == prepare::GmflowStemInput::kAlreadyNormalized
                       ? 0.F
                       : b.pad[static_cast<std::size_t>(i)];
        p.deviation[i] = b.deviation[static_cast<std::size_t>(i)];
      }
    }
    layer.grid = dpct::dim3(static_cast<unsigned>((out.width + gb::kTW - 1) / gb::kTW),
                            static_cast<unsigned>((out.height + th - 1) / th),
                            static_cast<unsigned>(kImages * p.tiles));
    layer.out_stats = stats_at(op.stats);
    if (layer.out_stats != nullptr) {
      layer.inv_pixels = 1.F / static_cast<float>(static_cast<long>(out.height) * out.width);
      layer.epsilon = b.epsilon;
      const auto cells = std::int64_t{layer.grid.x} * layer.grid.y;
      const auto bytes = kImages * cells * p.out_ld * 2 * static_cast<std::int64_t>(sizeof(float));
      partial_stats_bytes_ = std::max(partial_stats_bytes_, bytes);
    }
    return true;
  }
  catch (sycl::exception const& exc) {
    std::cerr << exc.what() << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
    std::exit(1);
  }

  bool build_end(const GmflowOp& op, Layer& layer, std::string& error) {
    const Placed& in = tensors_[static_cast<std::size_t>(op.in.tensor)];
    const Placed& skip = tensors_[static_cast<std::size_t>(op.skip.tensor)];
    const Placed& out = tensors_[static_cast<std::size_t>(op.out)];
    if (in.channels != out.channels || skip.channels != out.channels || in.height != out.height ||
        skip.height != out.height || out.channels % 8 != 0 || out.channels > gb::kMaxChannels) {
      error = "fin de bloc : formes";
      return false;
    }
    layer.end = true;
    layer.from = op.in.tensor;
    layer.skip = op.skip.tensor;
    layer.to = op.out;
    gb::EndParams& e = layer.e;
    e.in_stats = stats_at(op.in.stats);
    e.in_relu = op.in.relu;
    e.skip_stats = stats_at(op.skip.stats);
    e.skip_relu = op.skip.relu;
    e.channels = out.channels;
    e.pixels = static_cast<long>(out.height) * out.width;
    const long threads = e.pixels * (out.channels / 8);
    layer.grid = dpct::dim3(static_cast<unsigned>((threads + 255) / 256), kImages);
    return true;
  }

  int height_;
  int width_;
  int sms_ = 1;
  int image_ = -1, quarter_ = -1, eighth_ = -1;
  std::vector<Placed> tensors_;
  std::vector<Layer> layers_;
  std::int64_t zone_bytes_ = 0;
  std::int64_t stats_bytes_ = 0;
  std::int64_t partial_stats_bytes_ = 0;
  Buffer zone_;
  Buffer stats_;
  Buffer partial_stats_;
};

}  // namespace

std::unique_ptr<GmflowBackboneNet> GmflowBackboneNet::create(const prepare::GmflowBackbone& backbone,
                                                             int height, int width, std::string& error) {
  if (height < 32 || width < 32 || height % 32 != 0 || width % 32 != 0) {
    error = "taille des images de GMFlow : des multiples de 32 attendus";
    return nullptr;
  }
  auto net = std::make_unique<Net>(height, width);
  if (!net->plan(backbone, error)) return nullptr;
  return net;
}

}  // namespace kirari::gpu::cuda
