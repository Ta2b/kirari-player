// La tête de confiance de TemporalFix natif fondue (tfix_head.h). Couche par couche, ses deux activations du
// milieu (32 canaux à la moitié du réseau, six appuis) s'écrivaient puis se relisaient : 200 des 390 Mo de la
// fenêtre en demi-taille (/mnt/project-files/chantier-natif/tfix-plafonds.md). Ici, un bloc calcule une tuile
// de 16 × 8 points de sortie : l'entrée, halo de trois points compris, est copiée une fois en mémoire
// partagée ; la première convolution en tire 20 × 12 points, la deuxième 18 × 10 (dans le tampon de
// l'entrée, lue jusqu'au bout avant), la dernière les 16 × 8. Hors de l'image, les activations du milieu
// valent zéro, comme le bord de la convolution suivante.
//
// Les deux premières passent par les tensor cores (mma m16n8k16, sommes f16, mixtes ou f32 comme
// rife_native_kernels.cuh) : un fragment m16 est seize points consécutifs de la sortie, lignes de la tuile
// mises bout à bout ; ldmatrix prend une adresse par ligne, la prise décalant chacune. Les poids sont rangés
// dans l'ordre des fragments B : un uint2 par lane, par prise, demi-K et tuile de huit sorties. La dernière
// (un canal) se fait sur les cœurs CUDA, un fil par point, sommes f32, comme single_kernel.
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#include "gpu/cuda/backend/rife_native_kernels.dp.hpp"
#include "gpu/cuda/backend/tfix_head.h"

namespace kirari::gpu::cuda {
namespace {

namespace rn = rife_native;

constexpr int kC = 32;           // canaux de l'entrée (25 complétés) et du milieu
constexpr int kStride = kC + 8;  // pas d'un point en mémoire partagée : les lignes de ldmatrix sur des
                                 // banques distinctes
constexpr int kTW = 16;
constexpr int kTH = 8;
// Huit warps : deux blocs de 45 Ko par SM sur Ada, seize warps pour couvrir l'attente de ldmatrix et des
// poids (quatre n'en laissaient que huit, et la tête faisait 36 % du temps GPU de la lecture).
constexpr int kWarps = 8;
constexpr int kThreads = 32 * kWarps;
constexpr int kLastLanes = kThreads / (kTW * kTH);  // fils par point de la dernière convolution
static_assert(kLastLanes == 2, "deux fils par point de sortie pour la dernière convolution");
constexpr int kInW = kTW + 6;
constexpr int kInH = kTH + 6;
constexpr int kM1W = kTW + 4;
constexpr int kM1H = kTH + 4;
constexpr int kM2W = kTW + 2;
constexpr int kM2H = kTH + 2;
constexpr int kNt = kC / 8;                   // tuiles n8 d'une couche
constexpr int kFragWords = 9 * 2 * kNt * 32;  // uint2 rangés d'une couche

struct HeadParams {
  const sycl::half* in = nullptr;
  sycl::half* out = nullptr;
  const sycl::uint2* w1 = nullptr;  // [prise][demi-K][tuile n8][lane]
  const sycl::uint2* w2 = nullptr;
  const float* bias1 = nullptr;
  const float* bias2 = nullptr;
  const float* slope1 = nullptr;
  const float* slope2 = nullptr;
  const float* w3 = nullptr;  // [prise][canal]
  float bias3 = 0.F;
  int h = 0, w = 0;
};

__dpct_inline__ sycl::half2 activated(sycl::float2 v, sycl::float2 bias, sycl::float2 slope) {
  // Comme rife_native_kernels.cuh : la somme et le biais arrondis en f16, puis l'activation.
  const sycl::float2 r = sycl::float2(v.x() + bias.x(), v.y() + bias.y())
                             .convert<sycl::half, sycl::rounding_mode::rte>()
                             .template convert<float, sycl::rounding_mode::automatic>();
  return sycl::float2(r.x() < 0.F ? r.x() * slope.x() : r.x(), r.y() < 0.F ? r.y() * slope.y() : r.y())
      .convert<sycl::half, sycl::rounding_mode::rte>();
}

// Une convolution 3 × 3 de 32 vers 32 canaux, activation comprise, de src (IW points de large) vers dst
// (OW × OH) ; (gx0, gy0) : le point de l'image du premier point de dst. Chaque warp prend deux fragments m16
// à la fois.
template <rn::Acc A, int IW, int OW, int OH>
/*
DPCT1110:8: The total declared local variable size in device function conv exceeds 128 bytes and may cause
high register pressure. Consult with your hardware vendor to find the total register size available and adjust
the code, or use smaller sub-group size to avoid high register pressure.
*/
__dpct_inline__ void conv(const sycl::half* src, sycl::half* dst, const sycl::uint2* w, const float* bias,
                          const float* slope, int gx0, int gy0, int h, int width,
                          const sycl::nd_item<3>& item_ct1) {
  constexpr int kM = OW * OH;
  constexpr int kF = (kM + 15) / 16;
  const int lane = static_cast<int>(item_ct1.get_local_id(2)) & 31;
  const int warp = static_cast<int>(item_ct1.get_local_id(2)) >> 5;
  const int g = lane >> 2;
  const int q = lane & 3;
  const std::uint32_t base = rn::smem_u32(src);
  for (int f0 = 2 * warp; f0 < kF; f0 += 2 * kWarps) {
    std::uint32_t row[2];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const int pix = sycl::min((f0 + m) * 16 + (lane & 15), kM - 1);
      row[m] =
          base + static_cast<std::uint32_t>((((pix / OW) * IW + pix % OW) * kStride + (lane >> 4) * 8) * 2);
    }
    rn::Frag<A> acc[2][kNt];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) acc[m][nt].clear();
#pragma unroll 1
    for (int tap = 0; tap < 9; ++tap) {
      const auto shift = static_cast<std::uint32_t>(((tap / 3) * IW + tap % 3) * kStride * 2);
#pragma unroll
      for (int kc = 0; kc < 2; ++kc) {
        sycl::uint2 b[kNt];
#pragma unroll
        /*
        DPCT1098:19: The '*' expression is used instead of the __ldg call. These two expressions do not
        provide the exact same functionality. Check the generated code for potential precision and/or
        performance issues.
        */
        for (int nt = 0; nt < kNt; ++nt) b[nt] = *(w + ((tap * 2 + kc) * kNt + nt) * 32 + lane);
#pragma unroll
        for (int m = 0; m < 2; ++m) {
          std::uint32_t a[4];
          rn::ldmatrix4(a, row[m] + shift + static_cast<std::uint32_t>(kc * 32), item_ct1);
#pragma unroll
          for (int nt = 0; nt < kNt; ++nt) acc[m][nt].mma(a, b[nt].x(), b[nt].y(), item_ct1);
        }
      }
#pragma unroll
      for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) acc[m][nt].promote();
    }
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int pix = (f0 + m) * 16 + g + 8 * hh;
        if (pix >= kM) continue;
        const int gx = gx0 + pix % OW;
        const int gy = gy0 + pix / OW;
        const bool inside = gx >= 0 && gx < width && gy >= 0 && gy < h;
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          const int n = nt * 8 + 2 * q;
          const sycl::half2 v =
              /*
              DPCT1098:20: The '*' expression is used instead of the __ldg call. These two expressions do not
              provide the exact same functionality. Check the generated code for potential precision and/or
              performance issues.
              */
              inside ? activated(acc[m][nt].pair(hh), *(bias + n),
                                 /*
                                 DPCT1098:21: The '*' expression is used instead of the __ldg call. These two
                                 expressions do not provide the exact same functionality. Check the generated
                                 code for potential precision and/or performance issues.
                                 */
                                 *(slope + n))
                     : sycl::float2(0.F).convert<sycl::half, sycl::rounding_mode::rte>();
          *reinterpret_cast<sycl::half2*>(dst + pix * kStride + n) = v;
        }
      }
  }
}

template <rn::Acc A>
/*
DPCT1110:9: The total declared local variable size in device function head_kernel exceeds 128 bytes and may
cause high register pressure. Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
void head_kernel(HeadParams p, const sycl::nd_item<3>& item_ct1, sycl::half* big, sycl::half* mid,
                 float* last) {
    // l'entrée, puis la deuxième activation

  const int tid = static_cast<int>(item_ct1.get_local_id(2));
  const int tx0 = static_cast<int>(item_ct1.get_group(2)) * kTW;
  const int ty0 = static_cast<int>(item_ct1.get_group(1)) * kTH;
  const long plane = static_cast<long>(p.h) * p.w;
  const sycl::half* in = p.in + static_cast<long>(item_ct1.get_group(0)) * plane * kC;
  for (int i = tid; i < 9 * kC; i += kThreads) last[i] = p.w3[i];
  for (int i = tid; i < kInW * kInH * 4; i += kThreads) {
    const int point = i >> 2;
    const int part = i & 3;
    const int gx = tx0 - 3 + point % kInW;
    const int gy = ty0 - 3 + point / kInW;
    const bool ok = gx >= 0 && gx < p.w && gy >= 0 && gy < p.h;
    const sycl::half* from = ok ? in + (static_cast<long>(gy) * p.w + gx) * kC + part * 8 : in;
    rn::cp_async16(rn::smem_u32(big + point * kStride + part * 8), from, ok);
  }
  rn::cp_async_wait_all();
  /*
  DPCT1065:22: Consider replacing sycl::nd_item::barrier() with
  sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access
  to global memory.
  */
  item_ct1.barrier();
  conv<A, kInW, kM1W, kM1H>(big, mid, p.w1, p.bias1, p.slope1, tx0 - 2, ty0 - 2, p.h, p.w, item_ct1);
  /*
  DPCT1065:23: Consider replacing sycl::nd_item::barrier() with
  sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access
  to global memory.
  */
  item_ct1.barrier();
  conv<A, kM1W, kM2W, kM2H>(mid, big, p.w2, p.bias2, p.slope2, tx0 - 1, ty0 - 1, p.h, p.w, item_ct1);
  /*
  DPCT1065:24: Consider replacing sycl::nd_item::barrier() with
  sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access
  to global memory.
  */
  item_ct1.barrier();

  // Deux fils par point, seize canaux chacun ; les deux sommes se rejoignent par échange de chaîne.
  const int point = tid / kLastLanes;
  const int side = tid % kLastLanes;
  const int ox = point % kTW;
  const int oy = point / kTW;
  const int gx = tx0 + ox;
  const int gy = ty0 + oy;
  float sum = 0.F;
#pragma unroll 1
  for (int tap = 0; tap < 9; ++tap) {
    const sycl::half* at = big + ((oy + tap / 3) * kM2W + ox + tap % 3) * kStride + side * 16;
#pragma unroll
    for (int part = 0; part < 2; ++part) {
      const sycl::uint4 v = *reinterpret_cast<const sycl::uint4*>(at + part * 8);
      const auto* pairs = reinterpret_cast<const sycl::half2*>(&v);
      const float* t = last + tap * kC + side * 16 + part * 8;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const sycl::float2 f = pairs[j].template convert<float, sycl::rounding_mode::automatic>();
        sum += f.x() * t[2 * j] + f.y() * t[2 * j + 1];
      }
    }
  }
  sum += dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), sum, 1);
  if (side != 0 || gx >= p.w || gy >= p.h) return;
  const sycl::half2 zero = sycl::float2(0.F).convert<sycl::half, sycl::rounding_mode::rte>();
  sycl::uint4 out;
  auto* pairs = reinterpret_cast<sycl::half2*>(&out);
  pairs[0] =
      sycl::half2(sycl::vec<float, 1>(sum + p.bias3).convert<sycl::half, sycl::rounding_mode::rte>()[0],
                  sycl::vec<float, 1>(0.F).convert<sycl::half, sycl::rounding_mode::rte>()[0]);
  pairs[1] = zero;
  pairs[2] = zero;
  pairs[3] = zero;
  *reinterpret_cast<sycl::uint4*>(
      p.out + (static_cast<long>(item_ct1.get_group(0)) * plane + static_cast<long>(gy) * p.w + gx) * 8) =
      out;
}

// Mémoire d'appareil possédée.
class Buffer {
 public:
  Buffer() = default;
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer() {
    if (ptr_ !=
        nullptr) static_cast<void>(DPCT_CHECK_ERROR(dpct::dpct_free(ptr_, dpct::get_in_order_queue())));
  }
  template <class T>
  bool upload(const std::vector<T>& host, std::string& error) try {
  dpct::device_ext& dev_ct1 = dpct::get_current_device();
  sycl::queue& q_ct1 = dev_ct1.in_order_queue();
    const std::size_t bytes = host.size() * sizeof(T);
    dpct::err0 e = DPCT_CHECK_ERROR(ptr_ = (void*)sycl::malloc_device(bytes, q_ct1));
    /*
    DPCT1001:25: The statement could not be removed.
    */
    /*
    DPCT1000:26: Error handling if-stmt was detected but could not be rewritten.
    */
    if (e != 0) ptr_ = nullptr;
    if (e == 0) e = DPCT_CHECK_ERROR(q_ct1.memcpy(ptr_, host.data(), bytes).wait());
    /*
    DPCT1009:29: SYCL reports errors using exceptions and does not use error codes. Please replace the
    "get_error_string_dummy(...)" with a real error-handling function.
    */
    /*
    DPCT1001:27: The statement could not be removed.
    */
    /*
    DPCT1000:28: Error handling if-stmt was detected but could not be rewritten.
    */
    if (e != 0) error = std::string("tête fondue : envoi des poids : ") + dpct::get_error_string_dummy(e);
    return e == 0;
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

// Le poids (sortie o, prise, canal c) d'une convolution, zéro dans le rembourrage des canaux.
float weight(const RifeNativeConv& conv, int o, int tap, int c) {
  if (o >= conv.cout || c >= conv.cin) return 0.F;
  return conv.weights[(static_cast<std::size_t>(o) * 9 + tap) * static_cast<std::size_t>(conv.cin) + c];
}

std::uint32_t half_pair(float lo, float hi) {
  const sycl::half2 v =
      sycl::half2(sycl::vec<float, 1>(lo).convert<sycl::half, sycl::rounding_mode::rte>()[0],
                  sycl::vec<float, 1>(hi).convert<sycl::half, sycl::rounding_mode::rte>()[0]);
  std::uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));  // GCC 16 refuse le reinterpret_cast (strict-aliasing)
  return bits;
}

// Les fragments B d'une couche de 32 sorties : b0 aux canaux 2q et 2q + 1 du demi-K, b1 huit plus loin, la
// sortie lane / 4 de la tuile.
std::vector<sycl::uint2> packed(const RifeNativeConv& conv) {
  std::vector<sycl::uint2> out(kFragWords);
  for (int tap = 0; tap < 9; ++tap)
    for (int kc = 0; kc < 2; ++kc)
      for (int nt = 0; nt < kNt; ++nt)
        for (int lane = 0; lane < 32; ++lane) {
          const int n = nt * 8 + lane / 4;
          const int k = kc * 16 + (lane % 4) * 2;
          out[static_cast<std::size_t>(((tap * 2 + kc) * kNt + nt) * 32 + lane)] = {
              half_pair(weight(conv, n, tap, k), weight(conv, n, tap, k + 1)),
              half_pair(weight(conv, n, tap, k + 8), weight(conv, n, tap, k + 9))};
        }
  return out;
}

// Une convolution 3 × 3 de pas 1, sans résiduel, de cin canaux (au plus 32) vers cout, activée ou non.
bool shaped(const RifeNativeConv& conv, int cin_min, int cout, bool activation) {
  return !conv.transposed && conv.stride == 1 && conv.scale.empty() && conv.cin >= cin_min &&
         conv.cin <= kC && conv.cout == cout && conv.slope.empty() != activation &&
         (!activation || conv.slope.size() == static_cast<std::size_t>(cout)) &&
         conv.weights.size() == static_cast<std::size_t>(cout) * 9 * static_cast<std::size_t>(conv.cin) &&
         conv.bias.size() == static_cast<std::size_t>(cout);
}

class Head final : public TfixHead {
 public:
  explicit Head(RifeNativeSums sums) : sums_(sums) {}

  bool build(const RifeNativePiece& head, std::string& error) {
    const RifeNativeConv& last_conv = head[2];
    std::vector<float> taps(static_cast<std::size_t>(9) * kC);
    for (int tap = 0; tap < 9; ++tap)
      for (int c = 0; c < kC; ++c)
        taps[static_cast<std::size_t>(tap) * kC + c] = weight(last_conv, 0, tap, c);
    bias3_ = last_conv.bias[0];
    return w1_.upload(packed(head[0]), error) && w2_.upload(packed(head[1]), error) &&
           bias1_.upload(head[0].bias, error) && bias2_.upload(head[1].bias, error) &&
           slope1_.upload(head[0].slope, error) && slope2_.upload(head[1].slope, error) &&
           w3_.upload(taps, error);
  }

  dpct::err0 run(dpct::queue_ptr stream, const void* in, void* out, int h, int w, int batch) const override {
    HeadParams p;
    p.in = static_cast<const sycl::half*>(in);
    p.out = static_cast<sycl::half*>(out);
    p.w1 = w1_.as<sycl::uint2>();
    p.w2 = w2_.as<sycl::uint2>();
    p.bias1 = bias1_.as<float>();
    p.bias2 = bias2_.as<float>();
    p.slope1 = slope1_.as<float>();
    p.slope2 = slope2_.as<float>();
    p.w3 = w3_.as<float>();
    p.bias3 = bias3_;
    p.h = h;
    p.w = w;
    const dpct::dim3 grid(static_cast<unsigned>((w + kTW - 1) / kTW),
                          static_cast<unsigned>((h + kTH - 1) / kTH), static_cast<unsigned>(batch));
    switch (sums_) {
            case RifeNativeSums::kF16: {
                dpct::has_capability_or_fail(stream->get_device(), {sycl::aspect::fp16});

                stream->submit([&](sycl::handler& cgh) {
                    /*
                    DPCT1101:31: 'kInW * kInH * kStride' expression was replaced with a value. Modify the code
                    to use the original expression, provided in comments, if it is correct.
                    */
                    sycl::local_accessor<sycl::half, 1> big_acc_ct1(
                        sycl::range<1>(12320 /*kInW * kInH * kStride*/), cgh);
                    /*
                    DPCT1101:32: 'kM1W * kM1H * kStride' expression was replaced with a value. Modify the code
                    to use the original expression, provided in comments, if it is correct.
                    */
                    sycl::local_accessor<sycl::half, 1> mid_acc_ct1(
                        sycl::range<1>(9600 /*kM1W * kM1H * kStride*/), cgh);
                    /*
                    DPCT1101:33: '9 * kC' expression was replaced with a value. Modify the code to use the
                    original expression, provided in comments, if it is correct.
                    */
                    sycl::local_accessor<float, 1> last_acc_ct1(sycl::range<1>(288 /*9 * kC*/), cgh);

                    cgh.parallel_for(sycl::nd_range<3>(grid * sycl::range<3>(1, 1, kThreads),
                                                       sycl::range<3>(1, 1, kThreads)),
                                     [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                                         head_kernel<rn::Acc::kF16>(
                                             p, item_ct1,
                                             big_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get(),
                                             mid_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get(),
                                             last_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get());
                                     });
                });
            } break;
            case RifeNativeSums::kMixed: {
                dpct::has_capability_or_fail(stream->get_device(), {sycl::aspect::fp16});

                stream->submit([&](sycl::handler& cgh) {
                    /*
                    DPCT1101:34: 'kInW * kInH * kStride' expression was replaced with a value. Modify the code
                    to use the original expression, provided in comments, if it is correct.
                    */
                    sycl::local_accessor<sycl::half, 1> big_acc_ct1(
                        sycl::range<1>(12320 /*kInW * kInH * kStride*/), cgh);
                    /*
                    DPCT1101:35: 'kM1W * kM1H * kStride' expression was replaced with a value. Modify the code
                    to use the original expression, provided in comments, if it is correct.
                    */
                    sycl::local_accessor<sycl::half, 1> mid_acc_ct1(
                        sycl::range<1>(9600 /*kM1W * kM1H * kStride*/), cgh);
                    /*
                    DPCT1101:36: '9 * kC' expression was replaced with a value. Modify the code to use the
                    original expression, provided in comments, if it is correct.
                    */
                    sycl::local_accessor<float, 1> last_acc_ct1(sycl::range<1>(288 /*9 * kC*/), cgh);

                    cgh.parallel_for(sycl::nd_range<3>(grid * sycl::range<3>(1, 1, kThreads),
                                                       sycl::range<3>(1, 1, kThreads)),
                                     [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                                         head_kernel<rn::Acc::kMixed>(
                                             p, item_ct1,
                                             big_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get(),
                                             mid_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get(),
                                             last_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get());
                                     });
                });
            } break;
            case RifeNativeSums::kF32: {
                dpct::has_capability_or_fail(stream->get_device(), {sycl::aspect::fp16});

                stream->submit([&](sycl::handler& cgh) {
                    /*
                    DPCT1101:37: 'kInW * kInH * kStride' expression was replaced with a value. Modify the code
                    to use the original expression, provided in comments, if it is correct.
                    */
                    sycl::local_accessor<sycl::half, 1> big_acc_ct1(
                        sycl::range<1>(12320 /*kInW * kInH * kStride*/), cgh);
                    /*
                    DPCT1101:38: 'kM1W * kM1H * kStride' expression was replaced with a value. Modify the code
                    to use the original expression, provided in comments, if it is correct.
                    */
                    sycl::local_accessor<sycl::half, 1> mid_acc_ct1(
                        sycl::range<1>(9600 /*kM1W * kM1H * kStride*/), cgh);
                    /*
                    DPCT1101:39: '9 * kC' expression was replaced with a value. Modify the code to use the
                    original expression, provided in comments, if it is correct.
                    */
                    sycl::local_accessor<float, 1> last_acc_ct1(sycl::range<1>(288 /*9 * kC*/), cgh);

                    cgh.parallel_for(sycl::nd_range<3>(grid * sycl::range<3>(1, 1, kThreads),
                                                       sycl::range<3>(1, 1, kThreads)),
                                     [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                                         head_kernel<rn::Acc::kF32>(
                                             p, item_ct1,
                                             big_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get(),
                                             mid_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get(),
                                             last_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get());
                                     });
                });
            } break;
    }
    /*
    DPCT1010:30: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError
    function call was replaced with 0. You need to rewrite this code.
    */
    return 0;
  }

 private:
  RifeNativeSums sums_;
  Buffer w1_, w2_, bias1_, bias2_, slope1_, slope2_, w3_;
  float bias3_ = 0.F;
};

}  // namespace

std::unique_ptr<TfixHead> TfixHead::create(const RifeNativePiece& head, RifeNativeSums sums,
                                           std::string& error) {
  if (head.size() != 3 || !shaped(head[0], 17, kC, true) || !shaped(head[1], kC, kC, true) ||
      !shaped(head[2], kC, 1, false)) {
    error = "tête : ni 25 → 32, 32 → 32 activées, ni 32 → 1";
    return nullptr;
  }
  auto out = std::make_unique<Head>(sums);
  if (!out->build(head, error)) return nullptr;
  return out;
}

}  // namespace kirari::gpu::cuda
