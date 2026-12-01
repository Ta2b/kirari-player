#pragma once
// Le noyau de mise en page du SPAN entier en FP8, commun au réseau FP8 (span_fp8_net.cu) et au réseau de
// référence FP16 (span_fp8_ref.cu) : dégroupage 2×2. DepthToSpace est fondu à l'épilogue de to_pixel dans le
// premier (étape 3.4a) et reste un noyau à part dans la seconde. Dans un espace de noms anonyme, pour
// que chaque unité de compilation garde les siens.
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include <cstddef>
#include <utility>

namespace kirari::gpu::cuda {
namespace {

// Mémoire d'appareil possédée.
class Device {
 public:
  Device() = default;
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  Device(Device&& other) noexcept : ptr_(std::exchange(other.ptr_, nullptr)) {}
  Device& operator=(Device&& other) noexcept {
    if (this != &other) {
      reset();
      ptr_ = std::exchange(other.ptr_, nullptr);
    }
    return *this;
  }
  ~Device() { reset(); }
  void reset() {
    if (ptr_ != nullptr) dpct::dpct_free(ptr_, dpct::get_in_order_queue());
    ptr_ = nullptr;
  }
  dpct::err0 reserve(std::size_t bytes) try {
    reset();
    const dpct::err0 error =
        DPCT_CHECK_ERROR(ptr_ = (void*)sycl::malloc_device(bytes, dpct::get_in_order_queue()));
    /*
    DPCT1001:29: The statement could not be removed.
    */
    /*
    DPCT1000:30: Error handling if-stmt was detected but could not be rewritten.
    */
    if (error != 0) ptr_ = nullptr;
    return error;
  }
  catch (sycl::exception const& exc) {
    std::cerr << exc.what() << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
    std::exit(1);
  }
  dpct::err0 upload(const void* host, std::size_t bytes) try {
    const dpct::err0 error = reserve(bytes);
    return error != 0 ? error : DPCT_CHECK_ERROR(dpct::get_in_order_queue().memcpy(ptr_, host, bytes).wait());
  }
  catch (sycl::exception const& exc) {
    std::cerr << exc.what() << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
    std::exit(1);
  }
  template <class T>
  const T* as() const {
    return static_cast<const T*>(ptr_);
  }
  void* get() const { return ptr_; }

 private:
  void* ptr_ = nullptr;
};

// Dégroupage : NCHW FP16 3×H×W -> NHWC 16 canaux à demi-résolution (canal = c·4 + a·2 + b ; 12 à 15 nuls).
void unshuffle_kernel(const sycl::half* in, sycl::half* out, int height, int width) {
  auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  const int w = width / 2;
  const int idx =
      static_cast<int>(item_ct1.get_group(2) * item_ct1.get_local_range(2) + item_ct1.get_local_id(2));
  if (idx >= (height / 2) * w) return;
  const int y = idx / w, x = idx % w;
  sycl::half v[16];
#pragma unroll
  for (int c = 0; c < 3; ++c)
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
      for (int b = 0; b < 2; ++b)
        v[c * 4 + a * 2 + b] =
            in[(static_cast<size_t>(c) * static_cast<size_t>(height) + static_cast<size_t>(2 * y + a)) *
                   static_cast<size_t>(width) +
               static_cast<size_t>(2 * x + b)];
#pragma unroll
  for (int i = 12; i < 16; ++i)
      v[i] = sycl::vec<float, 1>(0.F).convert<sycl::half, sycl::rounding_mode::automatic>()[0];
  sycl::uint4* o = reinterpret_cast<sycl::uint4*>(out + static_cast<size_t>(idx) * 16);
  o[0] = *reinterpret_cast<sycl::uint4*>(&v[0]);
  o[1] = *reinterpret_cast<sycl::uint4*>(&v[8]);
}

}  // namespace
}  // namespace kirari::gpu::cuda
