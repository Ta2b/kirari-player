// La mémoire et les événements d'appareil possédés, et le banc qui règle la forme d'une convolution native
// au chargement (kernels/conv/bench.cu), communs aux réseaux natifs. Lu par nvcc seulement (C++20).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <utility>

#include "gpu/nvidia/kernels/conv/sums.h"

namespace kirari::gpu::cuda::conv_native {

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

// Le banc du réglage, sur la voie stream : une entrée de valeurs variées entre -1 et 1 (un défaut de
// rangement ne passe pas inaperçu, comme il passerait sur une entrée uniforme) et une sortie à la taille de
// la plus grande couche vue, la sortie de la forme de référence, les sommes partielles. Il règle les couches
// de RIFE, DistilDRBA, TemporalFix et GMFSS : une forme lui est un lancement (Shot).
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
    ConvSums sums = ConvSums::kF16;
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

 private:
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

}  // namespace kirari::gpu::cuda::conv_native
