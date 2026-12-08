// Le backend CUDA chargé par son chemin (dlopen, LoadLibrary), comme le lecteur le charge, et
// l'aller-retour des tenseurs FP16 avec l'hôte : partagés par les tests du backend.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cuda_runtime_api.h>
#include <filesystem>
#include <type_traits>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "gpu/backend.h"
#include "kernels/ref/half.h"

namespace kirari::test {

// Une variable de banc KIRARI_AB_ posée le temps d'un test (le backend la lit à sa création), puis retirée.
struct BenchVariable {
  const char* name;
  BenchVariable(const char* variable, const char* value) : name(variable) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
  }
  BenchVariable(const BenchVariable&) = delete;
  BenchVariable& operator=(const BenchVariable&) = delete;
  ~BenchVariable() {
#ifdef _WIN32
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
  }
};

// Dans backend_fixture.cpp : <windows.h> y reste, ses macros (small, near, far…) hors des tests. path : la
// bibliothèque à charger, le module CUDA par défaut (le module Vulkan pour la parité croisée).
void* open_backend_library(const char* path = KIRARI_BACKEND_CUDA);
void close_backend_library(void* handle);
void* backend_symbol(void* handle, const char* name);

struct Library {
  void* handle = nullptr;
  explicit Library(const char* path = KIRARI_BACKEND_CUDA) : handle(open_backend_library(path)) {}
  Library(const Library&) = delete;
  Library& operator=(const Library&) = delete;
  Library(Library&&) = delete;
  Library& operator=(Library&&) = delete;
  ~Library() { close_backend_library(handle); }
  template <class F>
  F* symbol(const char* name) const {
    return reinterpret_cast<F*>(backend_symbol(handle, name));
  }
};

inline bool has_cuda() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return false;
  // Un test de noyau direct peut initialiser le contexte avant le premier moteur.
  REQUIRE(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync) == cudaSuccess);
  return true;
}

struct Loaded {
  Library library;
  gpu::Backend* backend = nullptr;
  Refusal refusal{};
  std::filesystem::path cache;

  // trials : BackendInit::trials ; dir : le dossier des moteurs et des verdicts (un dossier neuf refait le
  // réglage des noyaux natifs) ; module : la bibliothèque du backend.
  explicit Loaded(std::uint32_t trials = 0,
                  std::filesystem::path dir = std::filesystem::path(KIRARI_TEST_CACHE_DIR),
                  const char* module = KIRARI_BACKEND_CUDA)
      : library(module), cache(std::move(dir)) {
    REQUIRE(library.handle != nullptr);
    std::filesystem::create_directories(cache);
    const gpu::BackendInit init{.cache_dir = cache, .trials = trials, .refusal = &refusal};
    backend = library.symbol<std::remove_pointer_t<gpu::BackendCreateFn>>("kirari_backend_create")(
        gpu::kBackendAbi, &init);
  }
  ~Loaded() {
    if (backend != nullptr) {
      library.symbol<std::remove_pointer_t<gpu::BackendDestroyFn>>("kirari_backend_destroy")(backend);
    }
  }
};

// Plans RGB FP16 du tenseur, relus sur l'hôte.
inline std::vector<float> download(const gpu::Tensor& tensor) {
  std::size_t count = 1;
  for (const auto d : tensor.shape.dims) count *= static_cast<std::size_t>(d);
  std::vector<std::uint16_t> half(count);
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  REQUIRE(cudaMemcpy(half.data(), reinterpret_cast<const void*>(tensor.handle), count * 2,
                     cudaMemcpyDeviceToHost) == cudaSuccess);
  std::vector<float> out(count);
  for (std::size_t i = 0; i < count; ++i) out[i] = kernels::ref::half_to_float(half[i]);
  return out;
}

// Un tenseur FP16 rempli depuis l'hôte, plan après plan. Depuis une mémoire paginable, cudaMemcpy rend la
// main dès la copie vers le tampon de transfert, avant la fin du DMA ; le flux du backend, non bloquant, ne
// l'attend pas : sans la synchronisation, son noyau suivant peut lire l'ancien contenu (cause probable de
// l'écart de 0,06 du warp avec --warp-l2, au premier instant après l'envoi du flot de la paire précédente).
inline void upload(const gpu::Tensor& tensor, const std::vector<float>& values) {
  std::vector<std::uint16_t> half(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) half[i] = kernels::ref::float_to_half(values[i]);
  REQUIRE(cudaMemcpy(reinterpret_cast<void*>(tensor.handle), half.data(), half.size() * 2,
                     cudaMemcpyHostToDevice) == cudaSuccess);
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
}

}  // namespace kirari::test
