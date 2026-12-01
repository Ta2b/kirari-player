// La porte de banc D1 CRD : deux modèles livrés, une forme et une architecture qualifiées.
#pragma once

#include <string>
#include <string_view>

namespace kirari::gpu::cuda::rife_d1_crd {

constexpr bool requested(std::string_view choice, std::string_view manifest_stem, bool motion, int height,
                         int width, int major, int minor, int sms) {
  if (!motion || height != 1088 || width != 1920 || major != 8 || minor != 9 || sms != 60) return false;
  return (choice == "425" && manifest_stem == "rife_v4.25-fusion3-1088x1920-de0fb71ae50fe082-motion") ||
         (choice == "422" && manifest_stem == "rife_v4.22_lite-fusion3-1088x1920-8b30b93ef8ab0b3c-motion");
}

inline std::string verdict_key(const std::string& key, bool on) {
  return on ? key + "|d1-crd16-exp-v1" : key;
}

}  // namespace kirari::gpu::cuda::rife_d1_crd
