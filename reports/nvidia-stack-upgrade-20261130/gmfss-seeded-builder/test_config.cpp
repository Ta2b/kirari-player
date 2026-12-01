#include <iostream>
#include <utility>

#include "prepare/gmfss_fusion_certified.h"

int main() {
  using namespace kirari::prepare;
  TrtexecConfig cache_only;
  cache_only.cache_only = true;
  const auto read = gmfss_certified_config(std::move(cache_only));
  if (!read.cache_only || read.certified_recipe != CertifiedRecipe::GmfssFusion115) {
    std::cerr << "le mode cache seul explicite doit rester absolu\n";
    return 2;
  }
  const auto build = gmfss_certified_config(TrtexecConfig{});
  if (build.cache_only || build.certified_recipe != CertifiedRecipe::GmfssFusion115) {
    std::cerr << "le profil certifie doit laisser le constructeur verifier la semence locale\n";
    return 1;
  }
}
