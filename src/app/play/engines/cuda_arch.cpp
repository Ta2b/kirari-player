// L'architecture CUDA d'une carte (« sm89 »), déduite de son nom : dit à l'accueil, sans moteur chargé, si
// le SPAN natif est présumé (nvidia_generations.h).
#include "app/play/engines/cuda_arch.h"

#include <cctype>
#include <string>
#include <string_view>

#include "app/play/engines/nvidia_generations.h"
#include "core/text.h"

namespace kirari::app::play {

namespace {

// Un mot entier : « a100 » n'est pas dans « rtx a1000 » (une RTX Ampere sm86, pas une A100 sm80 : B06-06).
bool contains_word(std::string_view text, std::string_view word) {
  for (std::size_t at = text.find(word); at != std::string_view::npos; at = text.find(word, at + 1)) {
    const bool before = at == 0 || std::isalnum(static_cast<unsigned char>(text[at - 1])) == 0;
    const std::size_t end = at + word.size();
    const bool after = end >= text.size() || std::isalnum(static_cast<unsigned char>(text[end])) == 0;
    if (before && after) return true;
  }
  return false;
}

}  // namespace

std::string cuda_arch_from_name(std::string_view gpu_name) {
  std::string name(gpu_name);
  name = core::ascii_lower(name);
  const auto has = [&](std::string_view part) { return name.find(part) != std::string::npos; };
  const auto has_word = [&](std::string_view word) { return contains_word(name, word); };
  const auto series = [&](char digit) {  // « rtx 4050 » : la série à deux chiffres, ici 40
    const std::size_t at = name.find("rtx ");
    return at != std::string::npos && at + 5 < name.size() && name[at + 4] == digit && name[at + 5] >= '0' &&
           name[at + 5] <= '9';
  };
  if (has("h100") || has("h200")) return "sm90";
  // Deux exceptions à la règle par série (A37-03) : la RTX 2050 portable est une Ampere (GA107), la
  // RTX 3050 A Laptop une Ada (AD106).
  if (has("rtx 2050")) return "sm86";
  if (has("3050 a ")) return "sm89";
  if (has_word("a100")) return "sm80";
  if (has("blackwell")) return "sm120";
  // Les cartes pro : « RTX 5000 Ada Generation » est une Ada, « Quadro RTX 4000 » une Turing (P3.16).
  if (has(" ada")) return "sm89";
  if (has("quadro rtx")) return "sm75";
  if (series('5')) return "sm120";
  if (has("l40") || series('4')) return "sm89";
  if (series('3') || has("rtx a")) return "sm86";
  if (series('2') || has("gtx 16") || has("titan rtx")) return "sm75";
  return {};
}

bool span_native_presumed(std::string_view gpu_name) {
  const auto row = generation_of_arch(cuda_arch_from_name(gpu_name));
  return row && row->span_native;
}

}  // namespace kirari::app::play
