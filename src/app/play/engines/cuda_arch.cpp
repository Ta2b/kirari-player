// A card's CUDA architecture ("sm89"), deduced from its name: tells the home screen, without a loaded engine,
// whether the native SPAN is presumed (nvidia_generations.h).
#include "app/play/engines/cuda_arch.h"

#include <cctype>
#include <string>
#include <string_view>

#include "app/play/engines/nvidia_generations.h"
#include "core/text.h"

namespace kirari::app::play {

namespace {

// A whole word: "a100" is not in "rtx a1000" (an Ampere RTX sm86, not an A100 sm80).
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
  const auto series = [&](char digit) {  // "rtx 4050": the two-digit series, here 40
    const std::size_t at = name.find("rtx ");
    return at != std::string::npos && at + 5 < name.size() && name[at + 4] == digit && name[at + 5] >= '0' &&
           name[at + 5] <= '9';
  };
  if (has("h100") || has("h200")) return "sm90";
  // Two exceptions to the per-series rule: the RTX 2050 laptop is an Ampere (GA107), the RTX 3050 A Laptop an
  // Ada (AD106).
  if (has("rtx 2050")) return "sm86";
  if (has("3050 a ")) return "sm89";
  if (has_word("a100")) return "sm80";
  if (has("blackwell")) return "sm120";
  // The pro cards: "RTX 5000 Ada Generation" is an Ada, "Quadro RTX 4000" a Turing.
  if (has(" ada")) return "sm89";
  if (has("quadro rtx") || has("tesla t4")) return "sm75";
  if (series('5')) return "sm120";
  if (has("l40") || series('4')) return "sm89";
  if (series('3') || has("rtx a")) return "sm86";
  if (series('2') || has("gtx 16") || has("titan rtx")) return "sm75";
  return {};
}

bool span_native_presumed(std::string_view gpu_name) {
  const std::string arch = cuda_arch_from_name(gpu_name);
  // A Turing without Tensor cores (GTX 16, MX, T400 to T2000) is refused by the CUDA backend
  // (gpu/nvidia/card_rules.h): only an RTX or a Tesla T4 has them.
  const std::string name = core::ascii_lower(std::string(gpu_name));
  if (arch == "sm75" && name.find("rtx") == std::string::npos && name.find("tesla t4") == std::string::npos)
    return false;
  const auto row = generation_of_arch(arch);
  return row && row->span_native;
}

}  // namespace kirari::app::play
