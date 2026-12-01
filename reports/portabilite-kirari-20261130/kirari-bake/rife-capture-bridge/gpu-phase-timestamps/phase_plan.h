#pragma once

#include <array>
#include <cstdint>
#include <dlfcn.h>

struct KirariNcnnPhaseBoundary {
  const char* name;
  std::uint64_t after_groups;
};

inline constexpr std::uint32_t kKirariNcnnMaxPhases = 20;

// 0 si le plan suivant est armé, -1 si sa forme est invalide.
extern "C" int kirari_ncnn_phase_plan(const void* compute, const KirariNcnnPhaseBoundary* marks,
                                      std::uint32_t count) noexcept;

namespace kirari::bake {

// Les noms restent valides jusqu'à arm(). Le traceur en fait alors une copie.
class NcnnPhasePlan {
 public:
  bool end(const char* name, std::uint64_t cumulative_groups) {
    if (!hook()) return true;
    const auto previous = count_ == 0 ? 0 : marks_[count_ - 1].after_groups;
    if (cumulative_groups == previous) return true;
    if (cumulative_groups < previous || count_ == marks_.size()) return false;
    marks_[count_++] = {name, cumulative_groups};
    return true;
  }

  bool arm(const void* compute) const {
    const auto register_plan = hook();
    return !register_plan || count_ == 0 || register_plan(compute, marks_.data(), count_) == 0;
  }

 private:
  static auto hook() -> decltype(&kirari_ncnn_phase_plan) {
    static const auto fn =
        reinterpret_cast<decltype(&kirari_ncnn_phase_plan)>(dlsym(RTLD_DEFAULT, "kirari_ncnn_phase_plan"));
    return fn;
  }

  std::array<KirariNcnnPhaseBoundary, kKirariNcnnMaxPhases> marks_{};
  std::uint32_t count_ = 0;
};

}  // namespace kirari::bake
