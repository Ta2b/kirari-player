// Anime4K (anime4k.h, docs/anime4k.md): the mode that suits the working image, and the chosen shaders read by
// libplacebo.
#include "render/anime4k.h"

#include <cstddef>
#include <format>
#include <utility>

#include "render/anime4k_shaders.h"

namespace kirari::render {

std::string_view name(Anime4kMode mode) {
  switch (mode) {
    case Anime4kMode::A:
      return "A";
    case Anime4kMode::B:
      return "B";
    case Anime4kMode::C:
      return "C";
  }
  return "A";
}

std::string_view name(Anime4kSize size) {
  return size == Anime4kSize::Quality ? "VL" : "M";
}

Anime4kMode anime4k_mode(int source_height, int work_height) {
  if (source_height <= 0) return Anime4kMode::A;
  // Downscaled: the ratio says what the downscale left (Anime4K: "1080p->720p downscaled" in B, "1080p->480p
  // downscaled" in C). 1.75 separates 1080 → 720 (1.5) from 1080 → 540 (2).
  if (work_height > 0 && work_height < source_height) {
    const double ratio = static_cast<double>(source_height) / work_height;
    return ratio >= 1.75 ? Anime4kMode::C : Anime4kMode::B;
  }
  if (source_height >= 600 && source_height < 900) return Anime4kMode::B;
  return Anime4kMode::A;
}

std::string anime4k_text(Anime4kChoice choice) {
  const bool vl = choice.size == Anime4kSize::Quality;
  // Clamp_Highlights holds two parts: the local maximum of the image, then the ceiling. Upstream puts the
  // ceiling on PREKERNEL, where libplacebo has the image in linear light, on a sigmoid when it enlarges:
  // against a maximum measured on the encoded image, the ceiling lowered the flat areas or never acted,
  // unless the window was exactly twice the image. At the end of MAIN, nothing of Anime4K remains to come and
  // the image is still encoded.
  const std::string_view clamp = shaders::Anime4K_Clamp_Highlights;
  constexpr std::string_view kStage = "PREKERNEL";
  const std::size_t at = clamp.find("//!DESC Anime4K-v4.0-De-Ring-Clamp");
  std::string ceiling(clamp.substr(at));
  ceiling.replace(ceiling.find(kStage), kStage.size(), "MAIN");
  std::string text(clamp.substr(0, at));
  const auto add = [&text](std::string_view part) { text.append(part).append("\n"); };
  switch (choice.mode) {
    case Anime4kMode::A:
      add(vl ? shaders::Anime4K_Restore_CNN_VL : shaders::Anime4K_Restore_CNN_M);
      add(vl ? shaders::Anime4K_Upscale_CNN_x2_VL : shaders::Anime4K_Upscale_CNN_x2_M);
      break;
    case Anime4kMode::B:
      add(vl ? shaders::Anime4K_Restore_CNN_Soft_VL : shaders::Anime4K_Restore_CNN_Soft_M);
      add(vl ? shaders::Anime4K_Upscale_CNN_x2_VL : shaders::Anime4K_Upscale_CNN_x2_M);
      break;
    case Anime4kMode::C:
      add(vl ? shaders::Anime4K_Upscale_Denoise_CNN_x2_VL : shaders::Anime4K_Upscale_Denoise_CNN_x2_M);
      break;
  }
  add(ceiling);
  return text;
}

std::expected<Anime4k, Refusal> Anime4k::create(pl_gpu gpu, Anime4kChoice choice) {
  const std::string text = anime4k_text(choice);
  const pl_hook* hook = pl_mpv_user_shader_parse(gpu, text.data(), text.size());
  if (hook == nullptr)
    return std::unexpected(Refusal{
        RefusalCode::VendorCallFailed,
        std::format("pl_mpv_user_shader_parse (Anime4K {}, {})", name(choice.mode), name(choice.size))});
  return Anime4k(choice, hook);
}

Anime4k::Anime4k(Anime4k&& other) noexcept
    : choice_(other.choice_), hook_(std::exchange(other.hook_, nullptr)) {}

Anime4k& Anime4k::operator=(Anime4k&& other) noexcept {
  if (this != &other) {
    pl_mpv_user_shader_destroy(&hook_);
    choice_ = other.choice_;
    hook_ = std::exchange(other.hook_, nullptr);
  }
  return *this;
}

Anime4k::~Anime4k() {
  pl_mpv_user_shader_destroy(&hook_);
}

bool is_anime4k_pass(std::string_view description) {
  return description.find("Anime4K-") != std::string_view::npos;
}

}  // namespace kirari::render
