// The palette's accent hues (theme.h): saturated, of similar lightness, so that white text on deep (contrast
// of at least 6:1) and the bar's readability do not change from one hue to another.
#include "app/play/ui/theme.h"

#include "app/play/settings/settings.h"

namespace kirari::app::play::theme {
namespace {

constexpr Accent kCyan{.accent = {0.15F, 0.72F, 1.0F, 1.0F},  // the logo's beam, saturated: #26B8FF
                       .active = {0.50F, 0.84F, 1.0F, 1.0F},
                       .deep = {0.04F, 0.37F, 0.66F, 1.0F}};
constexpr Accent kBlue{.accent = {0.30F, 0.49F, 1.0F, 1.0F},  // #4D7DFF
                       .active = {0.58F, 0.70F, 1.0F, 1.0F},
                       .deep = {0.14F, 0.25F, 0.72F, 1.0F}};
constexpr Accent kViolet{.accent = {0.63F, 0.44F, 1.0F, 1.0F},  // #A070FF
                         .active = {0.78F, 0.66F, 1.0F, 1.0F},
                         .deep = {0.35F, 0.18F, 0.75F, 1.0F}};
constexpr Accent kSakura{.accent = {1.0F, 0.44F, 0.69F, 1.0F},  // #FF70B0
                         .active = {1.0F, 0.68F, 0.84F, 1.0F},
                         .deep = {0.69F, 0.14F, 0.42F, 1.0F}};

// Only the interface thread reads and writes it, like ImGui's style.
Accent& current_accent() {
  static Accent accent = kCyan;
  return accent;
}

}  // namespace

Accent accent_of(AccentColor color) {
  switch (color) {
    case AccentColor::Cyan:
      return kCyan;
    case AccentColor::Blue:
      return kBlue;
    case AccentColor::Violet:
      return kViolet;
    case AccentColor::Sakura:
      return kSakura;
  }
  return kCyan;
}

void set_accent(AccentColor color) {
  current_accent() = accent_of(color);
}
const ImVec4& accent() {
  return current_accent().accent;
}
const ImVec4& accent_active() {
  return current_accent().active;
}
const ImVec4& accent_deep() {
  return current_accent().deep;
}

}  // namespace kirari::app::play::theme
