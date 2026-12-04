// Les teintes d'accent de la palette (theme.h) : même clarté que le cyan du logo, pour que le texte blanc
// sur deep et la lisibilité de la barre ne changent pas d'une teinte à l'autre.
#include "app/play/ui/theme.h"

#include "app/play/settings/settings.h"

namespace kirari::app::play::theme {
namespace {

constexpr Accent kCyan{.accent = {0.36F, 0.78F, 1.0F, 1.0F},  // le faisceau du logo, #5CC6FF
                       .active = {0.62F, 0.88F, 1.0F, 1.0F},
                       .deep = {0.16F, 0.36F, 0.56F, 1.0F}};
constexpr Accent kBlue{.accent = {0.45F, 0.62F, 1.0F, 1.0F},  // #739EFF
                       .active = {0.68F, 0.78F, 1.0F, 1.0F},
                       .deep = {0.19F, 0.27F, 0.58F, 1.0F}};
constexpr Accent kViolet{.accent = {0.70F, 0.56F, 1.0F, 1.0F},  // #B38FFF
                         .active = {0.83F, 0.74F, 1.0F, 1.0F},
                         .deep = {0.36F, 0.24F, 0.58F, 1.0F}};
constexpr Accent kSakura{.accent = {1.0F, 0.58F, 0.78F, 1.0F},  // #FF94C7
                         .active = {1.0F, 0.76F, 0.88F, 1.0F},
                         .deep = {0.56F, 0.22F, 0.38F, 1.0F}};

// Le fil de l'interface seul la lit et l'écrit, comme le style d'ImGui.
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
