// La palette de l'interface, tirée du logo (tools/release/logo/kirari-lumiere.png) : un fond marine, un seul
// accent, le bleu-cyan du faisceau, pour ce qui se clique ou se choisit ; l'ambre pour les avertissements. Le
// rouge du halo reste à la marque (logo, accueil), jamais sur un contrôle, où il se lirait comme une erreur.
// Tout l'écran prend ses couleurs ici (audit UI/UX : quatre bleus différents avant). L'accent se choisit
// (Général > Application, lot 8) ; le reste de la palette ne bouge pas.
#pragma once

#include <cstdint>

#include <imgui.h>

namespace kirari::app::play {
enum class AccentColor : std::uint8_t;  // settings.h
}

namespace kirari::app::play::theme {

// L'accent : ce qui se clique ou se choisit. active : poignée tenue ; deep : fond d'une sélection, texte
// blanc dessus.
struct Accent {
  ImVec4 accent;
  ImVec4 active;
  ImVec4 deep;
};

Accent accent_of(AccentColor color);
void set_accent(AccentColor color);  // avant apply_theme : le style ImGui en prend une copie
const ImVec4& accent();
const ImVec4& accent_active();
const ImVec4& accent_deep();

inline constexpr ImVec4 kWindow{0.06F, 0.075F, 0.13F, 0.97F};  // marine, #0F1322
inline constexpr ImVec4 kPopup{0.08F, 0.095F, 0.15F, 0.97F};
inline constexpr ImVec4 kText{0.95F, 0.96F, 0.98F, 1.0F};
inline constexpr ImVec4 kTextSecondary{0.64F, 0.67F, 0.74F, 1.0F};  // états et unités, sous les réglages
inline constexpr ImVec4 kTextDisabled{0.55F, 0.58F, 0.65F, 1.0F};
inline constexpr ImVec4 kHeading{0.70F, 0.74F, 0.82F, 1.0F};  // titres de section : un titre, pas un lien
inline constexpr ImVec4 kGood{0.45F, 0.82F, 0.52F, 1.0F};     // recommandé, partout
inline constexpr ImVec4 kBrand{1.0F, 0.23F, 0.23F, 1.0F};     // le rouge Kirari, #FF3B3B : la marque seule

// La même couleur, opacité changée.
constexpr ImVec4 with_alpha(ImVec4 c, float a) {
  return {c.x, c.y, c.z, a};
}

}  // namespace kirari::app::play::theme
