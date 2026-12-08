// La palette de l'interface, tirée du logo (tools/release/logo/kirari-lumiere.png) : un fond marine, un seul
// accent, le bleu-cyan du faisceau, pour ce qui se clique ou se choisit ; l'ambre pour les avertissements. Le
// rouge du halo reste à la marque (logo, accueil), jamais sur un contrôle, où il se lirait comme une erreur.
// Tout l'écran prend ses couleurs ici (audit UI/UX : quatre bleus différents avant). L'accent se choisit
// (Général > Application) ; le reste de la palette ne bouge pas. Couleurs saturées et fonds opaques : un
// lecteur se regarde dans le noir, à côté d'une image vive.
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

// Les fonds sont opaques et teintés de marine, en paliers : fenêtre, encadré, contrôle, survol, appui. Des
// blancs translucides posés sur le marine le grisaient : un voile blanc, des couleurs ternes.
inline constexpr ImVec4 kWindow{0.039F, 0.059F, 0.125F, 1.0F};   // #0A0F20
inline constexpr ImVec4 kPopup{0.055F, 0.078F, 0.165F, 1.0F};    // #0E142A
inline constexpr ImVec4 kSurface{0.071F, 0.102F, 0.200F, 1.0F};  // encadrés, colonne des catégories
inline constexpr ImVec4 kRaised{0.110F, 0.153F, 0.278F, 1.0F};   // champs, boutons, onglets
inline constexpr ImVec4 kRaisedHover{0.153F, 0.208F, 0.376F, 1.0F};
inline constexpr ImVec4 kRaisedActive{0.192F, 0.263F, 0.478F, 1.0F};
inline constexpr ImVec4 kLine{0.173F, 0.227F, 0.388F, 1.0F};  // bordures, filets, séparateurs
inline constexpr ImVec4 kText{0.97F, 0.98F, 1.0F, 1.0F};
inline constexpr ImVec4 kTextSecondary{0.72F, 0.77F, 0.88F, 1.0F};  // états et unités, sous les réglages
inline constexpr ImVec4 kTextDisabled{0.50F, 0.55F, 0.66F, 1.0F};
inline constexpr ImVec4 kHeading{0.80F, 0.85F, 0.97F, 1.0F};  // titres de section : un titre, pas un lien
inline constexpr ImVec4 kGood{0.30F, 0.88F, 0.48F, 1.0F};     // recommandé, partout
inline constexpr ImVec4 kBrand{1.0F, 0.23F, 0.23F, 1.0F};     // le rouge Kirari, #FF3B3B : la marque seule

// Le mélange de a vers b, t de 0 (a) à 1 (b), opacité comprise.
constexpr ImVec4 mix(ImVec4 a, ImVec4 b, float t) {
  return {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t, a.w + (b.w - a.w) * t};
}

// La même couleur, opacité changée.
constexpr ImVec4 with_alpha(ImVec4 c, float a) {
  return {c.x, c.y, c.z, a};
}

}  // namespace kirari::app::play::theme
