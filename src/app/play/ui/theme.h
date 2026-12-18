// The interface's palette, drawn from the logo (tools/release/logo/kirari-comete.png): a navy background, a
// single accent, the beam's cyan blue, for what is clicked or chosen; amber for warnings. The halo's red
// stays for the brand (home screen), never on a control, where it would read as an error. The whole screen
// takes its colours from here (four different blues before). The accent can be chosen (General >
// Application); the rest of the palette does not move. Saturated colours and opaque backgrounds: a player is
// watched in the dark, next to a bright image.
#pragma once

#include <cstdint>

#include <imgui.h>

namespace kirari::app::play {
enum class AccentColor : std::uint8_t;  // settings.h
}

namespace kirari::app::play::theme {

// The accent: what is clicked or chosen. active: handle held; deep: background of a selection, white text on
// it.
struct Accent {
  ImVec4 accent;
  ImVec4 active;
  ImVec4 deep;
};

Accent accent_of(AccentColor color);
void set_accent(AccentColor color);  // before apply_theme: ImGui's style takes a copy of it
const ImVec4& accent();
const ImVec4& accent_active();
const ImVec4& accent_deep();

// The backgrounds are opaque and tinted navy, in steps: window, box, control, hover, press. Translucent
// whites laid on the navy greyed it: a white veil, dull colours.
inline constexpr ImVec4 kWindow{0.039F, 0.059F, 0.125F, 1.0F};   // #0A0F20
inline constexpr ImVec4 kPopup{0.055F, 0.078F, 0.165F, 1.0F};    // #0E142A
inline constexpr ImVec4 kSurface{0.071F, 0.102F, 0.200F, 1.0F};  // boxes, category column
inline constexpr ImVec4 kRaised{0.110F, 0.153F, 0.278F, 1.0F};   // champs, boutons, onglets
inline constexpr ImVec4 kRaisedHover{0.153F, 0.208F, 0.376F, 1.0F};
inline constexpr ImVec4 kRaisedActive{0.192F, 0.263F, 0.478F, 1.0F};
inline constexpr ImVec4 kLine{0.173F, 0.227F, 0.388F, 1.0F};  // borders, rules, separators
inline constexpr ImVec4 kText{0.97F, 0.98F, 1.0F, 1.0F};
inline constexpr ImVec4 kTextSecondary{0.72F, 0.77F, 0.88F, 1.0F};  // states and units, under the settings
inline constexpr ImVec4 kTextDisabled{0.50F, 0.55F, 0.66F, 1.0F};
inline constexpr ImVec4 kHeading{0.80F, 0.85F, 0.97F, 1.0F};  // section titles: a title, not a link
inline constexpr ImVec4 kGood{0.30F, 0.88F, 0.48F, 1.0F};     // recommended, everywhere
inline constexpr ImVec4 kBrand{1.0F, 0.23F, 0.23F, 1.0F};     // Kirari red, #FF3B3B: the brand only

// The mix from a to b, t from 0 (a) to 1 (b), opacity included.
constexpr ImVec4 mix(ImVec4 a, ImVec4 b, float t) {
  return {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t, a.w + (b.w - a.w) * t};
}

// The same colour, opacity changed.
constexpr ImVec4 with_alpha(ImVec4 c, float a) {
  return {c.x, c.y, c.z, a};
}

}  // namespace kirari::app::play::theme
