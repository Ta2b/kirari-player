// Couleurs et icônes au trait de la barre de lecture (controls_icons.h).
#include "app/play/ui/controls_icons.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <utility>

#include "app/play/ui/theme.h"

namespace kirari::app::play::icons {
namespace {

ImU32 rgba(float r, float g, float b, float a) {
  return ImGui::ColorConvertFloat4ToU32(ImVec4(r, g, b, std::clamp(a, 0.0F, 1.0F)));
}

ImVec2 at(ImVec2 c, float x, float y) {
  return {c.x + x, c.y + y};
}

// Un triangle plein, lissé quel que soit l'ordre de ses sommets : ImGui pose sa frange d'anticrénelage du
// côté extérieur seulement si le tour est dans le sens des aiguilles d'une montre à l'écran ; dans l'autre
// sens, elle tombe dedans et le bord reste en escalier (le ⏭ retourné, le ▶).
void fill_triangle(const Pen& pen, ImVec2 a, ImVec2 b, ImVec2 c, ImU32 color) {
  const float turn = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
  if (turn < 0.0F) std::swap(b, c);
  pen.list->AddTriangleFilled(a, b, c, color);
}

// Le trait commun : 2 unités de la grille de 24, jamais moins d'un pixel et demi.
float stroke_of(float size) {
  return std::max(1.5F, size * 2.0F / 24.0F);
}

}  // namespace

ImU32 white(float a) {
  return rgba(1.0F, 1.0F, 1.0F, a);
}
ImU32 black(float a) {
  return rgba(0.0F, 0.0F, 0.0F, a);
}
ImU32 accent(float a) {
  const ImVec4& c = theme::accent();
  return rgba(c.x, c.y, c.z, a);
}

// --- La grille commune ---
// Chaque icône se dessine sur une grille de 24 unités centrée sur c (u = size / 24), comme les jeux d'icônes
// courants (Material, Lucide) : toutes tiennent dans le même carré optique de 16 à 18 unités, le trait vaut
// 2 unités, bouts et angles arrondis. Les commandes de lecture (lecture, pause, épisodes) sont pleines, les
// autres au trait ; le volume, les sous-titres, la langue, les réglages et le plein écran partagent ce trait.

void icon_play(const Pen& pen, ImVec2 c, float size) {
  const float u = size / 24.0F;
  // Le centre de gravité d'un triangle est au tiers de sa base : décalé d'une unité, il paraît centré.
  fill_triangle(pen, at(c, -5.0F * u, -7.5F * u), at(c, -5.0F * u, 7.5F * u), at(c, 8.0F * u, 0.0F),
                white(pen.opacity));
}

void icon_pause(const Pen& pen, ImVec2 c, float size) {
  // Deux barres de 4 unités, 4 d'écart, 14 de haut : serrées comme chez Netflix ou YouTube.
  const float u = size / 24.0F;
  const float r = 1.0F * u;
  pen.list->AddRectFilled(at(c, -6.0F * u, -7.0F * u), at(c, -2.0F * u, 7.0F * u), white(pen.opacity), r);
  pen.list->AddRectFilled(at(c, 2.0F * u, -7.0F * u), at(c, 6.0F * u, 7.0F * u), white(pen.opacity), r);
}

void icon_play_pause(const Pen& pen, ImVec2 c, float size, float shape) {
  if (shape <= 0.0F) return icon_play(pen, c, size);
  if (shape >= 1.0F) return icon_pause(pen, c, size);
  const float u = size / 24.0F;
  const auto mix = [&](ImVec2 a, ImVec2 b) {
    return at(c, (a.x + (b.x - a.x) * shape) * u, (a.y + (b.y - a.y) * shape) * u);
  };
  // La lecture : le triangle (−5, ±7,5) → (8, 0), coupé à x = 1,5 ; la pause : les barres de icon_pause.
  constexpr float kCut = 1.5F;
  constexpr float kCutY = 7.5F * (8.0F - kCut) / 13.0F;
  const std::array<ImVec2, 4> left{mix({-5.0F, -7.5F}, {-6.0F, -7.0F}), mix({kCut, -kCutY}, {-2.0F, -7.0F}),
                                   mix({kCut, kCutY}, {-2.0F, 7.0F}), mix({-5.0F, 7.5F}, {-6.0F, 7.0F})};
  const std::array<ImVec2, 4> right{mix({kCut, -kCutY}, {2.0F, -7.0F}), mix({8.0F, 0.0F}, {6.0F, -7.0F}),
                                    mix({8.0F, 0.0F}, {6.0F, 7.0F}), mix({kCut, kCutY}, {2.0F, 7.0F})};
  pen.list->AddConvexPolyFilled(left.data(), 4, white(pen.opacity));
  pen.list->AddConvexPolyFilled(right.data(), 4, white(pen.opacity));
}

void icon_volume(const Pen& pen, ImVec2 c, float size, float volume, bool muted) {
  const float u = size / 24.0F;
  const ImU32 color = white(pen.opacity);
  const float stroke = stroke_of(size);
  // Le haut-parleur : un seul contour fermé, plein, sans détail.
  const std::array<ImVec2, 6> speaker{at(c, -9.0F * u, -3.5F * u), at(c, -5.0F * u, -3.5F * u),
                                      at(c, 0.0F, -8.0F * u),      at(c, 0.0F, 8.0F * u),
                                      at(c, -5.0F * u, 3.5F * u),  at(c, -9.0F * u, 3.5F * u)};
  pen.list->AddConvexPolyFilled(speaker.data(), static_cast<int>(speaker.size()), color);
  if (muted || volume <= 0.0F) {
    pen.list->AddLine(at(c, 3.0F * u, -4.5F * u), at(c, 10.0F * u, 4.5F * u), color, stroke);
    pen.list->AddLine(at(c, 3.0F * u, 4.5F * u), at(c, 10.0F * u, -4.5F * u), color, stroke);
    return;
  }
  constexpr float kArc = 0.8F;  // demi-angle des ondes, en radians
  pen.list->PathArcTo(at(c, 0.5F * u, 0.0F), 4.5F * u, -kArc, kArc, 8);
  pen.list->PathStroke(color, ImDrawFlags_None, stroke);
  if (volume > 0.5F) {
    pen.list->PathArcTo(at(c, 0.5F * u, 0.0F), 8.5F * u, -kArc, kArc, 12);
    pen.list->PathStroke(color, ImDrawFlags_None, stroke);
  }
}

void icon_fullscreen(const Pen& pen, ImVec2 c, float size, bool leave) {
  // Quatre équerres aux bras égaux aux coins d'un cadre de 18 × 15 unités : des bras inégaux (5 et 3,75)
  // faisaient paraître l'icône étirée, comme une image déformée, quel que soit le cadre.
  const float u = size / 24.0F;
  const float hx = 9.0F * u;
  const float hy = 7.5F * u;
  const float arm = 5.0F * u;
  const float stroke = stroke_of(size);
  constexpr std::array<std::array<float, 2>, 4> kCorners{
      {{-1.0F, -1.0F}, {1.0F, -1.0F}, {1.0F, 1.0F}, {-1.0F, 1.0F}}};
  for (const auto& [sx, sy] : kCorners) {
    std::array<ImVec2, 3> points{};
    if (leave) {  // les équerres tournées vers le centre
      const ImVec2 elbow = at(c, sx * (hx - arm), sy * (hy - arm));
      points = {at(elbow, sx * arm, 0.0F), elbow, at(elbow, 0.0F, sy * arm)};
    } else {
      const ImVec2 elbow = at(c, sx * hx, sy * hy);
      points = {at(elbow, 0.0F, -sy * arm), elbow, at(elbow, -sx * arm, 0.0F)};
    }
    pen.list->AddPolyline(points.data(), static_cast<int>(points.size()), white(pen.opacity),
                          ImDrawFlags_None, stroke);
  }
}

void icon_subtitles(const Pen& pen, ImVec2 c, float size, bool on) {
  const float u = size / 24.0F;
  const float stroke = stroke_of(size);
  const ImU32 color = white(pen.opacity * (on ? 1.0F : 0.6F));
  // Un cadre de 20 × 15 unités et deux lignes de texte centrées : plus bas, elles lisaient comme un clavier.
  pen.list->AddRect(at(c, -10.0F * u, -7.5F * u), at(c, 10.0F * u, 7.5F * u), color, 3.0F * u,
                    ImDrawFlags_None, stroke);
  pen.list->AddLine(at(c, -6.0F * u, -1.5F * u), at(c, 1.0F * u, -1.5F * u), color, stroke);
  pen.list->AddLine(at(c, 3.5F * u, -1.5F * u), at(c, 6.0F * u, -1.5F * u), color, stroke);
  pen.list->AddLine(at(c, -6.0F * u, 2.5F * u), at(c, -3.5F * u, 2.5F * u), color, stroke);
  pen.list->AddLine(at(c, -1.0F * u, 2.5F * u), at(c, 6.0F * u, 2.5F * u), color, stroke);
  if (on)  // trait sous l'icône quand une piste est choisie
    pen.list->AddLine(at(c, -6.0F * u, 11.0F * u), at(c, 6.0F * u, 11.0F * u), accent(pen.opacity), stroke);
}

// Un globe (langues de la piste audio) : cercle, méridien et équateur, au trait des autres icônes.
void icon_audio_track(const Pen& pen, ImVec2 c, float size) {
  const float u = size / 24.0F;
  // 10 unités de rayon : un contour fin de 17 unités paraissait plus petit que les autres icônes.
  const float r = 10.0F * u;
  const ImU32 color = white(pen.opacity);
  const float stroke = stroke_of(size);
  pen.list->AddCircle(c, r, color, 32, stroke);
  pen.list->AddLine(at(c, -r, 0.0F), at(c, r, 0.0F), color, stroke);
  pen.list->AddEllipse(c, {r * 0.42F, r}, color, 0.0F, 24, stroke);
}

// Une roue dentée au trait : huit dents trapézoïdales sur un anneau et un moyeu, dans le carré des autres.
void icon_gear(const Pen& pen, ImVec2 c, float size) {
  const float u = size / 24.0F;
  const ImU32 color = white(pen.opacity);
  constexpr int kTeeth = 8;
  constexpr float kPi = std::numbers::pi_v<float>;
  constexpr float kStep = 2.0F * kPi / kTeeth;
  const float inner = 7.0F * u;
  const float outer = 9.5F * u;
  std::array<ImVec2, static_cast<std::size_t>(kTeeth) * 4> outline{};
  for (int i = 0; i < kTeeth; ++i) {
    const float mid = static_cast<float>(i) * kStep;
    // Le pied de la dent un peu plus large que sa tête : le profil d'un engrenage, pas d'une étoile.
    const std::array<std::pair<float, float>, 4> corners{{{inner, mid - kStep * 0.24F},
                                                          {outer, mid - kStep * 0.15F},
                                                          {outer, mid + kStep * 0.15F},
                                                          {inner, mid + kStep * 0.24F}}};
    for (std::size_t k = 0; k < corners.size(); ++k) {
      const auto [r, t] = corners[k];
      outline[static_cast<std::size_t>(i) * 4 + k] = at(c, std::cos(t) * r, std::sin(t) * r);
    }
  }
  pen.list->AddPolyline(outline.data(), static_cast<int>(outline.size()), color, ImDrawFlags_Closed,
                        stroke_of(size));
  pen.list->AddCircle(c, 3.0F * u, color, 20, stroke_of(size));
}

void icon_episode(const Pen& pen, ImVec2 c, float size, int direction) {
  // Le triangle de la lecture, réduit, contre une barre aussi haute que lui (⏮ ⏭) ; l'ensemble est centré.
  const float u = size / 24.0F;
  const float d = direction < 0 ? -1.0F : 1.0F;
  const ImU32 color = white(pen.opacity);
  fill_triangle(pen, at(c, -d * 6.0F * u, -6.5F * u), at(c, -d * 6.0F * u, 6.5F * u),
                at(c, d * 4.0F * u, 0.0F), color);
  const float x0 = d * 4.0F * u;
  const float x1 = d * 7.0F * u;
  pen.list->AddRectFilled(at(c, std::min(x0, x1), -6.5F * u), at(c, std::max(x0, x1), 6.5F * u), color,
                          1.0F * u);
}

void icon_chevron(const Pen& pen, ImVec2 c, float size, int direction) {
  // Un chevron au trait, sa pointe et ses branches centrées sur c.
  const float u = size / 24.0F;
  const float d = direction < 0 ? -1.0F : 1.0F;
  const std::array<ImVec2, 3> points{at(c, -d * 3.0F * u, -6.5F * u), at(c, d * 3.0F * u, 0.0F),
                                     at(c, -d * 3.0F * u, 6.5F * u)};
  pen.list->AddPolyline(points.data(), static_cast<int>(points.size()), white(pen.opacity), ImDrawFlags_None,
                        stroke_of(size) * 1.15F);
}

}  // namespace kirari::app::play::icons
