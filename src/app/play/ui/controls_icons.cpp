// Couleurs et icônes au trait de la barre de lecture (controls_icons.h).
#include "app/play/ui/controls_icons.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <span>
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

// --- Formes arrondies ---
// Toutes les icônes ont des coins arrondis et des bouts de trait ronds, comme les jeux d'icônes courants
// (Material Rounded, Lucide) : des pointes vives juraient avec le reste de l'interface, tout en rondeurs.

ImVec2 toward(ImVec2 from, ImVec2 to, float distance) {
  const float dx = to.x - from.x;
  const float dy = to.y - from.y;
  const float length = std::sqrt(dx * dx + dy * dy);
  if (length <= 0.0F) return from;
  const float t = std::min(distance / length, 0.5F);  // deux arrondis voisins ne se croisent pas
  return {from.x + dx * t, from.y + dy * t};
}

// Le contour fermé de points, chaque coin arrondi sur radius (une courbe de Bézier quadratique posée sur le
// coin), mis dans le chemin de la liste.
void rounded_path(ImDrawList* list, std::span<const ImVec2> points, float radius) {
  const std::size_t n = points.size();
  for (std::size_t i = 0; i < n; ++i) {
    const ImVec2 corner = points[i];
    const ImVec2 before = points[(i + n - 1) % n];
    const ImVec2 after = points[(i + 1) % n];
    list->PathLineTo(toward(corner, before, radius));
    list->PathBezierQuadraticCurveTo(corner, toward(corner, after, radius), 6);
  }
}

// Une forme pleine aux coins arrondis, convexe ou non (le haut-parleur ne l'est pas).
void fill_rounded(const Pen& pen, std::span<const ImVec2> points, float radius, ImU32 color) {
  rounded_path(pen.list, points, radius);
  pen.list->PathFillConcave(color);
}

// Un bout de trait rond : le demi-disque au-delà de end, dans le prolongement de from → end. Posé hors du
// trait, il ne le recouvre pas : pas de tache plus opaque pendant un fondu.
void round_cap(const Pen& pen, ImVec2 from, ImVec2 end, float stroke, ImU32 color) {
  const float angle = std::atan2(end.y - from.y, end.x - from.x);
  constexpr float kQuarter = std::numbers::pi_v<float> / 2.0F;
  pen.list->PathArcTo(end, stroke * 0.5F, angle - kQuarter, angle + kQuarter, 8);
  pen.list->PathFillConvex(color);
}

// Un trait ouvert : coins arrondis sur radius, bouts ronds.
void stroke_rounded(const Pen& pen, std::span<const ImVec2> points, float radius, float stroke, ImU32 color) {
  const std::size_t n = points.size();
  if (n < 2) return;
  pen.list->PathLineTo(points[0]);
  for (std::size_t i = 1; i + 1 < n; ++i) {
    // Sans arrondi (les arcs des ondes du son), le point seul : une courbe de longueur nulle donnait au trait
    // des pointes à chaque sommet, les ondes en dents de scie.
    if (radius <= 0.0F) {
      pen.list->PathLineTo(points[i]);
      continue;
    }
    pen.list->PathLineTo(toward(points[i], points[i - 1], radius));
    pen.list->PathBezierQuadraticCurveTo(points[i], toward(points[i], points[i + 1], radius), 6);
  }
  pen.list->PathLineTo(points[n - 1]);
  pen.list->PathStroke(color, ImDrawFlags_None, stroke);
  round_cap(pen, points[1], points[0], stroke, color);
  round_cap(pen, points[n - 2], points[n - 1], stroke, color);
}

void line_rounded(const Pen& pen, ImVec2 a, ImVec2 b, float stroke, ImU32 color) {
  const std::array<ImVec2, 2> points{a, b};
  stroke_rounded(pen, points, 0.0F, stroke, color);
}

// Un arc au trait, bouts ronds.
void arc_rounded(const Pen& pen, ImVec2 center, float radius, float from, float to, float stroke,
                 ImU32 color) {
  constexpr int kSteps = 12;
  std::array<ImVec2, kSteps + 1> points{};
  for (int i = 0; i <= kSteps; ++i) {
    const float t = from + (to - from) * static_cast<float>(i) / kSteps;
    points[static_cast<std::size_t>(i)] = at(center, std::cos(t) * radius, std::sin(t) * radius);
  }
  stroke_rounded(pen, points, 0.0F, stroke, color);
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
  const std::array<ImVec2, 3> triangle{at(c, -5.0F * u, -7.5F * u), at(c, 8.0F * u, 0.0F),
                                       at(c, -5.0F * u, 7.5F * u)};
  fill_rounded(pen, triangle, 3.0F * u, white(pen.opacity));
}

void icon_pause(const Pen& pen, ImVec2 c, float size) {
  // Deux barres de 4 unités, 4 d'écart, 14 de haut : serrées comme chez Netflix ou YouTube.
  const float u = size / 24.0F;
  const float r = 1.5F * u;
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
  fill_rounded(pen, left, 1.5F * u, white(pen.opacity));
  fill_rounded(pen, right, 1.5F * u, white(pen.opacity));
}

void icon_volume(const Pen& pen, ImVec2 c, float size, float volume, float muted, float reach) {
  const float u = size / 24.0F;
  const ImU32 color = white(pen.opacity);
  const float stroke = stroke_of(size);
  // Le haut-parleur : un seul contour fermé, plein, aux coins arrondis. Il n'est pas convexe (le corps et le
  // pavillon) : AddConvexPolyFilled le remplissait de travers, une encoche au raccord.
  const std::array<ImVec2, 6> speaker{at(c, -9.0F * u, -3.5F * u), at(c, -5.0F * u, -3.5F * u),
                                      at(c, 0.0F, -8.0F * u),      at(c, 0.0F, 8.0F * u),
                                      at(c, -5.0F * u, 3.5F * u),  at(c, -9.0F * u, 3.5F * u)};
  fill_rounded(pen, speaker, 2.0F * u, color);
  // Couper : les ondes se resserrent et s'effacent pendant que la croix se trace depuis son centre.
  const float cross = std::clamp(muted, 0.0F, 1.0F);
  if (cross > 0.01F) {
    const ImVec2 mid = at(c, 8.0F * u, 0.0F);  // cinq unités d'air après le haut-parleur : à quatre, collée
    const float h = 3.0F * u * cross;
    const ImU32 ink = white(pen.opacity * std::min(1.0F, cross * 1.5F));
    line_rounded(pen, at(mid, -h, -h * 7.0F / 6.0F), at(mid, h, h * 7.0F / 6.0F), stroke, ink);
    line_rounded(pen, at(mid, -h, h * 7.0F / 6.0F), at(mid, h, -h * 7.0F / 6.0F), stroke, ink);
  }
  const float waves = 1.0F - cross;
  if (waves < 0.01F || volume <= 0.0F) return;
  constexpr float kArc = 0.8F;  // demi-angle des ondes, en radians
  const ImU32 wave = white(pen.opacity * waves);
  const float shrink = 0.6F + 0.4F * waves;
  arc_rounded(pen, at(c, 0.5F * u, 0.0F), (4.5F + reach * 0.5F) * u * shrink, -kArc, kArc, stroke, wave);
  if (volume > 0.5F)
    arc_rounded(pen, at(c, 0.5F * u, 0.0F), (8.5F + reach) * u * shrink, -kArc, kArc, stroke, wave);
}

void icon_fullscreen(const Pen& pen, ImVec2 c, float size, bool leave, float spread) {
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
    // Le long de la diagonale du coin, dans le sens où pointe l'équerre.
    const float push = (leave ? -spread : spread) * u * 0.75F;
    if (leave) {  // les équerres tournées vers le centre
      const ImVec2 elbow = at(c, sx * (hx - arm + push), sy * (hy - arm + push));
      points = {at(elbow, sx * arm, 0.0F), elbow, at(elbow, 0.0F, sy * arm)};
    } else {
      const ImVec2 elbow = at(c, sx * (hx + push), sy * (hy + push));
      points = {at(elbow, 0.0F, -sy * arm), elbow, at(elbow, -sx * arm, 0.0F)};
    }
    stroke_rounded(pen, points, 2.5F * u, stroke, white(pen.opacity));
  }
}

void icon_subtitles(const Pen& pen, ImVec2 c, float size, bool on) {
  // Tout en pixels entiers : centre, cadre, rangées et tirets. Les tirets sont des pavés pleins aux bords
  // entiers ; tracés en traits à bouts ronds, les plus courts se réduisaient à des points flous, et en 1440p
  // leurs bouts à demi teintés les coupaient en morceaux.
  c = {std::round(c.x), std::round(c.y)};
  const float u = size / 24.0F;
  const float stroke = std::max(2.0F, std::round(stroke_of(size)));
  const ImU32 color = white(pen.opacity);
  const float half_w = std::round(10.0F * u);
  const float half_h = std::round(7.5F * u);
  pen.list->AddRect(at(c, -half_w, -half_h), at(c, half_w, half_h), color, 3.0F * u, ImDrawFlags_None,
                    stroke);
  // Deux rangées de l'épaisseur du trait, séparées d'un trait ; la marge qui reste se partage au-dessus et
  // au-dessous (le pixel de trop va dessous). Sur les côtés, un trait de marge : plus, les mots raccourcis
  // ne se lisaient plus que comme des points.
  const float inner_h = 2.0F * (half_h - stroke);
  const float margin = std::floor((inner_h - 3.0F * stroke) * 0.5F);
  const float top = -half_h + stroke + margin;
  const float bottom = top + 2.0F * stroke;
  const float left = -half_w + 2.0F * stroke;
  const float right = half_w - 2.0F * stroke;
  // Un mot long et un court, échangés d'une rangée à l'autre ; entre eux, un vide d'un trait.
  const float split = std::round((right - left - stroke) * 0.62F);
  const float rounding = stroke * 0.5F;
  const auto dash = [&](float from, float to, float y) {
    pen.list->AddRectFilled(at(c, from, y), at(c, to, y + stroke), color, rounding);
  };
  dash(left, left + split, top);
  dash(left + split + stroke, right, top);
  dash(left, right - split - stroke, bottom);
  dash(right - split, right, bottom);
  if (on)  // trait sous l'icône quand une piste est choisie
    line_rounded(pen, at(c, -6.0F * u, std::round(11.5F * u)), at(c, 6.0F * u, std::round(11.5F * u)), stroke,
                 accent(pen.opacity));
}

// Un globe (langues de la piste audio) : cercle, méridien et équateur, au trait des autres icônes.
void icon_audio_track(const Pen& pen, ImVec2 c, float size, float turn) {
  const float u = size / 24.0F;
  // 10 unités de rayon : un contour fin de 17 unités paraissait plus petit que les autres icônes.
  const float r = 10.0F * u;
  const ImU32 color = white(pen.opacity);
  const float stroke = stroke_of(size);
  pen.list->AddCircle(c, r, color, 32, stroke);
  // L'équateur s'arrête au trait du cercle : ses bouts ronds dépassaient d'un demi-trait de chaque côté.
  const float inside = r - stroke * 0.5F;
  line_rounded(pen, at(c, -inside, 0.0F), at(c, inside, 0.0F), stroke, color);
  // Le méridien d'un globe qui tourne : vu de face à la longitude phi, une ellipse de demi-largeur
  // r × |sin phi| ; 0,42 au repos.
  const float phi = std::asin(0.42F) + turn;
  const float half = r * std::abs(std::sin(phi));
  if (half > stroke * 0.5F) {
    pen.list->AddEllipse(c, {half, r}, color, 0.0F, 24, stroke);
  } else {
    line_rounded(pen, at(c, 0.0F, -inside), at(c, 0.0F, inside), stroke, color);
  }
}

// Une roue dentée au trait : huit dents trapézoïdales sur un anneau et un moyeu, dans le carré des autres.
void icon_gear(const Pen& pen, ImVec2 c, float size, float angle) {
  const float u = size / 24.0F;
  const ImU32 color = white(pen.opacity);
  constexpr int kTeeth = 8;
  constexpr float kPi = std::numbers::pi_v<float>;
  constexpr float kStep = 2.0F * kPi / kTeeth;
  const float inner = 7.0F * u;
  const float outer = 9.5F * u;
  std::array<ImVec2, static_cast<std::size_t>(kTeeth) * 4> outline{};
  for (int i = 0; i < kTeeth; ++i) {
    const float mid = static_cast<float>(i) * kStep + angle;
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
  rounded_path(pen.list, outline, 0.8F * u);
  pen.list->PathStroke(color, ImDrawFlags_Closed, stroke_of(size));
  pen.list->AddCircle(c, 3.0F * u, color, 20, stroke_of(size));
}

void icon_episode(const Pen& pen, ImVec2 c, float size, int direction) {
  // Le triangle de la lecture, réduit, contre une barre aussi haute que lui (⏮ ⏭) ; l'ensemble, de −6 à 7
  // unités, est recentré d'une demi-unité sur c, le centre de son disque de survol.
  const float u = size / 24.0F;
  const float d = direction < 0 ? -1.0F : 1.0F;
  c.x -= d * 0.5F * u;
  const ImU32 color = white(pen.opacity);
  const std::array<ImVec2, 3> triangle{at(c, -d * 6.0F * u, -6.5F * u), at(c, d * 4.0F * u, 0.0F),
                                       at(c, -d * 6.0F * u, 6.5F * u)};
  fill_rounded(pen, triangle, 2.5F * u, color);
  const float x0 = d * 4.0F * u;
  const float x1 = d * 7.0F * u;
  pen.list->AddRectFilled(at(c, std::min(x0, x1), -6.5F * u), at(c, std::max(x0, x1), 6.5F * u), color,
                          1.5F * u);
}

void icon_chevron(const Pen& pen, ImVec2 c, float size, int direction) {
  // Un chevron au trait, centré à l'œil : le triangle de sa pointe et de ses deux bouts a son centre de
  // gravité à une unité vers les bouts ; décalé d'autant vers la pointe, il paraît au milieu de son disque.
  const float u = size / 24.0F;
  const float d = direction < 0 ? -1.0F : 1.0F;
  c.x += d * 1.0F * u;
  const std::array<ImVec2, 3> points{at(c, -d * 3.0F * u, -6.5F * u), at(c, d * 3.0F * u, 0.0F),
                                     at(c, -d * 3.0F * u, 6.5F * u)};
  stroke_rounded(pen, points, 1.5F * u, stroke_of(size) * 1.15F, white(pen.opacity));
}

}  // namespace kirari::app::play::icons
