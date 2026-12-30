// Colours and line icons of the playback bar (controls_icons.h).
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

// --- Rounded shapes ---
// All icons have rounded corners and round line ends, like the common icon sets (Material Rounded, Lucide):
// sharp points clashed with the rest of the interface, all in curves.

ImVec2 toward(ImVec2 from, ImVec2 to, float distance) {
  const float dx = to.x - from.x;
  const float dy = to.y - from.y;
  const float length = std::sqrt(dx * dx + dy * dy);
  if (length <= 0.0F) return from;
  const float t = std::min(distance / length, 0.5F);  // two neighbouring roundings do not cross
  return {from.x + dx * t, from.y + dy * t};
}

// The closed outline of points, each corner rounded over radius (a quadratic Bézier curve placed on the
// corner), put into the list's path.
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

// A filled shape with rounded corners, convex or not (the speaker is not).
void fill_rounded(const Pen& pen, std::span<const ImVec2> points, float radius, ImU32 color) {
  rounded_path(pen.list, points, radius);
  pen.list->PathFillConcave(color);
}

// A convex one, points clockwise or not: ImGui softens the edge on the side the winding tells, a shape
// mirrored by its direction had its soft edge inside; and the concave fill leaves a notch on a tip.
void fill_convex(const Pen& pen, std::span<const ImVec2> points, float radius, ImU32 color) {
  rounded_path(pen.list, points, radius);
  ImVector<ImVec2>& path = pen.list->_Path;
  float turn = 0.0F;
  for (int i = 0; i < path.Size; ++i) {
    const ImVec2 a = path[i];
    const ImVec2 b = path[(i + 1) % path.Size];
    turn += a.x * b.y - b.x * a.y;
  }
  if (turn < 0.0F) std::reverse(path.begin(), path.end());
  pen.list->PathFillConvex(color);
}

// A round line end: the half-disc beyond end, in the continuation of from → end. Placed outside the line, it
// does not cover it: no more opaque spot during a fade.
void round_cap(const Pen& pen, ImVec2 from, ImVec2 end, float stroke, ImU32 color) {
  const float angle = std::atan2(end.y - from.y, end.x - from.x);
  constexpr float kQuarter = std::numbers::pi_v<float> / 2.0F;
  pen.list->PathArcTo(end, stroke * 0.5F, angle - kQuarter, angle + kQuarter, 8);
  pen.list->PathFillConvex(color);
}

// An open line: corners rounded over radius, round ends.
void stroke_rounded(const Pen& pen, std::span<const ImVec2> points, float radius, float stroke, ImU32 color) {
  const std::size_t n = points.size();
  if (n < 2) return;
  pen.list->PathLineTo(points[0]);
  for (std::size_t i = 1; i + 1 < n; ++i) {
    // Without rounding (the arcs of the sound waves), the point alone: a zero-length curve gave the line
    // points at each vertex, the waves like a saw blade.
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

// A line arc, round ends.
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

// The common line: 2 units of the 24 grid, never less than one and a half pixels.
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

// --- The common grid ---
// Each icon is drawn on a 24-unit grid centred on c (u = size / 24), like the common icon sets (Material,
// Lucide): all fit in the same optical square of 16 to 18 units, the line is 2 units, ends and corners
// rounded. The playback controls (play, pause, episodes) are filled, the others outlined; volume, subtitles,
// language, settings and full screen share this line.

void icon_play(const Pen& pen, ImVec2 c, float size) {
  const float u = size / 24.0F;
  // A triangle's centre of gravity is at a third of its base: shifted by one unit, it looks centred.
  const std::array<ImVec2, 3> triangle{at(c, -5.0F * u, -7.5F * u), at(c, 8.0F * u, 0.0F),
                                       at(c, -5.0F * u, 7.5F * u)};
  fill_convex(pen, triangle, 3.0F * u, white(pen.opacity));
}

void icon_pause(const Pen& pen, ImVec2 c, float size) {
  // Two bars of 4 units, 4 apart, 14 high: tight like at Netflix or YouTube.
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
  // Play: the triangle (−5, ±7.5) → (8, 0), cut at x = 1.5; pause: icon_pause's bars.
  constexpr float kCut = 1.5F;
  constexpr float kCutY = 7.5F * (8.0F - kCut) / 13.0F;
  const std::array<ImVec2, 4> left{mix({-5.0F, -7.5F}, {-6.0F, -7.0F}), mix({kCut, -kCutY}, {-2.0F, -7.0F}),
                                   mix({kCut, kCutY}, {-2.0F, 7.0F}), mix({-5.0F, 7.5F}, {-6.0F, 7.0F})};
  const std::array<ImVec2, 4> right{mix({kCut, -kCutY}, {2.0F, -7.0F}), mix({8.0F, 0.0F}, {6.0F, -7.0F}),
                                    mix({8.0F, 0.0F}, {6.0F, 7.0F}), mix({kCut, kCutY}, {2.0F, 7.0F})};
  fill_convex(pen, left, 1.5F * u, white(pen.opacity));
  fill_convex(pen, right, 1.5F * u, white(pen.opacity));
}

void icon_volume(const Pen& pen, ImVec2 c, float size, float volume, float muted, float reach) {
  const float u = size / 24.0F;
  const ImU32 color = white(pen.opacity);
  const float stroke = stroke_of(size);
  // The speaker: a single closed outline, filled, with rounded corners. It is not convex (the body and the
  // horn): AddConvexPolyFilled filled it wrongly, a notch at the joint.
  const std::array<ImVec2, 6> speaker{at(c, -9.0F * u, -3.5F * u), at(c, -5.0F * u, -3.5F * u),
                                      at(c, 0.0F, -8.0F * u),      at(c, 0.0F, 8.0F * u),
                                      at(c, -5.0F * u, 3.5F * u),  at(c, -9.0F * u, 3.5F * u)};
  fill_rounded(pen, speaker, 2.0F * u, color);
  // Mute: the waves close in and fade out while the cross is drawn from its centre.
  const float cross = std::clamp(muted, 0.0F, 1.0F);
  if (cross > 0.01F) {
    const ImVec2 mid = at(c, 8.0F * u, 0.0F);  // five units of air after the speaker: at four, stuck to it
    const float h = 3.0F * u * cross;
    const ImU32 ink = white(pen.opacity * std::min(1.0F, cross * 1.5F));
    line_rounded(pen, at(mid, -h, -h * 7.0F / 6.0F), at(mid, h, h * 7.0F / 6.0F), stroke, ink);
    line_rounded(pen, at(mid, -h, h * 7.0F / 6.0F), at(mid, h, -h * 7.0F / 6.0F), stroke, ink);
  }
  const float waves = 1.0F - cross;
  if (waves < 0.01F || volume <= 0.0F) return;
  constexpr float kArc = 0.8F;  // half-angle of the waves, in radians
  const ImU32 wave = white(pen.opacity * waves);
  const float shrink = 0.6F + 0.4F * waves;
  arc_rounded(pen, at(c, 0.5F * u, 0.0F), (4.5F + reach * 0.5F) * u * shrink, -kArc, kArc, stroke, wave);
  if (volume > 0.5F)
    arc_rounded(pen, at(c, 0.5F * u, 0.0F), (8.5F + reach) * u * shrink, -kArc, kArc, stroke, wave);
}

void icon_fullscreen(const Pen& pen, ImVec2 c, float size, bool leave, float spread) {
  // Four corners with equal arms at the corners of an 18 × 15 unit frame: unequal arms (5 and 3.75) made the
  // icon look stretched, like a distorted image, whatever the frame.
  const float u = size / 24.0F;
  const float hx = 9.0F * u;
  const float hy = 7.5F * u;
  const float arm = 5.0F * u;
  const float stroke = stroke_of(size);
  constexpr std::array<std::array<float, 2>, 4> kCorners{
      {{-1.0F, -1.0F}, {1.0F, -1.0F}, {1.0F, 1.0F}, {-1.0F, 1.0F}}};
  for (const auto& [sx, sy] : kCorners) {
    std::array<ImVec2, 3> points{};
    // Along the corner's diagonal, in the direction the corner points.
    const float push = (leave ? -spread : spread) * u * 0.75F;
    if (leave) {  // the corners turned towards the centre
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
  // Everything in whole pixels: centre, frame, rows and dashes. The dashes are filled blocks with whole
  // edges; drawn as lines with round ends, the shortest were reduced to blurry dots, and at 1440p their
  // half-tinted ends cut them into pieces.
  c = {std::round(c.x), std::round(c.y)};
  const float u = size / 24.0F;
  const float stroke = std::max(2.0F, std::round(stroke_of(size)));
  const ImU32 color = white(pen.opacity);
  const float half_w = std::round(10.0F * u);
  const float half_h = std::round(7.5F * u);
  pen.list->AddRect(at(c, -half_w, -half_h), at(c, half_w, half_h), color, 3.0F * u, ImDrawFlags_None,
                    stroke);
  // Two rows of the line's thickness, separated by one line; the remaining margin is shared above and below
  // (the extra pixel goes below). On the sides, one line of margin: more, and the shortened words only read
  // as dots.
  const float inner_h = 2.0F * (half_h - stroke);
  const float margin = std::floor((inner_h - 3.0F * stroke) * 0.5F);
  const float top = -half_h + stroke + margin;
  const float bottom = top + 2.0F * stroke;
  const float left = -half_w + 2.0F * stroke;
  const float right = half_w - 2.0F * stroke;
  // A long word and a short one, swapped from one row to the other; between them, a gap of one line.
  const float split = std::round((right - left - stroke) * 0.62F);
  const float rounding = stroke * 0.5F;
  const auto dash = [&](float from, float to, float y) {
    pen.list->AddRectFilled(at(c, from, y), at(c, to, y + stroke), color, rounding);
  };
  dash(left, left + split, top);
  dash(left + split + stroke, right, top);
  dash(left, right - split - stroke, bottom);
  dash(right - split, right, bottom);
  if (on)  // line under the icon when a track is chosen
    line_rounded(pen, at(c, -6.0F * u, std::round(11.5F * u)), at(c, 6.0F * u, std::round(11.5F * u)), stroke,
                 accent(pen.opacity));
}

// A globe (languages of the audio track): circle, meridian and equator, with the other icons' line.
void icon_audio_track(const Pen& pen, ImVec2 c, float size, float turn) {
  const float u = size / 24.0F;
  // 10 units of radius: a thin outline of 17 units looked smaller than the other icons.
  const float r = 10.0F * u;
  const ImU32 color = white(pen.opacity);
  const float stroke = stroke_of(size);
  pen.list->AddCircle(c, r, color, 32, stroke);
  // The equator stops at the circle's line: its round ends went half a line past it on each side.
  const float inside = r - stroke * 0.5F;
  line_rounded(pen, at(c, -inside, 0.0F), at(c, inside, 0.0F), stroke, color);
  // The meridian of a turning globe: seen from the front at longitude phi, an ellipse of half-width r × |sin
  // phi|; 0.42 at rest.
  const float phi = std::asin(0.42F) + turn;
  const float half = r * std::abs(std::sin(phi));
  if (half > stroke * 0.5F) {
    pen.list->AddEllipse(c, {half, r}, color, 0.0F, 24, stroke);
  } else {
    line_rounded(pen, at(c, 0.0F, -inside), at(c, 0.0F, inside), stroke, color);
  }
}

// A line cogwheel: eight trapezoidal teeth on a ring and a hub, in the others' square.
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
    // The tooth's foot a little wider than its head: the profile of a gear, not of a star.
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
  // The play triangle, reduced, against a bar as tall as itself (⏮ ⏭); the whole, from −6 to 7 units, is
  // recentred by half a unit on c, the centre of its hover disc.
  const float u = size / 24.0F;
  const float d = direction < 0 ? -1.0F : 1.0F;
  c.x -= d * 0.5F * u;
  const ImU32 color = white(pen.opacity);
  const std::array<ImVec2, 3> triangle{at(c, -d * 6.0F * u, -6.5F * u), at(c, d * 4.0F * u, 0.0F),
                                       at(c, -d * 6.0F * u, 6.5F * u)};
  fill_convex(pen, triangle, 2.5F * u, color);
  const float x0 = d * 4.0F * u;
  const float x1 = d * 7.0F * u;
  pen.list->AddRectFilled(at(c, std::min(x0, x1), -6.5F * u), at(c, std::max(x0, x1), 6.5F * u), color,
                          1.5F * u);
}

void icon_chevron(const Pen& pen, ImVec2 c, float size, int direction) {
  // A line chevron, centred by eye: the triangle of its tip and its two ends has its centre of gravity one
  // unit towards the ends; shifted by as much towards the tip, it looks centred in its disc.
  const float u = size / 24.0F;
  const float d = direction < 0 ? -1.0F : 1.0F;
  c.x += d * 1.0F * u;
  const std::array<ImVec2, 3> points{at(c, -d * 3.0F * u, -6.5F * u), at(c, d * 3.0F * u, 0.0F),
                                     at(c, -d * 3.0F * u, 6.5F * u)};
  stroke_rounded(pen, points, 1.5F * u, stroke_of(size) * 1.15F, white(pen.opacity));
}

}  // namespace kirari::app::play::icons
