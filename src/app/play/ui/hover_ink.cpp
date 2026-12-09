// Le survol qui s'étale (hover_ink.h).
#include "app/play/ui/hover_ink.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

#include <imgui.h>
#include <imgui_internal.h>

#include "app/play/ui/motion.h"

namespace kirari::app::play {
namespace {

// Le cercle met ce temps à couvrir le contrôle depuis le point d'entrée, sur la courbe d'entrée (motion.h) :
// très vite au départ, il ralentit en touchant les bords.
constexpr std::int64_t kSpreadUs = 300'000;

// Une couleur de survol, sa marque et sa couleur de repos par défaut (sans fond à l'image d'avant). La marque
// diffère d'une sorte à l'autre : un menu déroulant trace son champ (FrameBgHovered) et sa flèche
// (ButtonHovered) côte à côte.
struct Ink {
  ImU32 real = 0;
  ImU32 mark = 0;
  ImU32 rest_color = 0;
};

// Les bits retournés, un motif par sorte : sept sortes au plus.
constexpr std::array<ImU32, 7> kFlips{
    1U << IM_COL32_R_SHIFT,
    1U << IM_COL32_G_SHIFT,
    1U << IM_COL32_B_SHIFT,
    (1U << IM_COL32_R_SHIFT) | (1U << IM_COL32_G_SHIFT),
    (1U << IM_COL32_R_SHIFT) | (1U << IM_COL32_B_SHIFT),
    (1U << IM_COL32_G_SHIFT) | (1U << IM_COL32_B_SHIFT),
    (1U << IM_COL32_R_SHIFT) | (1U << IM_COL32_G_SHIFT) | (1U << IM_COL32_B_SHIFT),
};

std::vector<Ink>& inks() {
  static std::vector<Ink> all;
  return all;
}

// La marque de real, enregistrée au besoin ; real lui-même s'il n'y a plus de motif libre. Les couleurs du
// style ont chacune la leur, même égales (le champ et la flèche d'un menu déroulant) : leurs fonds se
// distinguent ; une couleur poussée reprend celle d'une autre déjà vue.
ImU32 register_ink(ImU32 real, ImU32 rest_color, bool shared) {
  if (shared)
    for (const Ink& ink : inks())
      if (ink.real == real) return ink.mark;
  if (inks().size() == kFlips.size()) return real;
  const ImU32 mark = real ^ kFlips[inks().size()];
  inks().push_back(Ink{.real = real, .mark = mark, .rest_color = rest_color});
  return mark;
}

struct Spread {
  ImGuiID id = 0;
  ImVec2 from;
  std::int64_t start_us = 0;
  std::array<std::optional<ImU32>, kFlips.size()>
      rest;  // la couleur de repos de chaque sorte, lue à l'entrée
};

Spread& spread() {
  static Spread state;
  return state;
}

// Les sommets de chaque fenêtre à l'image d'avant : le contrôle y avait sa vraie couleur de repos, celle d'un
// onglet ou d'une ligne choisis, d'un bouton d'accent, que le style seul ne dit pas. Toutes les fenêtres : le
// pointeur peut arriver d'une autre fenêtre droit sur le contrôle.
using Seen = std::unordered_map<const ImGuiWindow*, std::vector<ImDrawVert>>;

Seen& seen() {
  static Seen state;
  return state;
}

constexpr ImU32 opaque_bits(ImU32 color) {
  return color & ~IM_COL32_A_MASK;
}

// --- Découpe du cercle à la forme du contrôle ---

// Sutherland-Hodgman : le polygone subject coupé par le polygone convexe clip, de même sens.
std::vector<ImVec2> clip_convex(std::vector<ImVec2> subject, const std::vector<ImVec2>& clip, float sense) {
  for (std::size_t i = 0; i < clip.size() && !subject.empty(); ++i) {
    const ImVec2 a = clip[i];
    const ImVec2 b = clip[(i + 1) % clip.size()];
    const auto inside = [&](ImVec2 p) {
      return sense * ((b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x)) >= 0.0F;
    };
    const auto cross = [&](ImVec2 p, ImVec2 q) {
      const float d1 = (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
      const float d2 = (b.x - a.x) * (q.y - a.y) - (b.y - a.y) * (q.x - a.x);
      const float t = d1 / (d1 - d2);
      return ImVec2(p.x + (q.x - p.x) * t, p.y + (q.y - p.y) * t);
    };
    std::vector<ImVec2> kept;
    kept.reserve(subject.size() + 2);
    for (std::size_t j = 0; j < subject.size(); ++j) {
      const ImVec2 p = subject[j];
      const ImVec2 q = subject[(j + 1) % subject.size()];
      const bool p_in = inside(p);
      const bool q_in = inside(q);
      if (p_in) kept.push_back(p);
      if (p_in != q_in) kept.push_back(cross(p, q));
    }
    subject = std::move(kept);
  }
  return subject;
}

float signed_area(const std::vector<ImVec2>& polygon) {
  float area = 0.0F;
  for (std::size_t i = 0; i < polygon.size(); ++i) {
    const ImVec2 p = polygon[i];
    const ImVec2 q = polygon[(i + 1) % polygon.size()];
    area += p.x * q.y - q.x * p.y;
  }
  return area;
}

// --- Le cercle glissé sous le texte ---

// Le cercle de rayon grown × (distance au coin le plus loin), découpé à shape, tracé à la fin de la liste
// puis déplacé juste après le dernier indice du fond : il hérite de sa découpe et de sa texture.
void insert_ink(ImDrawList& list, const std::vector<ImVec2>& shape, ImVec2 from, float grown, ImU32 color,
                int after_cmd, int after_idx) {
  float reach = 0.0F;
  for (const ImVec2 p : shape) reach = std::max(reach, std::hypot(p.x - from.x, p.y - from.y));
  const float radius = reach * grown;
  if (radius < 0.5F) return;
  constexpr int kSegments = 48;
  std::vector<ImVec2> circle(kSegments);
  for (int i = 0; i < kSegments; ++i) {
    const float a = 2.0F * std::numbers::pi_v<float> * static_cast<float>(i) / kSegments;
    circle[static_cast<std::size_t>(i)] =
        ImVec2(from.x + radius * std::cos(a), from.y + radius * std::sin(a));
  }
  const float sense = signed_area(shape) >= 0.0F ? 1.0F : -1.0F;
  if (sense < 0.0F) std::reverse(circle.begin(), circle.end());
  const std::vector<ImVec2> ink = clip_convex(std::move(circle), shape, sense);
  if (ink.size() < 3) return;

  // Assez de place dans les indices 16 bits de la commande, sans en ouvrir une autre.
  if (list._VtxCurrentIdx + ink.size() * 2 + 8 >= (1U << 16)) return;
  const int commands = list.CmdBuffer.Size;
  const int idx_before = list.IdxBuffer.Size;
  list.AddConvexPolyFilled(ink.data(), static_cast<int>(ink.size()), color);
  if (list.CmdBuffer.Size != commands) return;
  const int added = list.IdxBuffer.Size - idx_before;
  if (added == 0) return;
  ImDrawCmd& last = list.CmdBuffer.back();
  ImDrawCmd& target = list.CmdBuffer[after_cmd];
  // Les indices ajoutés comptent depuis la base de la dernière commande ; ils passent à celle de la cible.
  const auto shift = static_cast<int>(last.VtxOffset) - static_cast<int>(target.VtxOffset);
  for (int i = idx_before; i < list.IdxBuffer.Size; ++i)
    list.IdxBuffer[i] = static_cast<ImDrawIdx>(static_cast<int>(list.IdxBuffer[i]) + shift);
  std::rotate(list.IdxBuffer.begin() + after_idx + 1, list.IdxBuffer.begin() + idx_before,
              list.IdxBuffer.end());
  last.ElemCount -= static_cast<unsigned>(added);
  target.ElemCount += static_cast<unsigned>(added);
  for (int c = after_cmd + 1; c < list.CmdBuffer.Size; ++c)
    list.CmdBuffer[c].IdxOffset += static_cast<unsigned>(added);
}

// La couleur du fond à la même place à l'image d'avant ; sans fond trouvé, celle du style (transparent pour
// une ligne de liste).
ImU32 rest_color(const Ink& ink, const ImGuiWindow* window, const std::vector<ImVec2>& shape) {
  if (const auto before = seen().find(window); before != seen().end()) {
    const auto at = [&](ImVec2 p) -> std::optional<ImU32> {
      for (const ImDrawVert& vertex : before->second)
        if ((vertex.col & IM_COL32_A_MASK) != 0 && std::abs(vertex.pos.x - p.x) < 0.25F &&
            std::abs(vertex.pos.y - p.y) < 0.25F)
          return vertex.col;
      return std::nullopt;
    };
    const std::optional<ImU32> first = at(shape.front());
    if (first && at(shape[shape.size() / 2]) == first) return *first;
  }
  return ink.rest_color;
}

// Un fond de la sorte ink, sommets first à last : il repasse au repos, le cercle grandit dessus.
void spread_shape(ImDrawList& list, const Ink& ink, std::optional<ImU32>& rest, const ImGuiWindow* window,
                  ImVec2 from, float grown, int first, int last) {
  std::vector<ImVec2> shape;
  for (int v = first; v <= last; ++v)
    if (list.VtxBuffer[v].col == ink.mark) shape.push_back(list.VtxBuffer[v].pos);
  if (shape.size() < 3) return;
  if (!rest) rest = rest_color(ink, window, shape);
  // Le liseré d'anticrénelage suit chaque sommet du fond, dans la même couleur, transparente.
  const int end = std::min(last + 2, list.VtxBuffer.Size);
  for (int v = first; v < end; ++v) {
    ImU32& col = list.VtxBuffer[v].col;
    if (col == ink.mark)
      col = *rest;
    else if (col == opaque_bits(ink.mark))
      col = opaque_bits(*rest);
  }
  int after_cmd = -1;
  int after_idx = -1;
  for (int c = 0; c < list.CmdBuffer.Size; ++c) {
    const ImDrawCmd& command = list.CmdBuffer[c];
    for (unsigned i = command.IdxOffset; i < command.IdxOffset + command.ElemCount; ++i) {
      const auto v = static_cast<int>(list.IdxBuffer[static_cast<int>(i)] + command.VtxOffset);
      if (v >= first && v < end) {
        after_cmd = c;
        after_idx = static_cast<int>(i);
      }
    }
  }
  if (after_cmd >= 0) insert_ink(list, shape, from, grown, ink.real, after_cmd, after_idx);
}

// Les fonds de la sorte ink dans la liste, chacun à part : des sommets marqués qui se suivent (un sur deux
// avec l'anticrénelage) font une forme ; un écart, une autre.
void spread_in(ImDrawList& list, const Ink& ink, std::optional<ImU32>& rest, const ImGuiWindow* window,
               ImVec2 from, float grown) {
  std::vector<std::pair<int, int>> runs;
  const int count = list.VtxBuffer.Size;  // le cercle ajoute des sommets, à sa couleur, jamais marqués
  for (int v = 0; v < count; ++v) {
    if (list.VtxBuffer[v].col != ink.mark) continue;
    if (runs.empty() || v - runs.back().second > 2) {
      runs.emplace_back(v, v);
    } else {
      runs.back().second = v;
    }
  }
  for (const auto& [first, last] : runs) spread_shape(list, ink, rest, window, from, grown, first, last);
}

}  // namespace

void mark_hover_colors(ImGuiStyle& style) {
  inks().clear();
  // ImGuiCol_COUNT : transparent, une ligne de liste non choisie n'a pas de fond.
  constexpr std::array<std::pair<ImGuiCol, ImGuiCol>, 4> kStyled{{
      {ImGuiCol_ButtonHovered, ImGuiCol_Button},
      {ImGuiCol_FrameBgHovered, ImGuiCol_FrameBg},
      {ImGuiCol_HeaderHovered, ImGuiCol_COUNT},
      {ImGuiCol_TabHovered, ImGuiCol_Tab},
  }};
  for (const auto& [hovered, rest] : kStyled) {
    const ImU32 real = ImGui::ColorConvertFloat4ToU32(style.Colors[hovered]);
    const ImU32 rest_color =
        rest == ImGuiCol_COUNT ? opaque_bits(real) : ImGui::ColorConvertFloat4ToU32(style.Colors[rest]);
    // ColorConvertU32ToFloat4 puis GetColorU32 redonnent la marque au bit près (alpha de style à 1).
    style.Colors[hovered] = ImGui::ColorConvertU32ToFloat4(register_ink(real, rest_color, false));
  }
}

ImVec4 inked(ImVec4 hovered) {
  const ImU32 real = ImGui::ColorConvertFloat4ToU32(hovered);
  return ImGui::ColorConvertU32ToFloat4(register_ink(real, real, true));
}

void spread_hover_ink(std::int64_t now_us) {
  const ImGuiContext& g = *GImGui;
  Spread& state = spread();
  const ImGuiWindow* window = g.HoveredWindow;
  // Pas dans une fenêtre surgissante (liste d'un menu déroulant, menu des pistes) : le pointeur y passe d'une
  // ligne à l'autre, chacune relançait son cercle depuis le point d'entrée et la couleur de repos se lisait
  // sur la ligne voisine, qui partage ses bords ; ces listes gardent le survol immédiat d'ImGui.
  const bool popup = window != nullptr && (window->RootWindow->Flags & ImGuiWindowFlags_Popup) != 0;
  if (g.HoveredId == 0 || window == nullptr || popup) {
    state.id = 0;
  } else {
    if (g.HoveredId != state.id) state = Spread{.id = g.HoveredId, .from = g.IO.MousePos, .start_us = now_us};
    const float grown = tween(state.start_us, kSpreadUs, now_us, ease_enter);
    // Couvert, le contrôle garde la couleur d'ImGui : sa marque ne se voit pas.
    if (grown < 1.0F) {
      note_motion();
      for (std::size_t k = 0; k < inks().size(); ++k)
        spread_in(*window->DrawList, inks()[k], state.rest[k], window, state.from, grown);
    }
  }
  for (const ImGuiWindow* each : g.Windows)
    if (each->Active && !each->Hidden)
      seen()[each].assign(each->DrawList->VtxBuffer.begin(), each->DrawList->VtxBuffer.end());
}

}  // namespace kirari::app::play
