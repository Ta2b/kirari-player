// Témoin de rendu CPU, PAS détecteur ni changement produit. Le matériau et la visibilité de cette scène
// synthétique sont donnés par un oracle analytique ; la prochaine expérience doit prouver ces certificats
// aux sources réelles, sans les remplacer par une tuile NVOF ou par un bon score de sortie.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <numbers>

#include "kernels/ref/layers.h"

using namespace kirari::kernels;

namespace {
constexpr int kW = 96;
constexpr int kH = 32;
constexpr int kDx = 4;
constexpr int kPeriod = 12;
constexpr float kEps = 1e-6F;  // précision de l'oracle numérique, pas un seuil d'admission vidéo

float material(int u, int y) {
  const float scale = 2.0F * std::numbers::pi_v<float> / static_cast<float>(kPeriod);
  return .5F + .28F * std::cos(scale * static_cast<float>(u)) * std::cos(scale * static_cast<float>(y));
}

float exposure(int source) {
  return (source % 2 == 0 ? 4.0F : -4.0F) / 255.0F;
}

// Deux panneaux séparés par un montant solide. Le premier est reconnu par l'oracle, le second contient
// un dessin/occlusion : on ne lui attribue pas l'identité du matériau même s'il suit momentanément l'affine.
bool panel(int u) {
  return 8 <= u && u < 56;
}

enum class Actor { None, Crosses, Follows };
constexpr int kActorWidth = 8;
int actor_left(Actor actor, int source) {
  return actor == Actor::Crosses ? -12 + 76 * source : 24;
}
bool actor_here(Actor actor, int source, int u, int y) {
  if (actor == Actor::None || y < 8 || y >= 24) return false;
  const int left = actor_left(actor, source);
  return left <= u && u < left + kActorWidth;
}

RgbImage source(int number, Actor actor = Actor::None) {
  RgbImage img(kW, kH, .23F);
  for (int y = 0; y < kH; ++y) {
    for (int x = 0; x < kW; ++x) {
      const int u = x - kDx * number;
      const float color = panel(u) ? material(u, y) + exposure(number) : (u >= 56 && u < 60 ? .1F : .23F);
      for (auto& p : img.planes) p.at(x, y) = color;
      if (actor_here(actor, number, u, y)) {
        img.planes[0].at(x, y) = .8F;
        img.planes[1].at(x, y) = .15F;
        img.planes[2].at(x, y) = .25F;
      }
    }
  }
  return img;
}

float true_mid(int x, int y, int pair, int quarter) {
  const float t = static_cast<float>(quarter) * .25F;
  return material(x - pair * kDx - quarter, y) + (1 - t) * exposure(pair) + t * exposure(pair + 1);
}

RgbImage rife_image(int pair, int quarter) {
  RgbImage out(kW, kH, .23F);
  for (int y = 0; y < kH; ++y) {
    for (int x = 0; x < kW; ++x) {
      const int u = x - pair * kDx - quarter;
      // RIFE se trompe de phase sur le matériau, mais le reste (y compris le montant) doit être gardé.
      const float color =
          panel(u) ? true_mid(x + kPeriod / 2, y, pair, quarter) : (u >= 56 && u < 60 ? .1F : .23F);
      for (auto& p : out.planes) p.at(x, y) = color;
    }
  }
  return out;
}

LayerParams params(int quarter) {
  LayerParams p{.grid = {.cols = 6, .rows = 2, .tile_w = 16, .tile_h = 16}, .count = 2, .source_grid = {}};
  for (int y = 0; y < 2; ++y)
    for (int x = 0; x < 4; ++x) p.grid.set(x, y);
  const double t = static_cast<double>(quarter) / 4;
  const auto shifts = layer_shifts(Affine{static_cast<double>(kDx), 1, 0, 0, 0, 1}, t).value();
  p.sources[0] = {.shift = to_float(shifts.a), .weight = static_cast<float>(1 - t)};
  p.sources[1] = {.shift = to_float(shifts.b), .weight = static_cast<float>(t)};
  return p;
}

struct Certificate {
  bool both_visible;
  bool sweep_clear;
  bool phase_identifiable;
  bool physical_border;
  bool valid() const { return both_visible && sweep_clear && phase_identifiable && physical_border; }
};

// Oracle de la scène analytique, NON un détecteur : visibilité à chaque endpoint et intervalle balayé
// en coordonnées matériau. L'acteur peut ne recouvrir AUCUN endpoint et traverser tout le panneau.
Certificate oracle(Actor actor, int pair, bool phase_identifiable = true) {
  if (actor == Actor::None) return {true, true, phase_identifiable, true};
  const int a = actor_left(actor, pair), b = actor_left(actor, pair + 1);
  const auto outside = [](int left) { return left + kActorWidth <= 8 || left >= 56; };
  const bool visible = outside(a) && outside(b);
  const bool sweep = std::max(a, b) + kActorWidth <= 8 || std::min(a, b) >= 56;
  return {visible, sweep, phase_identifiable, true};
}

// Rendu du contrat, avec certificat fourni de l'extérieur : tout le panneau a la même identité/phase,
// ses extrémités visibles sont prouvées et sa coupure est le montant physique. Sinon tout le panneau
// reste au témoin, pas d'alpha variable dans son motif. Les lectures viennent des VRAIES sources de
// la fixture et non du milieu analytique. Les déplacements entiers offrent un oracle bit-numerique.
RgbImage coherent(const RgbImage& a, const RgbImage& b, const RgbImage& fallback, int pair, int quarter,
                  Certificate certified) {
  RgbImage out = fallback;
  if (!certified.valid()) return out;
  const float t = static_cast<float>(quarter) * .25F;
  for (int y = 0; y < kH; ++y) {
    for (int x = 0; x < kW; ++x) {
      const int ax = x - quarter;
      const int bx = x + kDx - quarter;
      const int u = ax - pair * kDx;
      if (!panel(u) || ax < 0 || ax >= kW || bx < 0 || bx >= kW) continue;
      for (std::size_t c = 0; c < 3; ++c)
        out.planes[c].at(x, y) = (1 - t) * a.planes[c].at(ax, y) + t * b.planes[c].at(bx, y);
    }
  }
  return out;
}

void check(bool condition) {
  if (!condition) std::abort();
}
}  // namespace

int main() {
  std::size_t mixed = 0, core = 0, kept = 0;
  float max_green_error = 0, max_red_error = 0;
  for (int pair = 0; pair < 2;
       ++pair) {  // trois sources, deux paires, phases cohérentes à tous leurs instants
    const RgbImage a = source(pair), b = source(pair + 1);
    for (const int quarter : {1, 2, 3}) {
      const RgbImage fallback = rife_image(pair, quarter);
      RgbImage red = fallback;
      const auto grid = params(quarter);
      check(ref::compose_layers(red, a, b, grid).has_value());  // vrai chemin actuel, garde Y4–12 inchangée
      const RgbImage green = coherent(a, b, fallback, pair, quarter, oracle(Actor::None, pair));
      for (int y = 0; y < kH; ++y) {
        for (int x = 0; x < kW; ++x) {
          const int u = x - pair * kDx - quarter;
          for (std::size_t c = 0; c < 3; ++c) {
            const float result = green.planes[c].at(x, y);
            const float rife = fallback.planes[c].at(x, y);
            if (!panel(u)) {
              check(result == rife);
              ++kept;
              continue;
            }
            max_green_error = std::max(max_green_error, std::abs(result - true_mid(x, y, pair, quarter)));
            // N'évaluer le mélange historique que là où son masque géométrique vaut exactement 1 :
            // ce défaut n'est pas dû à une transition de tuiles ou au bord du panneau.
            if (ref::layer_mask(grid.grid, static_cast<float>(x), static_cast<float>(y)) != 1) continue;
            const float oracle = true_mid(x, y, pair, quarter);
            const float old = red.planes[c].at(x, y);
            ++core;
            if (std::abs(old - oracle) > kEps && std::abs(old - rife) > kEps) ++mixed;
            max_red_error = std::max(max_red_error, std::abs(old - oracle));
          }
        }
      }
    }
  }
  // RED : même matériau sur les deux endpoints (écart d'exposition 8 codes, dans la garde 4–12),
  // interpolation géométrique exacte. Pourtant l'alpha de l'ancien chemin mélange la mauvaise phase
  // de RIFE, même loin d'une frontière. GREEN : rendu du certificat, pas un détecteur déjà qualifié.
  check(mixed > 0 && max_red_error > kEps);
  check(max_green_error < kEps);
  // Deux négatifs indépendants de la couleur de l'acteur : trajet à travers le panneau avec les deux
  // endpoints pourtant visibles, ou acteur parfaitement solidaire du mouvement durant tout le plan.
  const RgbImage fallback = rife_image(0, 2);
  for (const Actor actor : {Actor::Crosses, Actor::Follows}) {
    const auto cert = oracle(actor, 0);
    check(cert.both_visible == (actor == Actor::Crosses));
    check(!cert.sweep_clear);
    check(coherent(source(0, actor), source(1, actor), fallback, 0, 2, cert) == fallback);
  }
  // Alias exact : sur une texture discrète de période P, immobilité et déplacement P donnent les mêmes
  // endpoints (y compris le troisième), mais des milieux différents à P/2. Une preuve de phase levant
  // cette ambiguïté est nécessaire avant de rendre un transport, même avec une visibilité parfaite.
  const auto lattice = [](int x) { return ((x % kPeriod + kPeriod) % kPeriod) < kPeriod / 2 ? .2F : .8F; };
  bool different_truth = false;
  RgbImage alias_a(kW, kH), alias_b(kW, kH);
  for (int x = 0; x < kW; ++x) {
    check(lattice(x) == lattice(x - kPeriod) && lattice(x) == lattice(x - 2 * kPeriod));
    different_truth |= lattice(x) != lattice(x - kPeriod / 2);
    for (int y = 0; y < kH; ++y)
      for (std::size_t c = 0; c < 3; ++c) {
        alias_a.planes[c].at(x, y) = lattice(x);
        alias_b.planes[c].at(x, y) = lattice(x - kPeriod);
      }
  }
  check(different_truth && alias_a == alias_b);
  check(coherent(alias_a, alias_b, fallback, 0, 2, oracle(Actor::None, 0, false)) == fallback);
  std::cout << "RED mixed=" << mixed << '/' << core << " max error=" << max_red_error
            << " ; GREEN max error=" << max_green_error << " ; hors panneau bit-identique=" << kept
            << " ; 3 négatifs gardent RIFE\n";
}
