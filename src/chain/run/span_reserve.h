// La réserve des images agrandies d'avance (docs/reserve.md, première forme : la VRAM). L'étage calcule
// TemporalFix et SPAN des images à venir quand il a de la marge (il attend l'écran) et les range ici ; une
// image arrivée en tête qui y est déjà reprend son image stabilisée et sa sortie de SPAN au lieu de les
// calculer. Ici, seulement les comptes des emplacements : quel pts tient quel tampon. Les tampons et le
// calcul sont dans l'étage (upscale_reserve.cpp). Sans GPU : se teste seul
// (tests/unit/app/span_reserve_test.cpp).
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace kirari::app::play {

class SpanReserve {
 public:
  explicit SpanReserve(std::size_t capacity = 0) : slots_(capacity) {}

  std::size_t capacity() const { return slots_.size(); }
  // Emplacements pris, prêts ou en cours.
  std::size_t used() const {
    std::size_t n = 0;
    for (const Slot& s : slots_) n += s.taken ? 1U : 0U;
    return n;
  }
  bool full() const { return used() == capacity(); }

  // Un emplacement pour l'image pts de l'époque, ou rien si la réserve est pleine ou la tient déjà.
  std::optional<std::size_t> claim(std::int64_t pts_us, std::uint32_t epoch) {
    if (holds(pts_us, epoch)) return std::nullopt;
    for (std::size_t i = 0; i < slots_.size(); ++i) {
      if (slots_[i].taken) continue;
      slots_[i] = Slot{.pts_us = pts_us, .epoch = epoch, .taken = true};
      return i;
    }
    return std::nullopt;
  }
  // Le calcul de l'emplacement est enfilé : il sert dès lors (même voie que ce qui le lit).
  void ready(std::size_t index) { slots_[index].ready = true; }
  // Le calcul n'a pas abouti : l'emplacement redevient libre.
  void drop(std::size_t index) { slots_[index] = Slot{}; }

  bool holds(std::int64_t pts_us, std::uint32_t epoch) const {
    for (const Slot& s : slots_)
      if (s.taken && s.pts_us == pts_us && s.epoch == epoch) return true;
    return false;
  }
  // L'emplacement prêt de l'image pts de l'époque.
  std::optional<std::size_t> find(std::int64_t pts_us, std::uint32_t epoch) const {
    for (std::size_t i = 0; i < slots_.size(); ++i) {
      const Slot& s = slots_[i];
      if (s.taken && s.ready && s.pts_us == pts_us && s.epoch == epoch) return i;
    }
    return std::nullopt;
  }
  // La tête de la lecture est à pts : les images d'avant (lues ou sautées) et celles d'une autre époque
  // libèrent leur place. La tête elle-même reste, l'étage la lit encore.
  void release_before(std::int64_t pts_us, std::uint32_t epoch) {
    for (Slot& s : slots_)
      if (s.taken && (s.epoch != epoch || s.pts_us < pts_us)) s = Slot{};
  }
  void clear() {
    for (Slot& s : slots_) s = Slot{};
  }

 private:
  struct Slot {
    std::int64_t pts_us = 0;
    std::uint32_t epoch = 0;
    bool taken = false;
    bool ready = false;
  };
  std::vector<Slot> slots_;
};

}  // namespace kirari::app::play
