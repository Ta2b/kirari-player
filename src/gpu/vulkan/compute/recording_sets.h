// Les jeux d'enregistrements que les moteurs fusionnés (RIFE, DistilDRBA, TemporalFix) gardent par vues de
// tampons : retrouvés par leurs vues, le moins récemment servi retiré le premier (C45-08), et oubliés dès
// qu'un de leurs tampons est détruit, car sa poignée peut déjà désigner un autre tampon (destroyed_log.h).
// Les copies de chaque moteur avaient divergé : seul NetEngine faisait cette purge. NetEngine garde ses jeux
// à part (estampilles du profil, compteur d'emplois).
#pragma once

#include <algorithm>
#include <cstddef>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/destroyed_log.h"
#include "gpu/vulkan/compute/recording.h"

namespace kirari::gpu::vk {

// Set : un membre io (tableau de BufferView, les vues nulles comprises) et retire(RetiredRecordings&), qui y
// passe ses enregistrements.
template <class Set>
class RecordingSets {
 public:
  RecordingSets(const DestroyedLog& log, std::size_t capacity) : watch_(log), capacity_(capacity) {}

  // Libère les enregistrements retirés à l'arrêt, puis retire les jeux dont un tampon a été détruit depuis
  // l'appel précédent. Ensuite, gone() dit si une vue que le moteur garde ailleurs (l'entrée de l'appel
  // précédent) est touchée.
  void forget_destroyed(RetiredRecordings& retired) {
    retired.collect();
    if (!watch_.advance()) return;
    std::erase_if(sets_, [&](const std::unique_ptr<Set>& set) {
      const bool gone =
          std::ranges::any_of(set->io, [&](const BufferView& v) { return watch_.gone(v.buffer); });
      if (gone) set->retire(retired);
      return gone;
    });
  }

  bool gone(const BufferView& view) const { return watch_.gone(view.buffer); }

  // Le jeu de ces vues, passé en fin de liste ; nullptr sinon.
  Set* find(std::span<const BufferView> io) {
    const auto found = std::ranges::find_if(
        sets_, [&](const std::unique_ptr<Set>& set) { return std::ranges::equal(set->io, io); });
    if (found == sets_.end()) return nullptr;
    std::rotate(found, found + 1, sets_.end());
    return sets_.back().get();
  }

  // Garde set en fin de liste ; à pleine capacité, le moins récemment servi est d'abord retiré.
  Set* keep(std::unique_ptr<Set> set, RetiredRecordings& retired) {
    if (sets_.size() >= capacity_) {
      sets_.front()->retire(retired);
      sets_.erase(sets_.begin());
    }
    sets_.push_back(std::move(set));
    return sets_.back().get();
  }

 private:
  DestroyedWatch watch_;
  std::size_t capacity_;
  std::vector<std::unique_ptr<Set>> sets_;
};

}  // namespace kirari::gpu::vk
