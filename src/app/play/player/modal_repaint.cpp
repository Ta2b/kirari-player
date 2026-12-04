// La présentation pendant la boucle modale de Windows ; le contrat est dans modal_repaint.h.
#include "app/play/player/modal_repaint.h"

#include <utility>

#include <SDL3/SDL_events.h>

namespace kirari::app::play {
namespace {

bool on_event(void* context, SDL_Event* event) {
  if (event->type == SDL_EVENT_WINDOW_EXPOSED)
    static_cast<ModalRepaint*>(context)->exposed(event->window.data1 == 1);
  return true;
}

}  // namespace

ModalRepaint::ModalRepaint(std::function<bool()> paint)
    : paint_(std::move(paint)), owner_(std::this_thread::get_id()) {
  (void)SDL_AddEventWatch(&on_event, this);
}

ModalRepaint::~ModalRepaint() {
  SDL_RemoveEventWatch(&on_event, this);
}

void ModalRepaint::exposed(bool live_resize) {
  // Une veille est appelée par le fil qui pousse l'événement : seul celui de la fenêtre repeint.
  // Le fil d'abord : armed_ et les autres ne se lisent que sur le fil propriétaire.
  if (std::this_thread::get_id() != owner_ || !live_resize || !armed_ || inside_ || stopped_) return;
  inside_ = true;
  stopped_ = !paint_();
  ++painted_;
  inside_ = false;
}

}  // namespace kirari::app::play
