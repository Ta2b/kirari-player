// Presentation during Windows's modal loop; the contract is in modal_repaint.h.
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
  // A watch is called by the thread that pushes the event: only the window's thread repaints. The thread
  // first: armed_ and the others are only read on the owning thread.
  if (std::this_thread::get_id() != owner_ || !live_resize || !armed_ || inside_ || stopped_) return;
  inside_ = true;
  stopped_ = !paint_();
  ++painted_;
  inside_ = false;
}

}  // namespace kirari::app::play
