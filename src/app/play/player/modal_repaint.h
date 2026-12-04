// La vidéo qui continue pendant qu'on tire ou redimensionne la fenêtre sous Windows. Windows y fait entrer le
// fil de la fenêtre dans sa boucle modale : SDL_PollEvent ne rend pas la main avant le relâchement, et la
// boucle du lecteur s'arrête (image figée, puis rattrapage ou recalage par un seek au-delà de 5 s,
// after_gap.h). SDL3 envoie dans cette boucle, toutes les 10 ms, un SDL_EVENT_WINDOW_EXPOSED dont data1 vaut
// 1 (SDL_OnWindowLiveResizeUpdate) ; une veille d'événements y dessine (wiki SDL3 « AppFreezeDuringDrag »).
// Ailleurs (Wayland, X11), cet événement ne vient pas et rien ne change.
#pragma once

#include <functional>
#include <thread>
#include <utility>

namespace kirari::app::play {

class ModalRepaint {
 public:
  // paint : un tour réduit de la boucle (images reçues, présentation sans interface) ; faux : ne plus
  // repeindre jusqu'à la destruction.
  explicit ModalRepaint(std::function<bool()> paint);
  ~ModalRepaint();
  ModalRepaint(const ModalRepaint&) = delete;
  ModalRepaint& operator=(const ModalRepaint&) = delete;

  // Repeindre n'est permis que pendant ce garde, posé autour des appels qui lisent les événements en début
  // et en fin de tour de boucle, là où l'état de la séance est entier.
  class Armed {
   public:
    explicit Armed(ModalRepaint& repaint) : repaint_(repaint) { repaint_.armed_ = true; }
    ~Armed() { repaint_.armed_ = false; }
    Armed(const Armed&) = delete;
    Armed& operator=(const Armed&) = delete;

   private:
    ModalRepaint& repaint_;
  };

  // f, sous le garde : une attente d'événements en fin de tour.
  template <class F>
  void during(F&& f) {
    const Armed armed(*this);
    std::forward<F>(f)();
  }

  // Un SDL_EVENT_WINDOW_EXPOSED de la boucle modale : un tour réduit, si le garde est posé, sur le fil qui a
  // construit l'objet, et jamais à l'intérieur d'un autre.
  void exposed(bool live_resize);
  int painted() const { return painted_; }

 private:
  std::function<bool()> paint_;
  std::thread::id owner_;
  bool armed_ = false;
  bool inside_ = false;
  bool stopped_ = false;
  int painted_ = 0;
};

}  // namespace kirari::app::play
