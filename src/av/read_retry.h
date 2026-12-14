// Les nouveaux essais d'une lecture de fichier qui échoue (C14-02) : le démultiplexeur de la lecture et les
// pistes copiées de l'export suivent la même règle. En-tête seul, module av.
#pragma once

#include <algorithm>
#include <cerrno>

extern "C" {
#include <libavutil/error.h>
#include <libavutil/time.h>
}

namespace kirari::av {

// Une erreur d'entrée-sortie (disque, partage réseau qui hésite) est retentée avec une attente qui double,
// 50, 100, 200, 400, 800 puis 1 s au plus, jusqu'à kIoRetryBudgetMs en tout : un Wi-Fi qui change de point
// d'accès ou un disque USB qui se réveille dépassent largement 1,5 s (B31-11).
inline constexpr int kIoRetryBudgetMs = 20'000;
inline constexpr int kFirstRetryWaitMs = 50;
inline constexpr int kMaxRetryWaitMs = 1000;
// Des données abîmées : le conteneur avance à chaque essai et se recale en général sur le bloc
// suivant, sans attente. Au-delà, le reste du fichier est tenu pour illisible.
inline constexpr int kDataRetries = 64;

// Une erreur de lecture qui peut guérir en attendant : une panne d'E/S ou de réseau. ENOMEM, EINVAL,
// AVERROR_BUG… ne guérissent pas : pas de gel de 20 s pour rien.
inline bool io_error_may_heal(int err) {
  for (const int code : {EIO, ETIMEDOUT, ECONNRESET, ECONNABORTED, ENETDOWN, ENETUNREACH, ENETRESET,
                         EHOSTUNREACH, EAGAIN, ENODEV, ENXIO, EPIPE}) {
    if (err == AVERROR(code)) return true;
  }
#ifdef ESTALE  // absent de la bibliothèque C de Windows
  if (err == AVERROR(ESTALE)) return true;
#endif
  return false;
}

// Les essais d'une lecture : erreurs d'E/S (attente cumulée) et de données (sans attente), comptées à part.
class ReadRetry {
 public:
  explicit ReadRetry(int io_budget_ms = kIoRetryBudgetMs) : io_budget_ms_(io_budget_ms) {}

  // Une erreur qui vaut un nouvel essai : des données abîmées, ou une panne qui peut guérir.
  static bool heals(int err) { return err == AVERROR_INVALIDDATA || io_error_may_heal(err); }

  // Essais déjà faits pour ce genre d'erreur : 0 au premier.
  int attempts(int err) const { return err == AVERROR_INVALIDDATA ? data_errors_ : io_errors_; }

  // Faux : les essais (données) ou l'attente permise (E/S) sont épuisés.
  bool may_retry(int err) const {
    return err == AVERROR_INVALIDDATA ? data_errors_ < kDataRetries : io_waited_ms_ < io_budget_ms_;
  }

  // Compte l'essai ; avant celui d'une panne d'E/S, attend par tranches de 10 ms pour qu'un arrêt n'attende
  // pas. Faux si stopped() est devenu vrai.
  template <class Stopped>
  bool wait(int err, Stopped&& stopped) {
    if (err == AVERROR_INVALIDDATA) {
      ++data_errors_;
      return true;
    }
    const int wait_ms = std::min(kFirstRetryWaitMs << std::min(io_errors_, 8), kMaxRetryWaitMs);
    for (int waited = 0; waited < wait_ms; waited += 10) {
      if (stopped()) return false;
      av_usleep(10'000);
    }
    if (stopped()) return false;
    io_waited_ms_ += wait_ms;
    ++io_errors_;
    return true;
  }

 private:
  int io_budget_ms_;
  int io_errors_ = 0;
  int io_waited_ms_ = 0;
  int data_errors_ = 0;
};

}  // namespace kirari::av
