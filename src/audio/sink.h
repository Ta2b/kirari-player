// File d'un périphérique de sortie : ce que AudioOutput attend de SDL3.
// L'interface sépare le périphérique du reste ; les tests la simulent pour
// rejouer une consommation exacte, à la microseconde près.
#pragma once

#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <span>
#include <string>

#include "audio/pcm.h"
#include "core/types.h"

namespace kirari::audio {

// Mesure de la file : trames consommées par le périphérique à l'instant hôte host_us.
struct DeviceReading {
  std::int64_t consumed_frames = 0;
  std::int64_t host_us = 0;
};

// Format voulu pour la file ; 0 garde le format préféré du périphérique.
struct OutputRequest {
  int sample_rate = 0;
  int channels = 0;
  std::string device;  // nom de l'appareil de sortie (devices.h) ; vide ou disparu : celui du système
  bool night = false;  // mode nuit : dynamique resserrée au dernier étage (shaper.h)
};

class AudioSink {
 public:
  virtual ~AudioSink() = default;
  // Faux quand aucune sortie n'a pu s'ouvrir (B16-01) : la file est dormante, répond Refus à tout et ne
  // joue rien ; reopen_default() la réveille quand une sortie apparaît.
  virtual bool ready() const { return true; }
  // Format d'entrée de la file : float32 entrelacé, canaux dans l'ordre de SDL3.
  virtual PcmFormat format() const = 0;
  virtual std::expected<void, Refusal> put(std::span<const float> samples) = 0;
  // Trames poussées depuis l'ouverture ; ne diminue jamais, même au vidage.
  virtual std::int64_t pushed_frames() const = 0;
  // Trames consommées maintenant : poussées moins encore en file.
  virtual DeviceReading reading() const = 0;
  // Tampon du périphérique, en trames d'entrée : ce qui est consommé mais pas encore entendu.
  virtual std::int64_t latency_frames() const = 0;
  virtual void set_paused(bool paused) = 0;
  virtual void set_gain(float gain) = 0;
  virtual float gain() const = 0;
  virtual void set_ratio(double ratio) = 0;
  virtual double ratio() const = 0;
  // Jette tout ce qui est en file ; les trames jetées comptent comme consommées.
  // Rend les trames réellement consommées par le périphérique à cet instant.
  virtual std::int64_t clear() = 0;
  // Appelé sur le thread du périphérique, chaque fois qu'il demande des trames,
  // avec la mesure exacte de cet instant. Ne doit pas bloquer.
  virtual void on_demand(std::function<void(const DeviceReading&)> callback) = 0;
  // Appelé, depuis un thread de SDL, quand le périphérique ouvert disparaît (casque débranché, P2.7). Ne
  // doit pas bloquer : le rappel ne fait que prévenir le thread audio.
  virtual void on_removed(std::function<void()> callback) { static_cast<void>(callback); }
  // Appelé, depuis un thread de SDL, quand un appareil de lecture porte le nom de l'appareil choisi (casque
  // rebranché, B31-16). Ne doit pas bloquer.
  virtual void on_returned(std::function<void()> callback) { static_cast<void>(callback); }
  // Rouvre la file sur la sortie par défaut du système, file vide, en pause, gain et vitesse gardés ;
  // pushed_frames() continue. À appeler après clear() ou take_back.
  virtual std::expected<void, Refusal> reopen_default() {
    return std::unexpected(Refusal{RefusalCode::AudioDeviceUnavailable, "sortie sans réouverture"});
  }
  // Rouvre la file sur l'appareil choisi (OutputRequest::device) s'il est de retour alors que le son passe
  // sur la sortie par défaut (B31-16). Même contrat que reopen_default(). Refus : rien à rouvrir.
  virtual std::expected<void, Refusal> reopen_chosen() {
    return std::unexpected(Refusal{RefusalCode::AudioDeviceUnavailable, "pas d'appareil choisi à rouvrir"});
  }
};

// Ouvre le périphérique de sortie choisi, ou par défaut, avec SDL3 (sous-système audio compris). Un format
// invalide est refusé ; un appareil qui ne s'ouvre pas rend une file dormante (AudioSink::ready) que
// reopen_default() réveillera (B16-01).
std::expected<std::unique_ptr<AudioSink>, Refusal> open_sdl_sink(const OutputRequest& request);

}  // namespace kirari::audio
