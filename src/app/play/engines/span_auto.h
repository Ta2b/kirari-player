// La préparation automatique du mode Performance de SPAN (FP8, noyaux CUTLASS ; span_derive.h). Le cran
// « Performance » de la précision de SPAN se choisit comme les autres : au premier démarrage avec ce cran
// (ou dès qu'on le choisit), le lecteur fabrique lui-même le paquet « .span8 » adapté à la vidéo (une minute
// environ), pendant que la lecture reste en FP16 ; à la fin, la lecture continue sans coupure et le paquet
// sert dès la vidéo suivante (P3.24). Si c'est impossible, une phrase dit pourquoi et ce qu'il faut faire.
//
// Ici : la logique (quand démarrer, que dire) et la tâche partagée entre la boucle du lecteur
// et le panneau des réglages (qui la montre et sait la refaire). Rien ne dépend du panneau ouvert.
#pragma once

#include <memory>
#include <optional>
#include <string>
#include <string_view>

#include "app/play/chain/plan/precision.h"
#include "app/play/engines/span_derive.h"
#include "app/play/i18n/i18n.h"
#include "app/play/ui/menu/settings_system.h"
#include "core/gpu_device.h"

namespace kirari::app::play {

// Les noyaux du SPAN FP8 ne sont pas encore construits sous Windows : ils y attendent la mesure de PSNR et de
// gain de docs/span-fp8-cutlass.md (B02-09). Ailleurs, le moteur dit s'il les a.
#if defined(_WIN32)
inline constexpr bool kSpanFp8Here = false;
#else
inline constexpr bool kSpanFp8Here = true;
#endif

// Ce que la machine sait du mode Performance de SPAN (pour dire pourquoi il manque).
struct SpanFp8Facts {
  std::string backend_name;             // le moteur en service (« tensorrt », « vulkan »…)
  std::string gpu_name;                 // « NVIDIA GeForce RTX 4050 Laptop GPU »
  GpuVendor vendor = GpuVendor::Other;  // la carte du rendu : hors NVIDIA, TensorRT ne peut pas tourner
  bool tensorrt_present = false;        // le module TensorRT est installé (il peut ne pas être en service)
  bool capability = false;              // le moteur en service annonce BackendCaps::span_fp8_cutlass
  bool system_pending = !kSpanFp8Here;  // pas encore sur ce système (!kSpanFp8Here) : la phrase le dit
};

// Une RDNA 4 d'après son nom (« AMD Radeon RX 9070 XT », « … (RADV GFX1201) », « Radeon AI PRO R9700 ») :
// des matrices coopératives FP8, que le moteur Vulkan confirme à l'ouverture d'une vidéo (Target::matrix_f8).
bool rdna4_presumed(std::string_view gpu_name);

// Vide si le mode Performance est possible ; sinon une phrase qui dit pourquoi et ce qu'il faut faire. Une
// RTX 40 de portable (Ada, calcul 8.9) est une carte prise : seul le moteur peut manquer.
std::string span_fp8_unavailable_reason(const SpanFp8Facts& facts);

// La tâche partagée : l'état d'une préparation (le fil, sa progression, son résultat) et la clé de la
// dernière tentative (modèle + vidéo), pour ne pas la relancer en boucle après un refus. Détruite avec le
// lecteur : le destructeur arrête la tâche et l'attend.
struct SpanJob {
  std::shared_ptr<PrepareNote> note = std::make_shared<PrepareNote>();
  std::string attempted;  // clé de la dernière préparation lancée automatiquement
  SpanJob() = default;
  SpanJob(const SpanJob&) = delete;
  SpanJob& operator=(const SpanJob&) = delete;
  ~SpanJob();
};

// Range le résultat d'une tâche finie dans note (text, refused, completed) ; sans effet si elle tourne
// encore.
void poll_prepare(PrepareNote& note);
// Un appareil perdu pendant cet essai partage le contexte de lecture ; le refus reste mémorisé jusqu'à
// la relance, même si aucun SPAN ne joue au tour suivant.
std::optional<Refusal> span_device_loss(PrepareNote& note);
// Arrête la tâche en cours et l'attend.
void stop_and_wait(PrepareNote& note);

// « Préparation du mode Performance… 37 % ».
i18n::Translated span_progress_text(float fraction);
// La phrase d'un échec : « Mode Performance impossible, lecture en FP16 : <détail> ».
i18n::Translated span_failure_text(std::string_view detail);

// Faut-il lancer la préparation automatique ? Le cran Performance est choisi, la préparation est offerte
// (moteur capable, vidéo ouverte, modèle pris), rien n'est prêt, aucun reçu ne l'a déjà refusée, aucune tâche
// ne tourne et cette clé n'a pas déjà été tentée.
bool should_start_span_auto(PrecisionTier precision, const SpanPrepare& prepare, bool job_running,
                            std::string_view key, std::string_view attempted);

// Ce que la boucle du lecteur doit faire de la tâche à ce tour.
struct SpanAutoTick {
  std::optional<i18n::Translated> notify;  // à afficher à l'écran (prêt : il sert à la vidéo suivante)
  std::optional<Refusal> device_lost;
};
// quiet (cran posé par un préréglage, étape 3.6) : rien à l'écran et pas de réouverture, le paquet sert à
// l'ouverture suivante ; le journal dit tout.
SpanAutoTick tick_span_auto(PrecisionTier precision, const SpanPrepare& prepare, SpanJob& job,
                            std::string_view key, bool quiet = false);

}  // namespace kirari::app::play
