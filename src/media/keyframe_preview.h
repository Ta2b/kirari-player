// Les vignettes de la barre de lecture : l'image clé la plus proche d'un instant, lue par un démultiplexeur
// et un décodeur logiciel à part de la lecture, réduite à quelques centaines de pixels en RGBA 8 bits. Comme
// YouTube ou mpv (thumbfast) : une image clé et non l'image exacte, pour ne décoder qu'une image par vignette
// ; l'écart va de 0 à l'intervalle entre images clés (souvent 2 à 10 s dans un épisode encodé). Le décodage
// d'une image clé est aussi ce que tirent les images fixes de la calibration (stills.cpp).
#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <stop_token>
#include <vector>

#include "core/frame.h"
#include "core/types.h"

namespace kirari::media {

class Demuxer;
class VideoDecoder;
struct TrackInfo;

// Un décodeur logiciel de fond : threads de background_decoder_threads, thread appelant passé en fond
// (core/thread_role.h). Rien du GPU que la lecture occupe.
std::expected<VideoDecoder, Refusal> open_background_decoder(const TrackInfo& video);

// La première image décodée après un seek à l'image clé qui précède target_us ; rien si le seek ou le
// décodage échouent (au plus 400 paquets lus) ou si stop est demandé.
std::optional<DecodedFrame> keyframe_at(Demuxer& demuxer, VideoDecoder& decoder, int track,
                                        std::int64_t target_us, const std::stop_token& stop = {});

// Une vignette : RGBA 8 bits, alpha plein, ligne par ligne sans marge.
struct PreviewImage {
  int width = 0;
  int height = 0;
  std::int64_t pts_us = kNoPts;
  std::vector<std::uint8_t> rgba;
};

// frame réduite à width pixels de large (hauteur au rapport de l'image, paire), chaque pixel moyenne de
// 4 × 4 points de l'image. Refus FormatUnsupported : image HDR ou à large gamut (ses couleurs ne se
// lisent pas en sRGB sans la chaîne), format ou mémoire non pris.
std::expected<PreviewImage, Refusal> preview_of(const DecodedFrame& frame, int width);

class KeyframePreview {
 public:
  // Refus : fichier illisible, pas de piste vidéo, vidéo HDR, décodeur absent. stop interrompt l'ouverture
  // comme les lectures de at().
  static std::expected<KeyframePreview, Refusal> open(const std::filesystem::path& file, int width,
                                                      std::stop_token stop = {});
  KeyframePreview(KeyframePreview&&) noexcept;
  KeyframePreview& operator=(KeyframePreview&&) noexcept;
  ~KeyframePreview();

  // La vignette de l'image clé qui précède target_us ; refus DecodeFailed si stop est demandé en chemin.
  std::expected<PreviewImage, Refusal> at(std::int64_t target_us);
  // La durée du fichier ; 0 : inconnue.
  std::int64_t duration_us() const;

 private:
  struct State;
  explicit KeyframePreview(std::unique_ptr<State> state);
  std::unique_ptr<State> state_;
};

}  // namespace kirari::media
