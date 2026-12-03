// Sous-titres texte (fichiers SRT, paquets texte UTF-8 de Matroska) convertis
// en ASS, pour que libass reste le seul moteur de rendu. Fonctions pures.
#pragma once

#include <cstdint>
#include <expected>
#include <string>
#include <string_view>
#include <vector>

#include "core/types.h"

namespace kirari::subs {

struct SrtCue {
  std::int64_t start_us = 0;
  std::int64_t end_us = 0;
  std::string text;  // texte SRT d'origine, lignes séparées par '\n'
};

// Heures au plus dans un horodatage SRT.
inline constexpr int kSrtMaxHours = 99;

// L'allure des sous-titres texte (SRT, pistes texte) : contour noir, ou bandeau sombre derrière le texte,
// plus lisible sur une image claire et chargée. Les pistes ASS gardent leurs styles.
enum class TextLook : std::uint8_t { Outline, Box };

// En-tête ASS des pistes texte : un style « Default » sur 640×360, en Gandhi Sans gras
// contourné de noir (les sous-titres d'anime de fansub), au lieu du « sans-serif » fin de FFmpeg ; ou
// le même texte sur un bandeau (TextLook::Box).
std::string_view text_track_header(TextLook look = TextLook::Outline);

// Découpe un fichier SRT en UTF-8 (BOM et fins de ligne CRLF acceptés). Les
// horodatages délimitent les cues, comme dans FFmpeg : un numéro collé au texte
// précédent ouvre quand même la cue suivante, une ligne vide dans un texte est
// écartée. Une cue dont l'horodatage est mal formé, hors plage ou dont la fin précède le début est
// écartée avec son texte, et dite dans `skipped` (une phrase par cue, avec son numéro de ligne) ;
// le reste du fichier se lit. Les millisecondes sont un entier de 1 à 3 chiffres, comme dans
// FFmpeg. Refus SubtitleFormat : texte avant le premier horodatage, ou aucune cue lisible ; le
// détail donne le numéro de ligne.
std::expected<std::vector<SrtCue>, Refusal> parse_srt(std::string_view file,
                                                      std::vector<std::string>* skipped = nullptr);

// Texte SRT en texte d'événement ASS : <i> <b> <u> <s> et <font color face size>
// deviennent des balises ASS, '\n' devient \N. Les blocs {…} ASS, fréquents
// ({\an8}), passent tels quels ; une balise inconnue reste du texte.
std::string srt_text_to_ass(std::string_view text);

}  // namespace kirari::subs
