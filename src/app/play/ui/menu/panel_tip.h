// Les infobulles du menu des paramètres, mises en forme à la manière de Dolphin : le nom du réglage en gras,
// une phrase, la vitesse et l'impact sur la qualité sur leurs lignes, la recommandation en bleu, et en ambre
// ce que le changement demande (recharger la vidéo, redémarrer le lecteur).
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>

namespace kirari::app::play::panel {

// Ce qu'un réglage demande pour s'appliquer : rien (en direct), rouvrir la vidéo au même endroit, ou relancer
// le lecteur (settings.h : ChangeCost). Le pied du panneau le dit de la même manière pour tous.
enum class Apply : std::uint8_t { Live, Reload, Restart };

// Le texte d'une infobulle découpé selon ses repères (« Speed: », « Vitesse : »…), dans la langue de
// l'interface : la description d'abord, puis les champs reconnus, dans l'ordre de l'écran.
struct TipParts {
  std::string text;         // la description, sans les champs
  std::string speed;        // « environ −3 % »
  std::string quality;      // « gain mineur »
  std::string recommended;  // « activé »
  std::string after;        // ce qui suit la recommandation (« RIFE seulement. »)
};
TipParts split_tip(std::string_view text);

// L'infobulle du dernier élément, après un court délai, même grisé : posée sous l'élément (au-dessus en bas
// de l'écran), avec une flèche vers lui, elle ne suit pas la souris et reste tant que l'élément est survolé.
// title : le nom du réglage (vide : sans titre). body passe par split_tip. unavailable : pourquoi l'élément
// est grisé, dit dans l'infobulle plutôt qu'en note sous lui.
void tip(const char* title, std::string_view body, Apply apply = Apply::Live,
         std::string_view unavailable = {});

// Un choix d'une liste, expliqué dans l'infobulle de la liste : son nom en gras, puis ce qu'il fait et coûte.
struct ChoiceLine {
  std::string_view name;
  std::string_view text;
};
// L'infobulle d'une liste : comme tip, avec chaque choix sur ses lignes, après la description.
void tip(const char* title, std::string_view body, Apply apply, std::string_view unavailable,
         std::span<const ChoiceLine> choices);
// Sans titre ni repère : une phrase seule (notes, choix d'une liste).
void tip(const char* body);
inline void tip(const std::string& body) {
  tip(body.c_str());
}

}  // namespace kirari::app::play::panel
