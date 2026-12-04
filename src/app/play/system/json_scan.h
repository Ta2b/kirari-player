// Lecture minimale d'un JSON connu, sans bibliothèque : le JSON de KWin (system_peak.cpp), les réponses
// d'AniList et d'AniSkip (aniskip.h). On y cherche une clé et sa valeur, jamais un document entier ; une
// réponse inattendue donne « rien », pas une erreur.
#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>

namespace kirari::app::play {

// Le nombre qui suit « "key": » dans text (la première clé de ce nom) ; rien sans clé, ou pour null.
std::optional<double> json_number(std::string_view text, std::string_view key);

// La chaîne qui suit « "key": », sans ses guillemets ni ses échappements lus (une clé ou un code ne s'en sert
// pas) ; rien sans clé ou si la valeur n'est pas une chaîne.
std::optional<std::string_view> json_string(std::string_view text, std::string_view key);

// La même chaîne, ses échappements lus (\n, \", \uXXXX et ses paires en UTF-8) : un texte à montrer, comme
// un titre d'AniList. Rien sans clé, si la valeur n'est pas une chaîne ou si un échappement est faux.
std::optional<std::string> json_text(std::string_view text, std::string_view key);

// L'objet JSON qui contient la position at : de l'accolade ouvrante à sa fermante (les chaînes comprises) ;
// vide s'il n'y en a pas.
std::string_view json_enclosing_object(std::string_view json, std::size_t at);

// text entre guillemets, pour une requête : \", \\ et les caractères de contrôle échappés.
std::string json_quoted(std::string_view text);

}  // namespace kirari::app::play
