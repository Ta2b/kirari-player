// Outils du système : curl à des emplacements connus (le lanceur ne cherche pas dans PATH), et le
// proxy du système que curl doit prendre.
#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace kirari::app::play {

std::optional<std::filesystem::path> system_tool(std::string_view name);

// Ce que curl demande pour passer comme le système sous Windows : le proxy manuel ou celui d'un script PAC
// (détection automatique comprise, B06-08), et la révocation du certificat vérifiée au mieux
// (--ssl-revoke-best-effort) : Schannel refuse sinon toute connexion dont la révocation ne se vérifie pas
// (antivirus qui inspecte le HTTPS, OCSP bloqué ; A06-13). Sous Linux, le proxy manuel de KDE (kde_proxy).
std::vector<std::string> curl_system_args(std::string_view url = {});
// L'hôte d'une URL (« github.com » pour « https://github.com/x »), vide sans « :// » : le proxy se demande
// pour lui.
std::string url_host(std::string_view url);
// Le proxy manuel de Windows (« hôte:port », ou la valeur https= d'une liste par protocole) ; rien sans proxy
// manuel ou hors Windows. Exposé pour les tests.
std::optional<std::string> proxy_from_setting(std::string_view setting);
// Le proxy manuel réglé dans KDE (C34-12), lu dans le texte de ~/.config/kioslaverc : groupe
// [Proxy Settings], ProxyType=1, httpsProxy (sinon httpProxy), que KDE écrit « http://hôte 3128 ». Rien pour
// un autre type (aucun, script PAC, détection, variables d'environnement, que curl lit déjà). Une session KDE
// n'exporte pas ce réglage aux applications lancées du menu : sans lui, les téléchargements échoueraient
// derrière un proxy d'entreprise sous KDE, là où ils passent sous Windows. Pur.
std::optional<std::string> kde_proxy(std::string_view kioslaverc);

}  // namespace kirari::app::play
