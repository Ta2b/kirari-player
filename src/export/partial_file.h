// Le fichier temporaire d'un export et le ménage des exports interrompus (P3.88). L'export écrit dans un
// fichier caché à côté de sa destination, renommé à la fin ; un plantage ou une coupure le laisse derrière
// lui, et le prochain export dans ce dossier le retire. Le nom donné et le nom reconnu vivent ici ensemble :
// ils s'étaient séparés, et plus aucun temporaire n'était retiré.
#pragma once

#include <chrono>
#include <filesystem>

namespace kirari::exporter {

// Un nom neuf dans le dossier de `output` (« .kirari-export-<horloge>-<rang>.partial ») : caché, unique dans
// le processus, et reconnu par is_partial_file.
std::filesystem::path partial_path_for(const std::filesystem::path& output);

// Vrai pour un temporaire d'export : un nom de partial_path_for, ou celui des versions qui écrivaient
// « <destination>.partial » à côté d'un nom proposé par le lecteur (« [kirari … »).
bool is_partial_file(const std::filesystem::path& path);

// Retire du dossier les temporaires d'export écrits il y a plus de `age` ; rend leur nombre. Un fichier qui
// n'est pas un temporaire d'export n'est jamais touché.
int purge_stale_partials(const std::filesystem::path& dir, std::chrono::hours age = std::chrono::hours(24));

}  // namespace kirari::exporter
