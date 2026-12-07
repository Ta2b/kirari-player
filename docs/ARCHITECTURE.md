# Architecture

Le lecteur part des réglages de `play.toml` (`PlaySettings`, `src/app/play/settings/settings.h` ; le fichier, version 2,
suit la table de `settings_schema.cpp`, une ligne par réglage dans l'ordre du menu) : `app` en tire la
chaîne, ouvre les moteurs et lance les threads ; les autres modules exécutent ce que la chaîne leur demande. La
refonte en cours suit l'[ADR 0017](adr/0017-runtime-et-arborescence.md).

## Modules

Un dossier de `src/` = un module = une cible CMake `kirari::<nom>` (`kirari_add_module`). Le graphe est acyclique :
`app` dépend de tout, rien ne dépend de `app` ; `kernels` est une feuille.

| Module | Rôle | Thread |
|---|---|---|
| `core`, `core_types`, `core_log` | Cadence, choix des moteurs, raccourcis, fichiers ; contrats entre modules (`frame.h`, `ring.h`, `inbox.h`…) ; canaux du journal | main / aucun |
| `media`, `av` | Démultiplexage, décodage matériel, horodatage, pré-analyse des plans | source |
| `chain` | La chaîne : `plan/` décide (modèles, tailles, Auto, HDR), `run/` exécute (anneau, TemporalFix, RIFE) | onnx |
| `gpu` | Backends chargés à l'exécution : `vulkan`, `nvidia` (backend CUDA, noyaux natifs) | celui qui les appelle |
| `lower` | Représentation des réseaux ONNX pour Vulkan (import, passes, interpréteur de référence) | appelant |
| `onnx` | Découpe et réécriture des ONNX, lecture des poids des noyaux natifs, processus, SHA-256, chemins (l'ancien `prepare`, ADR 0018) | install |
| `kernels` | Spécification des noyaux et référence CPU FP32 | aucun |
| `render` | Composition libplacebo, grade, sous-titres, OSD | main |
| `audio`, `subs`, `export` | Sortie SDL3 et horloge ; libass ; encodage et mux | le leur |
| `app` | Boucle SDL3, menu, interface, threads | main |

Sous `src/gpu/nvidia` : `nets/` (un dossier par réseau : span, artcnn, rife, drba, gmfss, gmflow, tfix), `kernels/conv`
(le moteur de convolution commun, `conv_native`) et `kernels/warp`, `io/` (ingestion, anneau, export),
`sched/`, `verdict/`.

Sous `src/gpu/vulkan` : `compute/` (le socle : appareil, mémoire, pipelines, enregistrements, file), `shaders/`, et
`backend/`, rangé comme `nvidia` : `nets/` (les moteurs fondus de rife, drba, tfix), `net/` (abaissement d'un
graphe `lower` en passes, programme, poids, artefact), `tune/` (autotuner, tables pré-réglées, porte de qualité),
`io/` (ingestion, anneau, tranche, statistiques), `sched/` (file, étapes différées, horloge), `device/` (famille et
profil de la carte), `tools/`.

## Threads

Un thread se lance par `start_thread()` (`core/thread.h`) ; une exception qui s'en échappe devient `ThreadFailed`
sans emporter le processus. Chaque thread n'attend que sa boîte `Inbox`. Threads : main (SDL, interface, rendu),
source, audio, sous-titres, onnx (la chaîne GPU), et ceux des backends.

## Journal

spdlog par `kirari::core_log` : un module journalise par `log_channel("<module>")` ; `app` installe les puits
avant de lancer les threads ; un backend écrit par `BackendInit::log`.

## Règles de code

- C++23 pour l'hôte, `.cu` en C++20. Erreurs en `std::expected<T, Refusal>` ; aucune exception ne traverse un
  module. Aucun global mutable. Aucun `getenv` (option : `play.toml` ou ligne de commande).
- Tests Catch2, un exécutable par module (`tests/unit/<module>`), sous ASan, UBSan et TSan.
- Code repris d'un autre dépôt : dépôt et commit en tête de fichier, un test de parité avant de le modifier.
- Les règles vérifiées par la CI sont dans `CLAUDE.md`.
