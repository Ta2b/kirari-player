# Reprise de l’installation Codex sur CachyOS

Le guide joint a été installé dans `AGENTS.md`. `CLAUDE.md` est toujours son point d’entrée. Les trois skills Kirari ont passé le validateur local et les deux skills NVIDIA ont été installées sous `.agents/skills` depuis NVIDIA/TensorRT au commit `7fe18f085276e1e1dd1f872c5b6568143b31b57d`. Aucun code du lecteur ni réglage du pilote n’a été modifié.

## État vérifié le 23 novembre 2026

- Déjà utilisables dans le terminal : Codex, clangd, clang-tidy, Nsight Systems, Nsight Compute, Compute Sanitizer, FFmpeg, FFprobe et rg.
- Installés sous le compte utilisateur : Node 24.15.0, npm, uv, Ninja, RTK 1.2.1, Context Mode 2.2.2 et SuperCompress 0.5.40. RTK n’a pas de hook Kirari installé. Le marketplace Context Mode est enregistré, son plugin n’a pas été activé.
- SuperCompress est déclaré dans les MCP Codex. Sa sous-commande `plugin --help` a exécuté l’installation de son intégration. L’existence du compte lié et l’appel de compression n’ont pas été vérifiés. Aucun proxy n’a été démarré durant cette installation.
- Context7, GitHub, Figma et Product Design sont installés côté hébergé. Codex Security est disponible dans le fil. Superpowers et Linear restent à activer dans le catalogue. L’essai d’activation CLI de Superpowers a rencontré ENOSPC.
- Serena, CocoIndex avec embeddings CPU, CMake et Polygraphy avec ONNX/GraphSurgeon/ORT ont rencontré ENOSPC à l’installation, même avec le cache dans /tmp. Le paquet npm nommé `netron` ne fournit pas le visualiseur en ligne de commande. Tracy et Netron restent à installer depuis les releases officielles. L’Anti-Sycophancy destinée à Claude Code est couverte par la charte adaptée du guide.
- La sauvegarde globale Codex a été créée. Le remplacement atomique du fichier a échoué sur ENOSPC. Le niveau global constaté au départ était `medium`. La proposition reste concision globale, niveau de raisonnement `medium` global et `high` dans Kirari, sans changer de modèle ni de permissions.

## Reprise

1. L’outil officiel confirme le quota hebdomadaire utilisé à 100 %, zéro crédit de réinitialisation et une échéance le 28 novembre 2026 à 11 h 35 UTC. Aucun fournisseur alternatif n’est remonté. Suspendre selon la consigne de quota.
2. Diagnostiquer Btrfs avec accès administrateur avant de réessayer de muter le dossier personnel. `df` affiche environ 25 Gio libres dans les blocs de données, mais Btrfs ne rapporte qu’environ 1 Mio non alloué et des renommages/changements de métadonnées renvoient ENOSPC. Aucun fichier utilisateur n’a été déplacé ni supprimé. Données SSD n’était pas monté.
3. Reprendre les écritures du fichier Codex et les installations. Vérifier les MCP avec un véritable handshake. Pour Serena, choisir une base de compilation CUDA Release valide. Pour CocoIndex, limiter l’index aux sources et documentations pertinentes avant l’indexation locale. RTK est à configurer dans le projet en conservant le texte de la charte, avec les preuves GPU brutes. Activer chaque hook et plugin séparément pour repérer toute interaction.

## Ponytail et ménage demandés après l’installation

- Ajouter la skill officielle `ponytail-review` seule, dans les skills de Kirari, à un commit amont identifié. Usage à la demande en fin de PR pour la simplification. Préserver les invariants, replis et preuves GPU. Documenter dans `AGENTS.md` quand utiliser cette revue, Context7, les outils de navigation et la compression. Garder les résultats de référence GPU bruts.
- Points à examiner en priorité : `build/zml` (22 Gio), `build/lecteur-zml` (5,2 Gio), `~/.cache/kirari` (9,5 Gio), `~/.animejanai-tools` (6,1 Gio). Ces tailles sont celles de répertoires entiers, pas des volumes confirmés récupérables. Vérifier les processus, les dépendances, les modèles téléchargés, les mesures uniques et les worktrees avant de choisir les sorties régénérables. Le build CUDA Release fait 4,7 Gio et sert d’abord de référence à préserver.
- Dépôt AnimeJaNai repéré dans `~/Documents/animejanai-inference-rtx`, avec une autre copie sous `~/ajp-refs`. Aucun dossier nommé `mpv*animejanai*` trouvé dans la recherche ciblée. Classer les clones avec état Git et historique avant toute suppression. Le SSD Données n’était pas monté au relevé. Le quota hebdomadaire a été revérifié, à 100 % d’utilisation et sans crédit ni autre fournisseur proposé. Installation, édition et suppressions restent en attente.
