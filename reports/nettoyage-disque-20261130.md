# Nettoyage du disque — 30 novembre 2026, 17 h (Europe/Paris)

## Résultat

- Avant reprise : environ **1,7 Gio** libres sur le volume Btrfs de 359,78 Gio.
- Après nettoyage : **13,43 Gio** libres mesurés par `btrfs filesystem usage` (14 Gio affichés par `df`).
- Mémoire partagée : environ 1,2 Go de plans TensorRT dupliqués de façon strictement identique ont été dédupliqués par liens physiques, en conservant les deux chemins et leurs justificatifs. Ceci ne compte pas dans le gain du disque.

Le disque était essentiellement encombré d'anciens résultats et constructions : `~/.codex/worktrees/kirari-165hz` contenait 39 Gio de build ignoré (environ 32,8 Gio d'extents exclusifs avant nettoyage), les trois anciens profils AJP de test d'octobre représentaient 36 Gio logiques, et le dépôt courant contenait 57 Gio de builds logiques. Les tailles logiques ne s'additionnent pas directement sur Btrfs (compression et extents partagés).

## Suppressions ciblées

- 32 anciens binaires/bibliothèques AJP du preset `build/linux-prefix-cuda-release` (19 novembre), objets Git ignorés et régénérables.
- 137 fichiers `.engine` des profils historiques `/home/ta2b/ajp-home-test/ajp/ajp/engines`, `/home/ta2b/ajp-prof-data/ajp/ajp/engines` et `/home/ta2b/ajp-repro-data/ajp/ajp/engines`. Les modèles, réglages, sidecars et autres fichiers ont été conservés.
- Six archives de paquets AJP du 20 octobre dans `ajp-release-nvidia-preview2/package` et `ajp-release-out-nvidia/package` : les répertoires extraits, sommes SHA et logs restent présents.
- Worktree Codex `kirari-165hz` : 1 134 objets/bibliothèques et 27 exécutables du build CMake `build/moteurs-preversion/linux` (21 novembre) ; cinq archives téléchargées déjà extraites dans `build/span-zml.caeXaa` (cuDNN, NCCL, ZML CUDA, NVRTC, NVJitLink). Le checkout Git reste propre et les résultats de bancs sont conservés.
- Anciens fichiers de cache du pilote NVIDIA antérieurs au 25 novembre : `~/.nv/ComputeCache`, `~/.cache/nvidia/GLCache` ; le pilote les régénérera à la demande.
- Copies locales et caches de l'ancien chantier du 21 novembre : `build/zml/mesures/verification-cpu/lib`, `build/rd-cubecl-target/debug/{build,.fingerprint}`, `build/zml/mesures/portabilite-c64/adaptivecpp/local`, `build/zml/mesures/portabilite-c64/scale/opt/scale/llvm`, `build/rd-hipify/{opt,usr}`. Sources, scripts et résultats restent ; dépendances à réinstaller si ces anciens prototypes sont repris.
- Quatre caches NuGet régénérables non-Linux : `skiasharp.nativeassets.win32`, `skiasharp.nativeassets.webassembly`, `microsoft.netcore.app.runtime.win-x64`, `microsoft.netcore.app.runtime.osx-arm64`. Aucun projet ni paramètre NuGet supprimé.
- Deux copies de médias retirées de `Téléchargements` : Slime S4E24 et Black Clover S2E05. Les deux fichiers de même nom et taille sont toujours présents sur le Bureau et n'ont pas été touchés. L'absence de suivi des accès sur `/home` (`noatime`) rend impossible la confirmation d'un usage récent uniquement par date, donc aucune autre suppression de média sur ce critère.

Les preuves de bancs actuelles, les poids et caches actifs du lecteur, les sources Git, les réglages et l'historique Codex restent intacts. Aucun instantané système supprimé, aucune modification de la configuration de Btrfs, aucun nettoyage forcé du profil utilisateur actif.

## Complément 18:30 — quota `/dev/shm`

Les échecs EDQUOT de copie dans le tmpfs ne signifiaient pas un manque de disque. Déduplication d'une **copie exacte** d'un plan GMFSS de 1 015 743 028 octets (969 Mio), dans deux profils privés terminés. Fichier `aji-v3-db84c669d030cd7083ba0d7c65d5c039a67941db2d8ed3fdd6e5cdfc8a4fdfb5.engine`, SHA `495d87e898e6dabf05a2cc9eaa05ff72adc3101d4b7a45923e5508a16aa2d1c0`, `cmp` complet et `lsof` sans propriétaire ouvert. Les deux chemins sous `/dev/shm/kirari-gmfss-fullf32-{fullcold-py_js3zj,reviewed-cold-0ow008_8}/profil/.cache/kirari/engines/` restent disponibles, inode 253128, 2 liens et sidecars inchangés. Avant déduplication : source inode 253128, mtime 08:03:39.967513753 CET ; copie inode 260051, mtime 08:26:10.771027220 CET. Cette différence historique est conservée ici ; le mtime de la copie suit désormais celui de la source. Ne jamais utiliser ces preuves historiques comme cache mutable pour un nouveau froid : cloner séparément. Espace tmpfs affiché 4,7→5,7 Gio, disque inchangé.

## Complément 18:40 — `/tmp` saturé

Une installation de test officielle échouait avec ENOSPC ; `/tmp` (tmpfs distinct) n'avait que 194 Mio libres tandis que le disque avait 13 Gio. Le test a été repris avec son propre répertoire temporaire sur disque. Pour soulager `/tmp`, 76 copies byte-identiques de `.engine` de quatre profils privés terminés ont été dédupliquées après SHA, inventaire des métadonnées, `lsof` sans fichier ouvert, `cmp` complet et lien atomique. [Inventaire avant](dedup-tmp-plans-20261130-plan.json), [reçu après](dedup-tmp-plans-20261130-result.json), 385 035 336 octets récupérés (367 Mio) ; tous les chemins, contenus, sidecars et anciennes métadonnées sont conservés dans les reçus. `/tmp` : 194→561 Mio disponibles ; aucun média, fichier source, cache utilisateur actif ou configuration système modifié. Les profils historiques ne doivent pas devenir des caches mutables sans clone préalable.
