# Inventaire public et contrôles d'archives — 30/11/2026

Décision produit : Vulkan embarqué, un seul moteur NVIDIA TensorRT/CUDA à la demande, quatre modèles d'interpolation publics. Aucun ZML, Slang, Triton ou ONNX de recherche dans les paquets publics. Le code et les données de recherche ne sont pas effacés de leurs branches/fixtures par cette recette.

## Inventaire

`tools/release/models-production.txt` définit 16 graphes et 8 notices : 4 SPAN + 2 ArtCNN, RIFE 4.25 et 4.22 Lite, DistilDRBA v2 Lite entier et demi-flot, les trois graphes GMFSS (pair, pair demi-flot, fusion) et les trois TemporalFix. Les 4 modèles d'interpolation utilisateur ne correspondent pas à 4 fichiers ONNX. Les anciens RIFE 4.26 et 4.25 Lite ne sont plus téléchargés dans la recette publique ni sélectionnés automatiquement ; les fixtures de recherche/CLI explicite restent disponibles et les anciens réglages trouvent un repli public.

Les notices MIT sont complètes : Practical-RIFE © 2021 hzwer, blob officiel `d6c5c55f0fb8dd177b19e59993cf7da4ef010931` ; DistilDRBA © 2025 neko, commit source épinglé `db51bdeb452685cba9aee227c6dba42e67753b55`, LICENSE blob `059b4143b31c8ecf4f80c99fb6fc20541015f15b`, texte MIT vérifié. Notices ArtCNN, GMFSS/IFNet/GMFlow et TemporalFix conservées.

## Preuves locales

- RED scripts agent : option production/inventaire absents, puis nouvelles entrées engine/vendor et bibliothèques NVIDIA étrangères acceptées. GREEN 7/7 Python et suite scripts complète, Bash/PowerShell/YAML contrôlés. Les checks archives vérifient Linux TAR/AppImage extraite, Windows ZIP/installation dans dossier neuf, y compris le mode release rapide sans lancement du lecteur. macOS optionnel utilise également la recette production (aucune qualification matérielle macOS revendiquée).
- RED C++ parent : `production-models-20261129/red-core.log` 9/18 échecs, archive extra 1/4, repli RIFE public 2/5. GREEN core 234/234 (16 cas), archive 24/24, repli 5/5, i18n 5250/5250 (10 cas). La sélection Catch large `[install]` avait explicitement inclus le test réseau caché `.vendor` lancé sans son dossier de lock (un seul échec de précondition, 6082 autres assertions passent) ; le test ordinaire CTest exclut ce test volontairement externe. L'acquisition réelle du constructeur .deb et les empreintes des huit membres du runtime Ada ont été vérifiées séparément.
- Revue indépendante : P1 fermeture des IDs et plateformes de l'index signé (seul TensorRT téléchargé ; Vulkan embarqué), P2 rejet de bibliothèques NVIDIA indirectes dans la base, inventaire release rapide et Mac. Tous corrigés v2, aucun P0/P1 résiduel statique. Microdelta v3 retire une duplication de contrôle de présence du module : CCN install_steps 25/130 vs baseline 25/131, mêmes codes de refus/nettoyage, aucun seuil modifié. Règles exactes v6 vertes (`static-rules-v6.log`).
- Full local raw C v2 : 2673 ordinaires, 6 skips, zéro échec ; 17 groupes matériels, 2 skips, zéro échec. `builder-production-final-20261130` (session90160). Dernière microdelta v3 à tester séparément ; aucun paquet ni release publié au moment de cette note.

## Qualification attendue

Construire et inspecter **les artefacts exacts** du commit intégré : CI complète, paquet TensorRT Linux direct sans publication, base Linux/AppImage sans tag, Windows ZIP/installateur et TensorRT sans tag (licences CUDA/TRT acceptées par Tatoub). Les contrôles synthétiques locaux ne remplacent pas ces archives. Le binaire Linux cloud lié au SDK épinglé doit être testé sur l'RTX avec les huit fichiers du lock rehashés (`pinned-runtime-fixture-20261130`). Windows GPU, Ampere et Blackwell restent distincts, non qualifiés par une compilation CI seule.
