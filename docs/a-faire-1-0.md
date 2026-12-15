# À faire avant la 1.0

Aucune release ni étiquette sans demande de Tatoub (les releases rapides aux jalons du plan sont accordées).

- **Le plan, dans cet ordre, jusqu'à 100 % vérifié** :
  1. ✓ le chantier UI/UX : la liste de l'audit du 3 décembre (fichiers du projet, `ux-audit/liste-complete.md`)
     faite ou écartée point par point ; les lots du chantier « anime » (`chantier-interface/CHANTIER.md`) 0 à 5,
     7 à 9 et 11 fusionnés (barre, carte de fin, génériques, sous-titres calés et répliques, captures, HDR de
     Windows, couleur d'accent et animations, Discord, AniList et MAL, défilement). Les lots 6 et 10 sont hors du
     plan pour l'instant (choix de Tatoub, 9 décembre) ; l'essai d'AniList et MAL avec ses comptes se fait à la
     fin, avec la recette ;
  2. ✓ la fin de la refonte ([ADR 0017](adr/0017-runtime-et-arborescence.md)), close le 3 décembre 2026 :
     GMFSS dans le graphe compilé (#1195), verdict sans chrono pour toutes les architectures (#1196), barre
     de construction TensorRT fidèle (#1198, retirée depuis avec TensorRT), Auto par
     génération NVIDIA, mesuré sur l'Ada et déduit ailleurs (#1199). Reste en fin de plan : la recalibration
     de l'Auto carte par carte. Faite sur la RTX 4070 Ti (15 décembre, `interpolation.md`) : la calibration
     mesure ce que l'Auto joue, ArtCNN compris sans matrices (#1491), CUDA tient la chaîne de Qualité en
     1080p avec la stabilisation pleine taille ; Vulkan en 720p, « Check the kernels » décochée (SPAN en
     sommes float, 26,6 ms au lieu de 15,4) ; restent la RX 6500 et la Radeon 860M ;
  3. Vulkan au niveau du natif, en GLSL (rapport « Méthode Vulkan et Slang » du 3 décembre) : les recettes
     du natif portées (Winograd vertical, poids par tuile, colle fondue, barrières différées), coopmat2 sur
     NVIDIA, autotuner et liste blanche par pilote ailleurs ; un socle sans matrices coopératives (GTX 10/16,
     RDNA 1/2, Steam Deck : Winograd, FP16 empaqueté, produit scalaire INT8, sous-groupes) ; TemporalFix et
     GMFSS sous Vulkan ; l'Auto des autres cartes ; Slang par un essai borné seulement. Mesuré sur la carte
     NVIDIA de Tatoub, seule machine. Visée (pas une obligation) : chaque réseau sous Vulkan à 1,3 fois au plus son temps CUDA
     (natif), même GPU, même taille, en ABBA. Atteindre ×1,3 n'arrête
     pas le portage : toute recette du CUDA transposable est portée et mesurée, gardée si elle gagne, sinon
     notée dans `decisions.md`. Tatoub tranche une fois toutes les recettes du CUDA essayées sous Vulkan ;
     un écart qui reste, limite du pilote prouvée au profil, s'écrit dans `decisions.md`. Fait (#1364) : C2,
     C3 et C8 en essais mesurés (SPAN −10 à −47 %, `moteurs.md`), mémoire de l'autotune 37 → 1,6 Gio, gel de
     DistilDRBA en HDR corrigé (0 sur 7 passes, contre 8 sur 22) ; recettes par défaut depuis (#1369), et
     DistilDRBA ×2 + SPAN + TemporalFix ne tient pas le temps réel sous Vulkan (19 sources/s pour 23,976),
     avec un compte « en mouvement » qui bascule entre 0,2 et 45 i/s pour le même travail. Reste dans ce
     point, sur les cartes à matrices (choix de Tatoub, 13 décembre) : SPAN AnimeJaNai encore, puis RIFE, laissé
     de côté jusqu'ici ; le travail porte sur RIFE 4.25, et 4.22 lite reprend ses recettes (mêmes blocs, moins de
     canaux), autotune refait ;
  3 bis. la sortie de TensorRT ([ADR 0018](adr/0018-sortie-de-tensorrt.md)), avant RC 22 : CUDA natif seul sur
     NVIDIA, Vulkan en secours ; un noyau natif qui rate sur une carte est un bug à corriger. Étapes de l'ADR :
     - ✓ 1, verdict des noyaux (#1285) : SPAN seul, à l'ouverture, contre la référence Vulkan ; un refus envoie
       la chaîne sur Vulkan (écarts dans l'ADR) ;
     - ✓ 2, petits blocs de RIFE : le natif est seul depuis l'étape 5 ; l'ABBA contre TensorRT est sans objet
       depuis son retrait ;
       DistilDRBA 720p garde son natif tel quel (1,0–1,1 ms contre 0,8 : choix du 4 décembre) ;
     - ✓ 3, ArtCNN natif (non mesuré) ;
     - ✓ 4, SPAN natif sur Ampere (#1237, sans mesure) et Turing (variante sm 7.5, justesse vérifiée sur l'Ada,
       vitesse à mesurer sur la RTX 2070 Super) ; SPAN FP16 natif construit sous Windows (non mesuré) ;
     - ✓ 5, natif par défaut : plus de moteur TensorRT pour RIFE ni de secours TensorRT pour TemporalFix ; FP8
       retiré partout, SPAN INT8 gardé sous Vulkan seul (#1256) ;
     - ✓ 6, module sans TensorRT (#1284) ;
     - ✓ 7, module CUDA livré dans les archives Linux et Windows ; paquets `trt-*`, empreinte, `engines.lock`,
       index `engines-nvidia.lock`, fichiers `nvidia-vendor`, `trt-package.yml` et veille `nvidia` retirés (#1287) ;
     - ✓ 8, renommage en `kirari_backend_cuda`, `EngineId::Cuda`, canal `cuda` ; « tensorrt » relu dans
       `settings.toml` (#1288, #1289) ; case « Always use native CUDA » retirée, interface en CUDA (#1290) ;
     - ✓ 9, la construction TensorRT quitte `src/prepare` (#1291), qui devient `src/onnx` : découpes ONNX,
       lecteurs de poids et utilitaires, testés sur la CI sans GPU (choix de Tatoub au lieu des déplacements de
       l'ADR, qui auraient mis les lecteurs de poids dans un module construit seulement avec CUDA) ;
     - ✓ 10, documents (`moteurs.md`, GUIDE.md, `signature-des-releases.md`, statut de l'ADR).

     RIFE, DistilDRBA, TemporalFix et GMFSS sont jugés contre la référence Vulkan par les tests cachés
     `parite_croisee` (`tests/unit/backend_cuda/cross_parity_*`, 40 dB et 25 dB par tuile), passés sur la RTX 4070 Ti
     le 9 décembre (`ctest -L parite` : 2067 assertions en 4 cas, nœuds natifs 7682 en 14 cas). La page « Moteur » à deux choix (CUDA, Vulkan) est dans
     Vidéo > Général (`settings_engines.cpp`).

     Point 7 (choix de Tatoub, 14 décembre : on ne reviendra pas sur TensorRT) : verdict mesuré à froid sur la
     RTX 4070 Ti le 15 décembre, 1,07 s en 1080p et 0,72 s en 720p, sous le seuil de 2 s : il reste à l'ouverture
     (ADR 0018, Écarts) ; commentaires du backend CUDA qui parlaient encore de TensorRT corrigés ; ci.yml
     entière verte sur main le 15 décembre (18 jobs, run 49656219680) ; v0.13.0-rc.48 publiée. Reste : les vérifications
     de Tatoub sur ses cartes (RTX 4070 Ti et 2070 Super, Linux et Windows : installation neuve et mise à jour depuis la
     version d'avant, taille des archives, témoin).

     Sous Vulkan, tables pré-réglées par famille (`tune/presets.h` : trois rangs par couche, famille × pilote ×
     candidats × abaissement, voisine déduite pour Ampere, Blackwell et RDNA 3/4) ; la table Ada tirée du cache de
     la RTX 4070 Ti (50 couches) ; aucune mesure au chargement, une couche inconnue prend le choix déduit de sa
     famille (`tune/deduced.h`, choix de Tatoub : ni attente ni campagne de mesures) ;
     `--vk-autotune`, le banc qui remplit ces tables, remesure tout ; la garde de release refuse une version
     stable dont les tables sont d'une version d'abaissement antérieure, sans test en CI.

     La méthode du réglage et du calibrage suit l'étude « Réglage automatique » (fichiers du projet,
     `cuda-seul/`) ; idée de départ : « Calibrer cette machine » part des étages que l'utilisateur coche
     (agrandissement, interpolation, TemporalFix), essaie d'abord la chaîne la plus légère qui les respecte, ne
     monte que si elle tient, et sinon propose un compromis : variantes plus légères d'abord, puis un étage
     retiré dans l'ordre TemporalFix, interpolation, agrandissement ; seuls les réseaux retenus se règlent ;
     l'interpolation s'essaie en ×2, pas sans plafond, et le coût par image créée se reporte à la cadence réelle
     de l'écran ;
  4. ✓ les éclats et lumières : détecteur multi-échelle refait de zéro sur pyramide gaussienne lisse sans grille
     8 × 8 ni mémoire temporelle (`anime-hdr-anime.hook` + montée à teinte gardée dans `anime-hdr-black.hook`,
     `hdr-anime.md`), +0,028 ms en 4K (RTX 4070 Ti), tests GPU (`tests/unit/render/emitters_gpu_test.cpp`), validé
     visuellement sur 31 extraits ; réglage « Lumières vives » dans Vidéo > Image, `--no-emitters` et
     `--debug --emitters-mask` en ligne de commande ;
  5. l'export (grain AV1, `grain-av1.md`) : le puits CUDA laisse au rendu une source AV1 grainée (#1361) ; coût
     du grain mesuré (`grain-av1.md`) ;
  6. une relecture finale de tout : revue de tout le dépôt, tests complets (ci.yml entière), code,
     textes de l'interface, commentaires et documents. Avant cette revue, la chasse aux chemins jamais pris, qu'une
     analyse statique ne voit pas :
     - ✓ les fonctions jamais liées (liste du 4 décembre, `--gc-sections` ; avant elle, les membres d'archive
       jamais tirés : `core/inflate` et `reserve_policy`) : cinq retirées (`decisions.md`). Restent, justifiées :
       les fonctions en ligne ou `constexpr` que le compilateur a fondues dans leurs appelants (`builder_error`,
       `error_family`, `default_grade_values`, les mesures de `panel_style.h`, `tfix_level_scale`, `vrr_state`) ;
       les accès d'essai à un état global ou à une image (`clear_report_facts`, `crash_stage`,
       `Demuxer::fail_reads`, `av_frame_of`, `identity_lut`) ; les tables que leur test confronte à leur usage
       (`setting_keys` et `setting_differs` pour l'aller-retour de `play.toml`, `video_mime_types` pour la fiche
       `.desktop`) ; `emitter_over_surface` et `emitter_level`, le calcul de `anime-hdr-black.hook` tenu en C++
       pour que le test B41-01 le juge sur les sorties réelles de `output_tune` ; les références de
       `kernels/ref`. Les six autres de la liste étaient déjà partis ;
     - ✓ les clés de `play.toml` : aucune morte, chacune a son écran ou un lecteur dans la chaîne. Trois n'ont ni
       écran ni option, réglables seulement à la main dans `play.toml` : `interpolation.rife_fused`,
       `interpolation.drba_fused` et `interpolation.warp_order` (le défaut vaut partout, dit le menu) : retirées,
       un ancien fichier se relit, clés ignorées ;
     - ✓ les options et capacités confrontées à ce que l'on livre (`fetch-models.sh`, `models-production.txt`) :
       le cran Performance de l'interpolation et ses DistilDRBA FP8 étaient déjà retirés (ADR 0018) ; chaque
       modèle nommé par le code est au paquet ; `BackendCaps::needs_host_sync`, qu'aucun module ne posait,
       retirée. Les options qui nomment un fichier (`--model`, `--rife-model`, `--gmfss-dir`)
       prennent un modèle du paquet ou celui qu'on leur donne ;
     - ✓ la couverture (gcov) des tests et de trois lectures réelles : 76,0 % des lignes, le code jamais exécuté
       listé (`relecture/couverture-14-decembre.md` des fichiers du projet) ;
     - ✓ l'audit ponytail (demande de Tatoub, 13 décembre ; `relecture/audit-ponytail-14-decembre.md`) : vingt
       constats ; corrigés (PR 1426 à 1431, 1433 à 1450) le repli CUDA → Vulkan du verdict, la liste blanche de
       la mesure de l'entrelacé, les plafonds de tests sautés qui bloquaient la release complète, les fichiers de
       l'utilisateur réécrits sur une lecture ratée, le gel du calage des sous-titres, du code mort, la copie
       audio de l'export arrêtée à la première erreur, la purge des morceaux de RIFE et TemporalFix, le passage
       du décodeur matériel au logiciel et la découpe de TemporalFix testés, le cache des moteurs fusionnés, la
       clé du verdict, les doublons, la double lecture des artefacts Vulkan et leur somme (xxHash64), les
       dépendances Linux reclonées, les empreintes de l'image de CI ; restent ouverts le flux de
       `check-pr-mesure.sh` et la portée des secrets Azure (décisions de Tatoub) ;
     - ✓ la revue module par module (15 décembre, PR 1479 à 1490) : les utilitaires écrits plusieurs fois
       rejoints (fichier binaire entier, découpe et entier strict, heure Unix, instant monotone, empreinte
       SHA-256, attributs ONNX, poignées FFmpeg, manifestes et leurs chargeurs, accès aux tenseurs CUDA, clé
       d'artefact, demi-flottants par paires), `check-utilities.sh` refuse une nouvelle copie ; la tête
       planaire, l'anneau et les jonctions de GMFSS retirés (`decisions.md`) ; la CI complète revenue au vert
       (tsan : les balayages de variantes relâchent leurs pipelines). Laissés, trop petits pour un en-tête
       commun : les `grid_for` des lancements CUDA (chacun son bloc), `pair_bits` de GMFSS, le crochet du grain
       et du flash ; les commentaires du backend CUDA qui nomment encore TensorRT vont au point 7 ;
  7. tout à la fin, après la relecture, les audits et la recalibration de l'Auto : les vérifications restantes
     de la sortie de TensorRT (point 3 bis).
- **Rapide presque plein** (à mesurer) : montrer la source plutôt qu'un instant voisin quand le GPU sature ;
  sous Vulkan, stabilisation pleine taille et 1080p, Rapide tombe à 30 i/s en combat là où le ×2 fixe tient 48
  (`interpolation.md`).
- **Après tout le plan** (essais, à mesurer chacun, étude `analyses/astuces-temps-reel-vr-et-ailleurs.md` des
  fichiers du projet) : TemporalFix léger par écrêtage de variance, à la manière de l'anticrénelage des jeux ;
  SPAN qui ne refait que les tuiles changées d'un panoramique ; voie bon marché pour les aplats sans trait.
- **Hors du plan** : les mesures Windows (banc Windows contre Linux, mpv-AnimeJaNai en DirectML) et le
  portable RTX 4050.
- **TemporalFix** : son coût dans la calibration de l'Auto est mesuré (la calibration joue la stabilisation
  de l'utilisateur, `interpolation.md`) ; sous Vulkan, la fusion (`temporalfix.md`).
- **Licence des LUT** : source retrouvée, aucune licence ; autorisation écrite de l'auteur à obtenir
  (`data/luts/ATTRIBUTION.md`). Elle bloque aussi la signature Windows par SignPath
  (`signature-des-releases.md`).
- **Décisions d'audit qui attendent Tatoub** : la netteté avant linéarisation en HDR (Q7, à l'œil aux mêmes PTS)
  et les essais du registre qui échoient le 22 et le 31 décembre (Q8 : séance ABBA groupée sur la 4070 Ti, sinon
  suppression à la date).
- **Code mort retiré (décembre)** : la queue composée de GMFSS, son banc des convolutions et ses essais inertes
  (`kBackendAbi` 75), puis RIFE 4.26 et 4.25 lite (un ancien `play.toml` retombe sur 4.25 et 4.22 lite), puis la
  tête planaire, l'anneau planaire et les jonctions de GMFSS (`JOIN_PHASES`), que rien n'activait plus.
- **Recette** : les scénarios qui demandent un vrai GPU, un écran HDR ou VRR se jouent sur les machines de Tatoub
  à la fin ; la CI joue les cas `[e2e]` sous lavapipe.
