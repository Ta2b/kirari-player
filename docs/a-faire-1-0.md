# À faire avant la 1.0

Aucune release ni étiquette sans demande de Tatoub (les releases rapides aux jalons du plan sont accordées).

- **Le plan, dans cet ordre, jusqu'à 100 % vérifié** :
  1. le chantier UI/UX (rapport d'audit du 3 décembre) ;
  2. ✓ la fin de la refonte ([ADR 0017](adr/0017-runtime-et-arborescence.md)), close le 3 décembre 2026 :
     GMFSS dans le graphe compilé (#1195), verdict sans chrono pour toutes les architectures (#1196), barre
     de construction TensorRT fidèle, construite dans le processus avec `IProgressMonitor` (#1198), Auto par
     génération NVIDIA, mesuré sur l'Ada et déduit ailleurs (#1199). Reste en fin de plan : la recalibration
     de l'Auto carte par carte ;
  3. Vulkan au niveau du natif, en GLSL (rapport « Méthode Vulkan et Slang » du 3 décembre) : les recettes
     du natif portées (Winograd vertical, poids par tuile, colle fondue, barrières différées), coopmat2 sur
     NVIDIA, autotuner et liste blanche par pilote ailleurs ; un socle sans matrices coopératives (GTX 10/16,
     RDNA 1/2, Steam Deck : Winograd, FP16 empaqueté, produit scalaire INT8, sous-groupes) ; TemporalFix et
     GMFSS sous Vulkan ; l'Auto des autres cartes ; Slang par un essai borné seulement. Mesuré sur la carte
     NVIDIA de Tatoub, seule machine. Visée (pas une obligation) : chaque réseau sous Vulkan à 1,3 fois au plus son temps CUDA
     (natif, ou TensorRT quand le natif n'existe pas), même GPU, même taille, en ABBA. Atteindre ×1,3 n'arrête
     pas le portage : toute recette du CUDA transposable est portée et mesurée, gardée si elle gagne, sinon
     notée dans `decisions.md`. Tatoub tranche une fois toutes les recettes du CUDA essayées sous Vulkan ;
     un écart qui reste, limite du pilote prouvée au profil, s'écrit dans `decisions.md` ;
  3 bis. la sortie de TensorRT, avant RC 22. Ordre décidé par Tatoub : le travail NVIDIA d'abord (les petits
     blocs de RIFE plus rapides en natif que sous TensorRT, ArtCNN natif, la référence CUDA de SPAN Performance
     à éclaircir), dont les recettes servent ensuite à RIFE et ArtCNN sous Vulkan ; le reste du point 3
     (TemporalFix, DistilDRBA, GMFSS, cartes sans matrices, tables) continue en parallèle ; le retrait de
     TensorRT lui-même (paquet, livraison) vient en dernier. Contenu : CUDA natif seul sur NVIDIA, Vulkan en secours,
     un noyau natif qui rate sur une carte est un bug à corriger (inventaire dans les fichiers du projet,
     `cuda-seul/inventaire-tensorrt.md`). Déjà fait : le mode « Toujours utiliser CUDA natif »
     (`video.always_native_cuda`) fait RIFE, DistilDRBA (toutes tailles, #1133), GMFSS et TemporalFix sans
     aucun moteur TensorRT. Le module ne lie plus TensorRT (étape 6 de l'ADR 0018). Verdict fait pour SPAN
     (`live/chain_verdict.h`) : image entière à la taille de travail contre la référence Vulkan en float
     (`gpu::kReferenceKernels`), cache par carte, pilote, module, modèle et forme, `--no-kernel-check` et case
     Avancé, allumé par défaut ; un refus envoie la chaîne sur Vulkan. Reste : le verdict de RIFE, DistilDRBA
     et TemporalFix, sa durée à froid mesurée sur la carte de Tatoub, puis le fil à part ;
     le natif par défaut dès maintenant (plus de construction TensorRT des morceaux de RIFE, plus de secours
     TensorRT de TemporalFix) ; les petits blocs de RIFE plus rapides en natif que TensorRT ; ArtCNN natif ; puis
     le CUDA natif de Turing (SPAN en `mma` m16n8k8 sans `cp.async`, et les autres réseaux vérifiés sur la RTX
     2070 Super de Tatoub ; en attendant, Turing passe par Vulkan) ; DistilDRBA en 720p garde son natif tel quel
     (1,0–1,1 ms contre 0,8 : choix du 4 décembre) ; SPAN natif sous Windows (un interrupteur et une
     qualification) ; Ampere fait (#1237, sans mesure) ; FP8 retiré partout, SPAN INT8 gardé sous Vulkan seul (#1256) ; sous Vulkan, plus de mesures de l'autotuner au chargement : tables
     pré-réglées par famille (`tune/presets.h` : trois rangs par couche, famille × pilote × candidats ×
     abaissement, voisine déduite pour Ampere, Blackwell et RDNA 3/4 ; mode sans mesure par défaut,
     `TuneMode`, et liste courte ; aucune table encore dans le dépôt : `tools/vk/presets/` les attend, à relever
     sur les cartes de Tatoub ; une famille sans table mesure comme avant), l'autotuner seulement sur demande (`--vk-autotune`,
     `TuneMode::Full`), devenu un banc qui remplit ces tables (choix par couche,
     puis les meilleures combinaisons de bout en bout) ; la garde de release refuse une
     version stable (ni bêta ni RC) dont les tables sont d'une version d'abaissement antérieure, sans test en
     CI (on les remesure sur les cartes de Tatoub) ; la méthode du réglage et du calibrage suit l'étude « Réglage automatique » (fichiers du projet,
     `cuda-seul/`) ; idée de départ : « Calibrer cette machine » part des étages que l'utilisateur coche
     (agrandissement, interpolation, TemporalFix), essaie d'abord la chaîne la plus légère qui les respecte, ne
     monte que si elle tient, et sinon propose un compromis : variantes plus légères d'abord, puis un étage
     retiré dans l'ordre TemporalFix, interpolation, agrandissement ; seuls les réseaux retenus se règlent ; l'interpolation s'essaie
     en ×2, pas sans plafond, et le coût par image créée se reporte à la cadence réelle de l'écran ; livraison du module sans paquet TensorRT ; nom affiché « Backend » (« Moteur » en
     français, comme Dolphin), choix « CUDA (NVIDIA) » et « Vulkan » ;
     Avant le code, une ADR 0018 « Sortie de TensorRT » fixe la nouvelle forme ; ce qu'elle doit trancher :
     dépôt : `kirari_backend_tensorrt` devient le backend CUDA (`EngineId`, `caps.name`, une trentaine de
     sites ; l'ancien identifiant « tensorrt » de `settings.toml` et `play.toml` se relit, avec un test) ;
     `src/gpu/nvidia/trt` et le routage par morceau vers TensorRT disparaissent ; `src/prepare` ne garde que ce
     qui sert encore (à décider : module dissous ou réduit) ; la parité s'appuie sur `src/kernels` ; les essais
     propres à TensorRT quittent `trial_options.h`. Livraison : le module CUDA ne lie que cudart (statique,
     redistribuable selon la licence CUDA, à vérifier) et pourrait entrer dans nos archives, sans téléchargement
     ni `engines-nvidia.lock` ; `trt-package.sh`, l'index NVIDIA, l'empreinte et leurs workflows partent.
     Interface : Vidéo > Moteurs devient « Backend » (« Moteur » en français) avec deux choix ; « Toujours
     utiliser CUDA natif », la barre de construction des moteurs, l'étape de téléchargement de l'assistant et
     les réglages FP8/INT8 de TensorRT partent ; chaque texte retiré quitte aussi `i18n_fr_*`. Documents :
     `moteurs.md` réécrit, CLAUDE.md, `signature-des-releases.md` ;
  4. les éclats et lumières (détection et suivi) : la mémoire par bloc est faite (`hdr-anime.md`, « Suivi des
     émetteurs ») ; la détection (pente du pourtour, étincelles isolées, plafond par plan) attend un banc
     d'images étiquetées (lumières contre surfaces blanches) tiré des épisodes de Tatoub. Un premier essai de
     pente, sans effet sur une plaque plus large que trois blocs, est gardé en patch dans les notes « Éclats et
     lumières » ;
  5. l'export (grain AV1, `grain-av1.md`) ;
  6. une relecture finale de tout : ponytail sur tout le dépôt, tests complets (ci.yml entière), code,
     textes de l'interface, commentaires et documents. Avant ponytail, la chasse aux chemins jamais pris, qu'une
     analyse statique ne voit pas (exemple : le cran Performance de l'interpolation, vivant dans le code mais
     attaché à un DistilDRBA FP8 jamais téléchargé) :
     - la couverture (gcov) des tests et de lectures réelles, pour lister le code jamais exécuté ;
     - chaque fichier, modèle, capacité ou option dont un chemin dépend, confronté à ce que l'on livre ;
     - les fonctions jamais appelées (cppcheck `unusedFunction`, avertissements du compilateur) ;
     - chaque clé de `play.toml` qui n'arrive à aucun écran du menu ni à aucune option ;
     - ce qui reste se supprime ou se justifie, puis ponytail module par module, ces listes en main, pour découper,
       factoriser et retirer les doublons.
- **Après tout le plan** (essais, à mesurer chacun, étude `analyses/astuces-temps-reel-vr-et-ailleurs.md` des
  fichiers du projet) : TemporalFix léger par écrêtage de variance, à la manière de l'anticrénelage des jeux ;
  SPAN qui ne refait que les tuiles changées d'un panoramique ; voie bon marché pour les aplats sans trait.
- **Hors du plan** : les mesures Windows (banc Windows contre Linux, mpv-AnimeJaNai en DirectML) et le
  portable RTX 4050.
- **TemporalFix** : son coût dans la calibration de l'Auto ; sous Vulkan, sa mesure puis la fusion (`temporalfix.md`).
- **Licence des LUT** : source retrouvée, aucune licence ; autorisation écrite de l'auteur à obtenir
  (`data/luts/ATTRIBUTION.md`).
- **Recette** : les scénarios qui demandent un vrai GPU, un écran HDR ou VRR se jouent sur les machines de Tatoub
  à la fin ; la CI joue les cas `[e2e]` sous lavapipe.
