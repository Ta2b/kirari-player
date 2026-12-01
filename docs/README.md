# Carte des documents

Commencer par [`CLAUDE.md`](../CLAUDE.md) à la racine : le guide de reprise (ce qu'est le lecteur, où est quoi,
comment construire et tester, les pièges). Ensuite, selon le sujet :

Pour reprendre les chantiers NVIDIA et portable avec leurs mesures, leurs décisions et leurs outils, ouvrir le [guide de reprise du 1er décembre 2026](../reports/REPRISE-KIRARI-20261201.md).

## À jour (décrivent le code actuel)

| Document | Sujet |
|---|---|
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | Modules, threads, graphe des cibles, règles de dépendance |
| [`adr/`](adr/README.md) | Décisions d'architecture, une page chacune |
| [`moteurs.md`](moteurs.md) | Moteurs des réseaux : Vulkan, TensorRT, ZML, Core ML ; MIGraphX et OpenVINO retirés ; livraison de TensorRT |
| [`moteurs-portables.md`](moteurs-portables.md) | Sélection CUDA natif et TensorRT, installation de HIP, Slang, Triton et ZML, compatibilité et potentiel par système |
| [`interpolation.md`](interpolation.md) | Moteurs du mouvement : RIFE, DistilDRBA, GMFSS union (TensorRT ou ZML, expérimental) |
| [`auto-libre.md`](auto-libre.md) | Mode Auto de l'interpolation : Rapide et Stable (le § 3, mesures d'octobre 2026, est historique) |
| [`hdr-anime.md`](hdr-anime.md) | Le grade HDR anime guidé ; la sortie HDR ou SDR qui suit le système |
| [`luts.md`](luts.md) | Les LUT 3D du grade (le choix des looks n'est plus dans le menu) |
| [`ux-parametres.md`](ux-parametres.md) | Le menu des paramètres : section 0 pour le menu en vigueur (à la manière de Dolphin), le reste est l'historique du tri |
| [`classement-gpu.md`](classement-gpu.md) | Les cartes graphiques classées par puissance pour kirari, et ce que règle chaque tranche du préréglage Auto |
| [`nvidia-linux.md`](nvidia-linux.md), [`nvidia-windows.md`](nvidia-windows.md) | TensorRT et NVIDIA par système |
| [`plans-tensorrt-preconstruits.md`](plans-tensorrt-preconstruits.md) | Plans signés du paquet, import sans constructeur et fabrication locale |
| [`amd-windows.md`](amd-windows.md) | AMD et Windows : le profil RDNA4 du moteur Vulkan, D3D11VA |
| [`span-fp8-cutlass.md`](span-fp8-cutlass.md) | SPAN entier en FP8 (cran Performance, RTX 40) |
| [`span-native16.md`](span-native16.md) | SPAN par nos noyaux, le défaut sur RTX 40 et 50 : FP16, sommes f32 au cran Qualité (lot C du chantier AnimeJaNai) |
| [`zml.md`](zml.md) | Moteur ZML, préparation des runtimes, modèles vérifiés et comparaison en lecture réelle |
| [`span-bilan.md`](span-bilan.md) | Bilan du SPAN natif : fait et mesuré, pistes retenues ou écartées, plafonds et ce qui irait au-delà, ce qui reste, point de reprise |
| [`fp8-interpolation.md`](fp8-interpolation.md) | Le FP8 de RIFE et DistilDRBA ; celui de GMFSS retiré |
| [`rife-fusionne.md`](rife-fusionne.md), [`drba-fusionne.md`](drba-fusionne.md) | Réseaux coupés en moteurs TensorRT et noyaux CUDA |
| [`rife-natif.md`](rife-natif.md) | RIFE fusionné par nos noyaux, morceau par morceau à côté de TensorRT (`--rife-native`, essai) |
| [`rife-bilan.md`](rife-bilan.md) | Bilan du RIFE natif et de DistilDRBA : fait et mesuré, plafonds, ce qui reste, point de reprise ; [`rife-plafonds.md`](rife-plafonds.md) (le calcul des plafonds), [`rife-seance-pc.md`](rife-seance-pc.md) (la séance de chronométrage), [`drba-natif.md`](drba-natif.md) (DistilDRBA natif, sur le papier) |
| [`tfix-natif.md`](tfix-natif.md) | TemporalFix fusionné par nos noyaux, sans TensorRT (`--tfix-native`, essai) |
| [`gmfss-natif.md`](gmfss-natif.md) | GMFSS union par nos noyaux, GMFlow sous TensorRT : par défaut, gardé par l'essai au chargement (`--no-gmfss-native`) |
| [`gmfss-bilan.md`](gmfss-bilan.md) | Bilan du chantier GMFSS natif : mesures, pistes essayées, plafonds et leviers au-delà, budget du temps réel, reste à faire, point de reprise ; chantier en pause |
| [`gmflow-natif.md`](gmflow-natif.md) | GMFlow CUDA branché comme candidat natif. À 1080p sur le banc RTX 4070 Ti, le garde-fou de parité sélectionne encore TensorRT. |
| [`warp-lib.md`](warp-lib.md) | La bibliothèque de warp CUDA (lot E) : briques communes, colle de RIFE réécrite dessus, warp générique pour TemporalFix et les calques |
| [`rife-candidats.md`](rife-candidats.md) | RIFE 4.25 lite et 4.26 face à 4.22 lite et 4.25 : mesures sur processeur, niveaux choisis, protocole ABAB sur la RTX |
| [`signature-des-releases.md`](signature-des-releases.md) | Signer le manifeste des mises à jour ; signature des exécutables Windows et macOS |
| [`temporalfix.md`](temporalfix.md) | La stabilisation temporelle (TemporalFix, avant SPAN, TensorRT) : fenêtre de sept images, reflet aux bords, ce qui manque à Vulkan |
| [`auto-par-plan.md`](auto-par-plan.md) | L'Auto plan par plan (`--shot-plan`, essai) : DistilDRBA ou RIFE et TemporalFix choisis par plan sur le rythme lu par la pré-analyse |
| [`carte-de-la-scene.md`](carte-de-la-scene.md) | La carte de la scène par le flux optique de NVIDIA (NVOF, allumée par défaut, `--no-scene-map`) : session, ordre des files, tuiles, caméra, coupes, ce que les clients lisent |
| [`tuiles-span.md`](tuiles-span.md) | Les tuiles qui bougent : SPAN FP16 natif sur les seules tuiles dont l'entrée a bougé, jugées sur l'écart des blocs de la paire comme le lot A ; rejeu, contrôle et scintillement sur processeur des extraits du PC (par défaut, `--no-span-tiles` pour couper) |
| [`anime4k.md`](anime4k.md) | Anime4K, l'agrandissement en shaders des petites cartes ; le banc des petites cartes |
| [`banc-qualite.md`](banc-qualite.md) | Banc de qualité des réseaux contre leur référence FP32 et la vraie image, sans carte graphique |
| [`parite-windows-linux.md`](parite-windows-linux.md) | Banc de parité Windows contre Linux sur le même PC |
| [`test-utilisateurs.md`](test-utilisateurs.md) | Test avec cinq utilisateurs : tâches et grille |
| [`a-faire-1-0.md`](a-faire-1-0.md) | Ce qui reste avant la 1.0 |
| [`chantiers-en-pause.md`](chantiers-en-pause.md) | Les chantiers mis en pause par Tatoub : point d'arrêt et comment reprendre |
| [`tfix-plafonds.md`](tfix-plafonds.md) | TemporalFix en 1080p : plafond théorique de chaque couche sur la RTX 4070 Ti |
| [`phase6-a-tester.md`](phase6-a-tester.md) | Pistes d'optimisation codées, à mesurer sur une vraie carte |

## Historiques (gardés comme trace, marqués en tête)

Plans et suivis de version (`plan-v0.5.md`, `plan-v0.6.md`, `tests-v0.5-windows-macos.md`), passation et état
d'un poste (`handoff-pc.md`, `etat-windows.md`, `tests-pc.md`), audits (`audit-fonctions.md`, `audit-noms.md`,
`audit-ui.md`) et relevés datés ([`reports/`](reports/), dont le journal des chantiers et le plan du flux optique du 19 novembre 2026). Ils parlent de fonctions retirées depuis (profils,
HDR adaptatif et sa calibration, RTX HDR et TrueHDR, méthode HDR à choisir, ancien arbre du menu) : ne pas les
prendre pour l'état du code.

## Retiré, pour ne pas le chercher

| Retiré | Quand | Ce qui le remplace |
|---|---|---|
| RTX HDR, Maxine, émulation TrueHDR | ADR 0001, PR #530 | le grade HDR anime seul |
| HDR adaptatif et sa calibration | PR #530 | le grade HDR anime (lumière fixe en HDR, marge des éclats par plan en SDR) |
| Profils (Ctrl+1 à 9, profil de démarrage) | PR #531 | `play.toml` garde la dernière chaîne ; `user.toml` ne garde que `[keys]` |
| Méthode HDR (bouton, écran de l'assistant, `hdr.engine`) | PR #532 | `system_hdr` (`src/app/play/host_facts.h`) |
| Ancien arbre en cinq catégories | PR #533 | Vidéo, Audio et lecture, Général ([ADR 0012](adr/0012-lecteur-simple.md)) |
| Arbre en trois catégories | menu à la manière de Dolphin | Général, Vidéo, Audio, Langues, Export ([`ux-parametres.md`](ux-parametres.md), section 0) |
| MIGraphX, OpenVINO, Windows ML | 0.10.0 | Vulkan sur AMD et Intel |
| GMFSS Fortuna (base, fusionné, FP8, demi-flot) | 0.10.0 | RIFE ; union revenu au flot entier (niveau Élevé, novembre 2026) |
