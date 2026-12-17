# 0017 — Runtime et arborescence de la refonte

Statut : accepté (1er décembre 2026), amendé par l'[ADR 0018](0018-sortie-de-tensorrt.md) (sortie de TensorRT).
Remplace, pour l'organisation de `src/gpu`, `src/kernels` et de la chaîne du lecteur, les décisions dispersées
dans les documents de chaque réseau. Inventaire de départ : inventaire du 1er décembre (hors dépôt).

## Contexte

En deux mois, chaque réseau (SPAN, RIFE, DistilDRBA, TemporalFix, GMFSS, GMFlow) a reçu son chemin natif, écrit pour
lui : neuf familles de convolutions, sept ingestions, quatre warps, six réductions, sept essais au chargement, 66
options d'essai. Le backend CUDA compte 209 fichiers (52 000 lignes avec `src/kernels`), dont 15 n'ont lancé aucun
noyau dans les 21 captures nsys du 1er décembre. La chaîne du lecteur (`src/app/play/chain_*`, `upscale_*`,
`auto_*`) mêle les décisions (quel réseau, quelle taille, quelle cadence) et leur exécution.

Les chaînes à base de VapourSynth séparent nettement trois étages : le lecteur joue, VapourSynth porte le graphe,
vs-mlrt fait l'inférence ; leurs chaînes sont déclaratives (conditions de taille et de cadence) et leurs moteurs se
mettent en cache sous une clé complète. On reprend cette séparation et ces deux idées. On va plus loin là où
VapourSynth limite : un seul
graphe GPU du décodage à l'affichage, sans recopie entre filtres ; un plan déduit de la source et de la carte, sans
profil ; des noyaux natifs jugés au chargement sans TensorRT ; une cadence pensée pour l'interpolation en direct.

## Décision

### 1. Quatre étages, des dépendances qui ne descendent que dans un sens

```
app/play  →  chain  →  gpu (interface)  →  gpu/nvidia, gpu/vulkan  →  lower (neutre, sans GPU)
                                            gpu/nvidia/kernels (exécution CUDA de ce que lower décrit)
kernels (références processeur) : tests seulement
```

`check-module-graph.py` garde déjà l'absence de cycle ; chaque nouveau dossier est un module CMake qu'il vérifie.

### 2. Arborescence

```
src/
  core/            types, horloge, cadence de base, chemins, écriture atomique (inchangé)
  media/ av/ audio/ subs/ render/ export/ prepare/   (inchangés par cette ADR)
  chain/
    plan/          décisions pures, sans GPU, testées sans carte : ce que la source demande (source_fit),
                   la taille de travail, le choix des réseaux et du moteur de chaque nœud par architecture,
                   l'Auto (auto_config, motion_model), la grille de cadence (free_grid, steady)
    run/           l'exécution du plan image par image : étapes d'agrandissement et d'interpolation
                   (upscale_*), fenêtre temporelle, anneau, garde de mouvement, retraits
  gpu/             l'interface des moteurs (backend.h, tensor.h, kernel_ops.h) ; rien d'exécutable
    nvidia/        (ex gpu/cuda/backend) le backend chargé à l'exécution
      backend.*    point d'entrée, une seule classe, sans calcul
      sched/       flux par voie, événements, minutage, retraits différés : un seul ordonnanceur
      io/          ingestion (filtre, débandage, réduction), écriture vers l'anneau, YUV d'export
      verdict/     le contrôle au chargement, unique : natif contre référence processeur, cache par identité
      nets/        l'assemblage de chaque réseau à partir de kernels/ (décrit par lower/ à terme) : span/ rife/ drba/ tfix/ gmfss/ gmflow/
      trt/         TensorRT : construction, chargement, cache des moteurs ; repli hors Ada et oracle des tests
      kernels/     l'exécution CUDA des calculs communs, une seule version de chacun :
        conv/      directe, Winograd F(2,3), transposée, groupée ; sommes f16 ou f32 ; épilogues fondus
        layout/    NHWC f16 de bout en bout, regroupement, DepthToSpace, conversions
        warp/      échantillonnage bilinéaire et Catmull-Rom, warp exact, champ de poses
        reduce/    différences, statistiques, maximum, histogrammes ; relecture hôte asynchrone commune
    vulkan/        (inchangé dans un premier temps)
  lower/           (ex gpu/ir, sans CUDA ni Vulkan, testé sur processeur) : lecture ONNX, IR, passes (fusion
                   conv + épilogue, disposition, unshuffle, DepthToSpace, quantification), plan mémoire,
                   interpréteur ; cible : la description d'un nœud et le choix des tuiles, que gpu/nvidia/kernels
                   exécute. Vulkan et prepare s'en servent déjà ; nets/ s'y branche pendant la migration.
  kernels/         références processeur en double : la vérité des tests de parité (à renommer `reference/`
                   pour ne pas le confondre avec gpu/nvidia/kernels)
tools/bench/       les bancs sortis de src (span_tile_bench, rife_native_bench, dérivation FP8)
```

Deux moitiés : ce qui ne dépend d'aucun GPU (lire le graphe, reconnaître les motifs, décrire un nœud, choisir les
tuiles) va dans `lower/`, testable sans carte ; l'exécution CUDA va dans `gpu/nvidia/kernels/`. Aujourd'hui, les
réseaux natifs CUDA décrivent leurs couches à la main dans chaque `nets/` : les faire passer par `lower/` est une
cible de la migration, pas un préalable. La porte reste ouverte à Vulkan sans rien coder pour lui.

### 3. Les interfaces

- **Nœud** : un calcul nommé (`span.bloc3`, `warp.poses.flot`), ses tenseurs d'entrée et de sortie (NHWC f16 sauf
  exception écrite), `enqueue(flux)`, et l'identifiant de sa référence processeur. La parité par nœud
  (`node_parity.h`, `ctest -L parite`) teste chaque nœud.
- **Réseau** : une suite de nœuds assemblée dans `nets/<réseau>` ; chaque nœud est natif ou TensorRT.
- **Moteur par architecture** : natif par défaut sur Ada (sm 8.9) seulement ; RTX 20, 30 et 50 gardent TensorRT
  par défaut, le natif y est une option explicite. À vitesse et image égales le natif gagne (pas de construction
  de moteur au premier lancement) ; TensorRT ne reste par défaut que s'il bat le natif d'au moins 10 % sur trois
  séries ABBA. Pas de variante RTX 20 sans `cp.async`, pas de location de cartes.
- **Verdict** : un seul mécanisme remplace les sept essais. Il compare la sortie native à la référence processeur
  sur une petite image (comme SPAN natif aujourd'hui) ou à des sorties de référence livrées avec le modèle ; jamais
  à TensorRT, pour ne pas construire de moteur. Refus : TensorRT prend le relais et le journal dit pourquoi. Le
  verdict se garde par identité (carte, pilote, version des noyaux, forme).
- **Réglage** : le choix par couche (tuile, directe ou Winograd, sommes) se fait sur la carte au premier lancement,
  borné en temps (cible : moins de 2 s pour une chaîne ; au-delà, des tables par génération figées servent de
  repli), se garde avec le verdict et ne se rejoue que si l'identité change.
- **Ordonnanceur** : le seul endroit qui crée flux et événements, mesure le temps et diffère les libérations.

### 4. Règles de calcul

- Winograd F(2,3) par défaut pour les convolutions 3×3 au pas 1 quand le réglage le trouve plus rapide ; jamais
  F(4,3) en f16 (précision).
- Épilogues fondus par défaut (activation, addition, regroupement, conversion) ; une passe séparée se justifie par
  une mesure (registres, mémoire partagée).
- NHWC f16 de bout en bout ; une conversion de disposition est un défaut à supprimer, pas une étape.

### 5. Options d'essai

Un registre unique (un fichier) liste chaque option d'essai avec sa date d'arrivée, sa mesure et sa date
d'expiration ; la CI échoue sur une option expirée. À l'expiration : défaut, réglage du menu ou suppression. Une
option retirée laisse un ancien `play.toml` et une ancienne ligne de commande lisibles (avertissement dans le
journal), avec un test qui relit un ancien fichier.

### 6. Écriture du code

Français ; une tête de fichier qui dit le rôle et la référence (papier, réseau, mesure) ; des commentaires sur le
pourquoi, pas sur le quoi ; des sections nommées dans l'ordre de lecture ; `clang-format-20` fait foi ; une
responsabilité par fichier, sans limite de longueur.

### 7. Infrastructure

- **Construction** : une seule image de construction (Linux, CUDA, TensorRT, dépendances) pour la CI et les postes ;
  la même recette produit `linux-release`.
- **Workflows** : 16 → 12. `veille.yml` regroupe deps-watch, vendor-watch, resign-manifest, CodeQL et fuzz, une tâche
  par job ; CodeQL et fuzz restent à la main. La famille de release garde ses fichiers (`release.yml` et
  `release-rapide.yml` en entrées, `release-guard.yml`, `release-linux.yml`, `release-windows.yml`,
  `trt-package.yml`, `release-macos.yml` en sommeil) : chacun est un workflow réutilisable à une seule
  responsabilité, et aucun ne se vérifie sans release ; les fondre ne gagnerait qu'un risque sur la prochaine
  release (révisé le 1er décembre 2026, première cible : 6). Restent `rules.yml`, `ci.yml`, `qualite.yml` et
  `export-interpolation-models.yml` jusqu'à ce que l'export des modèles passe dans `tools/`.
- **GPU en CI** : un runner auto-hébergé, seulement en `workflow_dispatch` ou `schedule`, jamais sur `pull_request`
  (dépôt public : un fork ne doit jamais exécuter de code sur le poste).
- **Témoin** : captures nsys des quatre chaînes types (SPAN + RIFE, SPAN + TemporalFix + DistilDRBA, GMFSS,
  export) sur les clips de `tools/bench/clips.toml`, rejouées à la fin de chaque étape : ni temps ni image ne
  changent sans que la PR le dise.
- **Postes** : `~/kirari/{wt,build,rapports}` (arbres de travail, constructions, rapports hors dépôt).

### 8. Cibles du plan (sans calendrier, amendées le 1er décembre 2026 après mesure)

Les mesures M1 à M4 (annexe) ont tranché quatre questions.

- **Compiler une chaîne** veut dire figer, pour chaque combinaison recommandée, la disposition (NHWC f16 de bout
  en bout, sans conversion entre réseaux), les bords fusionnés et les réglages par couche. Les combinaisons
  visées : SPAN Équilibre + TemporalFix moyen + RIFE 4.25, et pour les petites cartes SPAN Performance +
  TemporalFix bas + DistilDRBA. GMFSS y entre à sa migration, la dernière (§10). Deux voies sont
  écartées comme pilier :
  - un moteur TensorRT unique, impossible avec les coupes, les dessins tenus et le nombre d'instants variable ;
  - un graphe CUDA par image, qui ne gagnerait que 0,15 % de temps GPU. Il reste possible pour soulager l'hôte.
- **Des bords fusionnés** (`io/` et `kernels/`) : le NV12 lu par la première convolution, la fin du réseau écrite
  directement dans l'anneau.
- **Une carte des changements partagée** (`chain/run`), calculée une fois sur l'image brute. Les tuiles exactes
  (halo complet, seuil 0) sont écartées : 97 % des tuiles changent d'une image à l'autre. Les tuiles approchées
  qui existent (seuil 0,70 niveau) se rallument derrière TemporalFix, qui ne rend pas l'image plus « sale », et
  se mesurent sur les dialogues.
- **Un calcul en avance à budget glissant** (`chain/plan` et `sched/`), planifié sur le coût de la chaîne
  entière. La réserve d'avance se place avant l'interpolation seulement. Non compressée, elle tient en entrées
  de SPAN ou en sorties RGB10A2 sur 2 s au plus ; au-delà, elle est compressée sans perte par l'encodeur
  matériel (§9, à mesurer : M6). Jamais sur les images interpolées, qui dépendent des instants de l'écran.
- **Exécution en profondeur** (plusieurs couches par tuile en mémoire partagée ou L2) : écartée. Le gain estimé
  sur SPAN est de 15 à 25 %, sous le seuil de 25 % fixé pour engager un prototype.
- **Premier chantier natif après les fondations** : TemporalFix. `conf_kernel` passe sur les tenseurs et la
  conversion `nchwTonhwc` disparaît (environ 3 ms par image, déduit du profil).
- **Témoin** : GMFSS n'est pas déterministe d'une passe à l'autre (additions atomiques du splatting). Son témoin
  se juge au PSNR, les autres chaînes à l'empreinte.

### 9. Points d'accroche des fonctions à venir (ajouté le 1er décembre 2026)

Le plan de refonte retient des fonctions qui viendront après les fondations : rendu en avance dans une réserve
compressée, qualité choisie d'après cette réserve, voie d'échéance isolée, secours par reprojection, grain séparé
puis resynthétisé, travail réduit aux tuiles faciles ou changées, natif compilé à la volée, mémoire de série. La
refonte ne les code pas. Elle leur laisse une place : chaque point d'accroche ci-dessous est une donnée ou une
interface qui existe dès les squelettes, avec pour seule implémentation le comportement d'aujourd'hui. Pas de
classe vide ni d'option sans usage : un point d'accroche n'entre que là où l'étape de migration touche déjà le
code.

| Point d'accroche | Où | Aujourd'hui | Plus tard |
|---|---|---|---|
| **Voies** : chaque nœud est mis en file sur une voie nommée, `avance` (TemporalFix, SPAN, encodage), `echeance` (interpolation, warp, composition) ou `fond` (pré-analyse, caches) | `gpu/nvidia/sched/` | des flux à priorités ; plusieurs voies pour GMFSS seul, une seule file ailleurs (voie écartée par mesure : `--lanes` 157,6 → 149,7 i/s, décision Q8 de `decisions.md`) | partitions de SM (green contexts, M7), sans toucher aux nœuds |
| **Image datée** : ce qui circule dans la chaîne porte son pts source, son instant cible, son échéance, son cran de qualité, ses paramètres de grain, sa carte de changements et sa provenance (calculée, relue de la réserve, relue du cache) | `chain/run/` | les champs utiles aujourd'hui ; les autres arrivent avec leur fonction | réserve, politique, secours, grain, calcul différentiel |
| **Réserve** : `deposer(image)` et `prendre(pts)` | `chain/run/` | l'anneau actuel, sans avance | réserve compressée sans perte (NVENC/NVDEC), cache disque des génériques |
| **Politique** : (état de la réserve, rythme du plan, coût mesuré) → chaîne, changée aux coupes seulement | `chain/plan/` | « fixe » : la chaîne choisie par l'utilisateur et les règles actuelles de l'Auto | choix par la réserve, partage netteté et fluidité par plan ; le choix manuel reste dans les réglages avancés (décision de Tatoub) |
| **Retard** : une seule fonction décide de ce qui s'affiche quand une image rate son vsync | `chain/run/` | l'image est tenue | reprojection par le dernier flux, à la manière de l'ASW |
| **Grain** : deux étapes de la chaîne, `grain.separer` après l'ingestion et `grain.synthese` avant l'affichage | `gpu/nvidia/io/`, `render/` | identité, aucune synthèse | sources AV1 décodées sans grain puis resynthétisées par libplacebo ; estimation pour les autres sources (M8) |
| **Masque de travail** : tout nœud de convolution accepte une liste de tuiles à calculer | `lower/`, `gpu/nvidia/kernels/conv/` | les tuiles de SPAN, généralisées | tuiles faciles vers un réseau réduit (M5) ; calcul différentiel à la DeltaCNN |
| **Variantes** : un réseau déclare ses crans (SPAN Performance, Équilibre, Qualité ; TemporalFix bas, moyen, haut) et ses variantes réduites | `gpu/nvidia/nets/` | les crans du menu | choisis par la politique, image par image aux coupes |
| **Description des noyaux** : paramètres de patron (tuile, sommes, Winograd) séparés du code | `gpu/nvidia/kernels/`, `verdict/` | compilation à l'avance par architecture | compilation à la volée (NVRTC) et réglage au premier lancement, cache par identité, pour toutes les générations |
| **Identité de média** : identité de l'épisode et empreintes de ses segments | `media/`, pré-analyse | l'identité du fichier (cache de `prepare/`) | empreinte audio des génériques (chromaprint), pré-rendu de l'épisode suivant |
| **Fenêtre temporelle** : sa taille vient de la déclaration du réseau | `chain/run/` | la fenêtre de TemporalFix actuelle | plus d'images futures si le réseau l'accepte (à vérifier) |
| **Pré-analyse** : une voie `fond` lit le fichier en avance (NVDEC à basse résolution) et publie des faits par plan (coupes, mouvement, panoramique, rythme des dessins, luminance, part d'aplats) | `chain/plan/`, `media/` | aucune : les faits sont calculés au fil de la lecture | plan de chaque scène fixé d'avance, grade HDR sur le plan entier, choix de la politique |
| **Présentation** : une seule fonction produit l'image d'un vsync à partir des images datées et de leur mouvement | `screen/`, `chain/run/` | l'image calculée est présentée telle quelle | warp à l'instant exact du vsync (§10), sur la carte NVIDIA ou sur la puce intégrée d'un portable hybride |
| **Moteurs matériels** : NVDEC, NVENC, l'accélérateur de flot optique et les moteurs de copie déclarés comme des voies, à côté des SM | `gpu/nvidia/sched/` | NVDEC seul, hors du plan | réserve encodée par NVENC, flot de l'OFA pour la pré-analyse et les cartes de changement |

Chaque piste des §10 et §11 entre par ces points d'accroche, sans déplacer le reste :

| Piste | Points d'accroche |
|---|---|
| Chaîne compilée en un graphe, fusion aux jonctions | Description des noyaux, Masque de travail, `lower/` |
| Lecture en avance, qualité pilotée par la réserve | Réserve, Politique, Image datée, Pré-analyse, Moteurs matériels (NVENC) |
| Warp à l'affichage (carte NVIDIA ou puce intégrée) | Présentation, Retard, Image datée |
| Aplats | Masque de travail, Pré-analyse |
| Toute la puce | Voies, Moteurs matériels |
| Grade HDR qui connaît le plan | Pré-analyse |
| Verdict sans chrono | Description des noyaux, `verdict/` |
| Banc GPU automatique des PR | §7 (infrastructure) |

Ordre de travail (décision de Tatoub, 1er décembre) : le nettoyage, l'architecture et l'infrastructure d'abord, sur
lesquels ces points d'accroche s'installent avec leur seule implémentation d'aujourd'hui ; les pistes ensuite, une à
une, mesurées. Le modèle adapté à chaque série est abandonné.

### 10. Au-delà des chaînes VapourSynth (ajouté le 1er décembre 2026)

On ne copie pas l'architecture des chaînes VapourSynth ; on leur prend trois pratiques : décider séparé d'exécuter,
des chaînes déclaratives, un cache sous une clé complète. Le reste de cette architecture tient aux contraintes de
VapourSynth (filtres fermés, une image à la fois, une recopie à chaque frontière, aucune notion du vsync). Les pistes
qui suivent vont ailleurs ; chacune attend sa mesure.

**Ce que le profil dit.** Export RIFE du fondu sous nsys (RTX 4070 Ti, 1er décembre) : les réseaux font environ 20 %
du temps GPU, la colle au pixel le reste. Le warp final 40 %, l'écriture vers l'anneau 10 %, l'ingestion 5 %,
l'empaquetage RVB 4 %, la pyramide 4 %, le champ de poses 3,5 %, la différence de paire 2,4 %, l'entrée de RIFE 2 %.
Chacune relit et réécrit des images 4K. L'architecture se joue sur ces passes, plus que sur les convolutions.

1. **La chaîne compilée en un graphe.** Réseaux et opérations au pixel sont des nœuds décrits par `lower/`. Une passe
   fixe une disposition par arête et fond chaque opération au pixel dans son producteur ou son consommateur (SPAN
   écrit l'anneau et l'empaquetage du warp ; l'ingestion entre dans la première couche). Toute combinaison se
   compile ainsi sans travail par chaîne. Les jonctions écrites à la main (fin de SPAN vers RIFE, flot partagé) ne
   valent que pour les chaînes recommandées. Un graphe CUDA par chaîne et par taille ; les cas variables (coupe,
   paire tenue, nombre d'images interpolées) en nœuds conditionnels (CUDA 12.4 et plus), sans recapture ni retour
   au processeur.
2. **Le warp à l'affichage.** RIFE en variante « mouvement » estime le mouvement une fois par paire, au milieu ; le
   warp sait en tirer n'importe quel instant (`from_middle`, loi de mélange). La piste : le réseau une fois par paire
   de la source, le warp dans la passe d'affichage, à l'instant exact de chaque vsync (le principe de l'ASW).
   Attendu : cadence exacte à toute fréquence (165 Hz, VRR), plus d'image interpolée écrite puis relue, latence
   minimale. Limites : loin de t = 0,5, le mouvement du milieu est moins juste aux grands déplacements (la passe
   directe de `rife_plan.h` reste) ; DistilDRBA, réseau à instant direct, ne s'y prête pas tel quel. Prototype sur
   la chaîne principale avant toute décision.
3. **Deux chaînes recommandées**, les seules à recevoir des jonctions à la main : principale, SPAN Équilibre +
   TemporalFix moyen + RIFE 4.25 (variante mouvement) ; petites cartes, SPAN Performance + TemporalFix bas +
   DistilDRBA v2 lite. GMFSS entre dans les chaînes comme les autres (compilation automatique) ; ses jonctions à
   la main viennent avec sa migration, la dernière, après le travail sur sa vitesse et ses artefacts.
4. **Verdict sans chrono.** L'essai minuté du mélange RIFE change d'avis d'un essai à l'autre (bruit jusqu'à 10 %
   entre deux crans voisins, RTX 4070 Ti) ; un seuil d'égalité à 15 % n'a pas suffi. Réglages fixés par architecture
   au banc et livrés ; au chargement, une passe de parité contre une référence et le refus des NaN.

**Écarté pour l'instant.**

- Calcul différentiel comme levier principal : M1 donne 1 % de gain exact, 11 à 26 % avec tolérance (changement
  d'image). Il reste une option derrière le masque de travail du §9.
- Mégakernel persistant (Mirage MPK, OSDI 26) : il gagne sur des noyaux minuscules et nombreux. Les nôtres pèsent
  0,1 à 8 ms à la 4K et tournent déjà en graphes CUDA. À revoir pour les seuls petits blocs de RIFE.
- CuTe DSL (CUTLASS 4) : rien de mesuré sur Ada pour nos convolutions ; on garde le CUDA C++ écrit à la main.
- Ordonnanceur d'opérateurs à la Holoscan : fait pour plusieurs capteurs ; un flux unique n'en a pas besoin.

### 11. Vision : un lecteur qui connaît l'avenir (ajouté le 1er décembre 2026)

Un jeu ne connaît pas l'image suivante, un flux en direct non plus, et mpv ne voit qu'un filtre à la fois. Le lecteur
a le fichier entier sur le disque. Les piliers ci-dessous partent de là. Ce sont des paris, pas des gains mesurés ;
chacun dit ce qui le fera tomber.

- **A. Lecture en avance.** Pendant les plans faciles, la carte calcule en avance et range les images dans la
  réserve (§9), compressée sans perte par NVENC (M6). Les plans durs y puisent. Le budget devient la moyenne d'une
  scène, plus son pic : une carte qui tient en moyenne fait tourner des crans plus lourds qu'en temps réel.
  S'y ajoutent une pré-analyse à basse résolution sur NVDEC (coupes, panoramiques, mouvement, rythme des dessins)
  qui fixe le plan de chaque scène à l'avance ; un cache des épisodes revus ; l'opening et l'ending rendus une
  fois (empreinte audio, §9) ; l'épisode suivant pré-rendu pendant le générique. Tombe si NVENC sans perte ne suit
  pas le débit 4K (M6), ou si la réserve ne tient pas en mémoire ni sur disque.
- **B. Décor reconstruit.** Un plan d'anime est un décor peint, fixe ou en panoramique, sous des personnages. Le
  décor du plan est reconstruit en mosaïque (le panoramique global est déjà estimé), agrandi une fois, puis
  rééchantillonné à chaque image ; seuls les personnages passent par SPAN. Les décalages sous-pixel d'un
  panoramique, combinés comme dans le suréchantillonnage temporel des jeux, donnent du détail qu'aucun agrandissement
  image par image ne voit. Le fond devient stable sans TemporalFix et s'interpole exactement. Tombe sur la
  parallaxe, les zooms, les effets et le découpage personnages / décor : prototype hors ligne d'abord, sur des
  plans de panoramique (M10).
- **C. Aplats.** Ciels, murs, aplats : un masque de détail (à la manière de SkipSR) envoie les tuiles plates vers
  un chemin bon marché, débandage compris. Sparsité spatiale, différente de M1. À mesurer (M9 : part des tuiles où
  un agrandissement simple tient la parité contre SPAN).
- **D. Toute la puce.** NVDEC (décodage, pré-analyse), l'accélérateur de flot optique (flot pour le panoramique,
  les cartes de changement, TemporalFix), NVENC (réserve), moteurs de copie, en plus des SM. L'ordonnanceur
  partage les SM en voies (§9) par green contexts (M7) : échéance (warp à chaque vsync), avance (réserve), fond
  (analyse).
- **E. Nos réseaux.** Abandonné le 1er décembre (décision de Tatoub) : l'entraînement de réseaux à nous, dont un
  modèle par série, est trop long pour ce qu'il promet.

Ordre : les migrations avec le graphe de chaîne (§10) ; A ; le warp à l'affichage (§10) ; M9, M6, M7, puis le
prototype de B (en pause : premier essai négatif, M10).

## Migration

0. Témoin. 1. Retrait du mort (options et chemins, bancs, règle de longueur). 2. Cette ADR. 3. Le renommage
`gpu/ir` → `lower/`, mécanique, dans une PR à part sans autre changement, avec la CI complète (Vulkan et prepare en
dépendent) ; puis les squelettes `gpu/nvidia/kernels/*`, `sched/`, `verdict/`, testés par la parité, avec les points
d'accroche du §9 qu'ils touchent (voies, image datée, masque de travail). 4. Un réseau par PR (TemporalFix d'abord, d'après les
mesures ; puis warp, SPAN, RIFE, DistilDRBA, GMFSS et GMFlow), nettoyé en entrant : code mort, doublons, commentaires. Chaque PR vise moins de 2 000
lignes de diff, dit combien de fichiers et de lignes elle supprime, passe la parité, `rules.yml` et la CI complète.
Le déplacement de `chain/` se fait en dernier, une fois le backend stable.

## Conséquences

- Environ 35 à 45 % de fichiers CUDA en moins, 15 000 à 20 000 lignes supprimées ou fusionnées (estimation).
- Le premier lancement sur Ada ne construit plus de moteur TensorRT dès que tous les nœuds d'une chaîne sont natifs.
- Les autres générations ne gagnent rien en vitesse : elles gardent TensorRT, qui reste maintenu.
- Pendant la migration, les deux arborescences coexistent ; aucune fonction ne disparaît sans mesure.
- Les fonctions du §9 s'ajoutent chacune derrière son point d'accroche, sans déplacer le reste ; chacune attend
  la mesure qui peut la faire tomber (M5 à M8).
- Une option ou une clé retirée laisse un ancien `play.toml` et une ancienne ligne de commande lisibles
  (avertissement dans le journal), avec un test.
- Chaque étape qui touche `src/core`, `src/gpu`, `src/kernels` ou `src/prepare` change l'empreinte du module
  TensorRT ; le paquet ne se refait qu'à la release, sur demande de Tatoub.

## Annexe — mesures du 1er décembre 2026

RTX 4070 Ti (Ada, L2 48 Mo, 504 Go/s), TensorRT 11.5, binaire `linux-prefix-cuda-release`. Horloges jamais
forcées.

- **M1, tuiles de SPAN** : 8 épisodes (web AVC, BD AVC et HEVC, web HEVC 10 bits), 46 031 paires, tuiles de 128
  en demi-résolution, rayon 26 (champ réceptif de b8f64).
  - Tuiles changées : 97 % à seuil 0, 82 % à 2 niveaux, 62 % à 4.
  - Gain d'un SPAN par tuiles à halo exact : 1 %, 11 % et 26 %. Les dialogues montent à 20-24 % à 2 niveaux,
    l'action et les panoramiques restent à 1-5 %.
  - Sur la sortie du lecteur, TemporalFix ne rend pas l'image plus « sale » : 50 % de tuiles changées avec lui,
    52 % sans, à 2 niveaux.
- **M2, ncu par noyau** :
  - SPAN natif : 7,7 ms au mieux, 8,6 en médiane. Convolutions à 73-88 TFLOPS, 250-370 Go/s, 81-88 % de succès
    L2. Planchers estimés : 5,1 ms de calcul, 4,8 ms de DRAM (2,4 Go par image).
  - TemporalFix : `conf_kernel` 2,35 ms sans tenseurs, `nchwTonhwc` 0,75 ms, convolutions TensorRT à
    360-450 Go/s.
  - GEMM FP16 atteignable : 81 TFLOPS en accumulation f32, 131 en accumulation f16.
- **M3, pavage L2 de TensorRT** (`--tilingOptimizationLevel`, déjà à 3 dans la recette) : 0 et 3 donnent le même
  temps sur les blocs de TemporalFix, à 0,1 % près. `--l2LimitForTiling` à 32 Mio ralentit le bloc 2 de 6,6 %.
- **M4, file d'avance** : une sortie 4K RGBA16F pèse 66,8 Mo. 2 s de sorties prennent 3,2 Go et 5 s en prennent
  8 Go, sur 12 Go de VRAM. Par la RAM épinglée, 2,7 ms par image et par sens (6 % du PCIe 4.0).
- **Lancements** : les trous de moins de 100 µs entre noyaux font 0,15 % du temps.
- **Bruit du témoin** : ±2 % sur le temps GPU par image neuve d'une passe à l'autre.
