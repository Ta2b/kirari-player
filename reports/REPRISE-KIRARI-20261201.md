# Reprendre le chantier Kirari

**Point de reprise du 1er décembre 2026.** Ce document accompagne le code, les décisions de Tatoub et les reçus de qualification. Il permet de reprendre le travail sur le lecteur, le moteur NVIDIA et le portage Slang/Vulkan/NCNN. Les tests qui couvrent une recette donnée restent attachés à cette recette.

**Pour prendre le relais.** Commencer par les sections 1 et 10. Les sections 3 et 4 suivent chaque modèle NVIDIA et chaque chantier portable. La section 5 rassemble les études et les leçons, les sections 6 et 7 couvrent la release et le flux optique, la section 8 décrit les compétences et l’outillage, et la section 9 donne les commandes de reprise.

## 1. Les premières vérifications

Kirari est un lecteur C++23 pour l’animation. Ses traitements principaux sont la stabilisation temporelle TemporalFix, l’agrandissement SPAN/AnimeJaNai, l’interpolation RIFE, DistilDRBA ou GMFSS, et le grade HDR. Le travail de cette campagne vise d’abord **un moteur NVIDIA maintenable, stable et rapide**, puis un moteur portable capable de reprendre les optimisations utiles sans perdre la qualité ni la cadence. La lecture en temps réel est prioritaire. L’export reste expérimental et secondaire.

La situation au début de la passation se lit sur quatre bases distinctes.

| Base | Identifiant constaté | Usage |
|---|---|---|
| Arbre de travail | `codex/moteur-zml`, HEAD `198ac94c`, avec de nombreuses modifications locales | Recherche, prototypes et travail utilisateur. Inspecter le diff avant de toucher un module. |
| Branche de publication suivie localement | `origin/main` à `6a7fe551`, pointe locale de référence au moment du contrôle | Source de la prochaine qualification. Ce commit épingle TensorRT 11.3. |
| Référence locale `main` | `49043b4e` au moment du contrôle | Référence Git distincte. Comparer les révisions avant une préparation de release. |
| RC11 public et candidats privés | Archives et manifests identifiés dans les reçus | RC11 sert de témoin Linux/Windows 11.5. Le candidat durci RC11, les pistes 11.5 certifiées et le candidat sur base `6a7fe551` ont des identités propres. |

`git status --short --branch`, `git rev-parse HEAD`, `git rev-parse origin/main` et les SHA-256 des binaires donnent la base réelle. L’écart mesuré de 143 commits explique pourquoi appliquer directement un patch de release sur le worktree de recherche produit des conflits. Les copies du code de release sous `build/chantier-nvidia/` sont privées et isolées. Les rapports et scripts peuvent être présents localement sans être suivis dans Git. Faire un relevé des modifications existantes avant de changer de branche. [Point de reprise opérationnel](../CLAUDE.md) · [Plan du chantier](OBJECTIF-NVIDIA-PORTABLE-20261130.md) · [Carte du dépôt](../docs/README.md)

### État par chantier

| Chantier | État au point de reprise | Reprendre par |
|---|---|---|
| Moteur NVIDIA utilisateur TensorRT/CUDA | Ouvert, priorité actuelle. Les noyaux CUDA spécialisés et TensorRT sont des composants internes d’un même choix moteur. | Qualifier le constructeur durci avec la pile exacte, puis les passages froid et chaud, les replis et la cadence. |
| Stabilité du cache TensorRT brut | Correctif candidat. CPU complet sur la base de `origin/main`. Relink privé RC11 déjà qualifié sur une autre version du paquet. | Finir le binôme 11.5 sur base actuelle. Vérifier les reçus et la lecture réelle HDR ×4. |
| SPAN, TemporalFix, RIFE, DistilDRBA, GMFSS NVIDIA | Ouverts. Certains algorithmes et profils sont qualifiés, d’autres expérimentaux ou écartés. | Suivre les fiches par modèle ci-dessous. Donner la priorité à la stabilité de la chaîne. |
| Fondations Vulkan/Slang/NCNN | 98 % estimés. Interop, repli et présentation fonctionnent sur des recettes Linux/RTX. Qualification complète et portabilité matérielle ouvertes. | Fermer les coûts et les scénarios du lecteur qui restent non attribués. |
| Intégration du prototype portable | 98 % estimés. Décodage, présentation et chemins de repli reliés, avec de vraies lectures instrumentées. | Rejouer les candidats dans le consommateur normal du lecteur, aux mêmes PTS. |
| RIFE 4.25 fonctionnel portable | 98 % estimés sur le profil Linux/RTX ciblé. | Résoudre la garde de stress, vérifier la combinaison après les nouveaux noyaux et élargir les cas de cadence. |
| SPAN Balanced fonctionnel portable | 100 % **sur le seul profil testé** Linux/RTX, 1080p vers 4K. | Conserver ce résultat fonctionnel et qualifier séparément le coût du port, les autres profils et cartes. |
| Port exhaustif RIFE 4.25 et SPAN Balanced | En cours, 62 % estimés chacun. Le pourcentage couvre les contrats et la validation restante. | RIFE B4 avec la colle étagée, puis les autres blocs. SPAN acc16, constantes et déroulage mesurés séparément. |
| NVOF, lueurs, plaques, décors et parallaxe | Expérimental, périmètre et branche dépendants. Les preuves par scène existent. L’activation de release reste conditionnée à la fidélité et à la cadence. | Reprendre les reproductions et critères de la section dédiée. |
| Anciens moteurs et autres conversions étudiées | Point d’arrêt conservé. L’effort d’intégration portable va à Vulkan, Slang et NCNN. | Réexaminer seulement avec un résultat nouveau sur un problème concret. |

Une vérification CPU prouve le contrat qu’elle exécute. Le terme « compilé » signifie que l’artefact a été produit. « Bit à bit » désigne un ensemble d’images ou un tenseur nommé. Une comparaison GPU donne le résultat pour ce GPU, ce pilote et cette recette. Employer « terminé » avec ce périmètre. [État et définition des jalons](OBJECTIF-NVIDIA-PORTABLE-20261130.md)

## 2. Comment le lecteur tient sa cadence

Le décodage FFmpeg fournit les images et leurs PTS. La présentation libplacebo passe par Vulkan avec SDL3, le rendu des sous-titres et l’interface. Les opérations prises en charge sur le GPU conservent leurs images et tenseurs résidents autant que possible. CUDA peut échanger avec Vulkan par des ressources et sémaphores d’interop. Le prototype NCNN emprunte le dispositif Vulkan du lecteur. Le chemin entre le décodeur, les files, les slots et l’affichage décide autant de la fluidité que la vitesse d’une convolution.

```mermaid
flowchart LR
    D["FFmpeg · images source et PTS"] --> I["Ingestion · conversion et débanding"]
    I --> T["TemporalFix optionnel · fenêtre de sept"]
    T --> Q["Recette du lecteur · paires, instants et cache"]
    Q --> S["SPAN · détails des images source"]
    Q --> M["RIFE / DistilDRBA / GMFSS · mouvement"]
    S --> W["Images synthétiques et composition"]
    M --> W
    W --> R["Ring Vulkan · libplacebo · affichage"]
    Q -.-> G["Grade HDR · source ou warp selon la recette"]
    G -.-> W
```

Le schéma montre les dépendances principales. Il faut relever l’ordre effectif du grade, du warp et des calques dans la recette testée. L’interpolation Auto décide au rythme du lecteur selon les échéances. Le mode **×4 fixe** fournit une grille reproductible pour le comparatif. Un instant produit à temps, une soumission et une présentation confirmée sont trois événements différents. Une répétition volontaire d’un dessin tenu se distingue d’un manque ou d’un retard.

- `src/app/play/` porte les recettes, le choix de moteur, les options et les replis. `src/core/` et `core_types` portent cadence, horloge, PTS et contrats neutres. `src/prepare/` transforme et prépare les moteurs. `src/gpu/` implémente les backends et contrats GPU. `src/media/` décode et transporte les surfaces. `src/render/` présente et compose. `src/kernels/` contient notamment les références et spécifications des noyaux.
- Garder séparés identité d’une recette, paramètres de session et exécution d’un backend. Dans les caches, noter la génération de la source, la scène, le modèle, la forme, la précision, les strides et l’origine des vues. Une coupe, un seek, un refus moteur ou un changement de profil peuvent invalider des résultats différents.
- Une image peut être décodée et encodée une fois, vivre dans plusieurs fenêtres TemporalFix et dans deux paires d’interpolation. Pour RIFE, une nouvelle paire peut reprendre l’encodage du second élément de la paire précédente. Un nouvel instant de la même paire peut reprendre les deux encodages. Conserver les propriétaires des surfaces, des poids et des résultats jusqu’au plus tardif de leurs consommateurs.
- Des pointeurs ou `VkBuffer` partagés évitent certaines copies. Les caches, les barrières et le coût mémoire sont des mesures séparées. Un command buffer qui rassemble plusieurs dispatchs amortit l’enregistrement et la soumission CPU. Une fusion qui conserve un intermédiaire dans les registres ou le partagé agit sur le travail du GPU.

[Architecture et contrats des modules](../docs/ARCHITECTURE.md) · [Auto et cadence](../docs/auto-libre.md) · [Moteurs du mouvement](../docs/interpolation.md) · [Rendu HDR](../docs/hdr-anime.md)

## 3. NVIDIA · moteur et modèles

### 3.1 Une seule option, plusieurs exécutants internes

Le réglage de lecture cible un moteur NVIDIA unique TensorRT/CUDA et un moteur Vulkan de repli et de compatibilité. On choisit par bloc entre le constructeur TensorRT, la fusion exploitable par TensorRT et le noyau CUDA direct. TensorRT est le premier candidat sur les convolutions qui offrent encore une marge. CUDA direct est pertinent pour une fusion précise, un format qui évite une conversion, une réutilisation spécifique ou une gestion de surface qui donne un meilleur service complet. Un plan TensorRT représente des tactiques compilées et porte une identité de version, de forme, de précision, de périphérique et de plugins.

Pour régler TensorRT, commencer par inspecter le cache des timings, les profils d’entrée, les formats, les îlots FP32, le workspace, les streams auxiliaires et les tactiques réellement sélectionnées. Vérifier les options exposées par la version exacte avant d’essayer le Global Performance Tuner. Les « 241 réglages » évoqués dans la recherche représentent une surface de réglage, avec des interactions et des variations de version. Les résultats utiles portent sur les options effectivement émises et sur l’Inspector. Comparer chaque plugin avec le même noyau appelé directement. Une capture CUDA réduit le coût d’enregistrement et de lancement. La fusion des opérations dépend de la génération du calcul. Les avantages annoncés pour TensorRT for RTX doivent passer une qualification propre.

Au fil de la campagne, les références « autour de 0,485 ms » pour TemporalFix concernent le plan et le microbanc cités dans les échanges. Elles ne décrivent ni les cinq rôles Strong ni toute la fenêtre du lecteur. De même, la campagne HWC8 avec canaux de remplissage sous 11.3 a signalé un défaut de comparaison du filtre intégré, jusqu’à rejeter un contrôle identique. Pour une nouvelle décision, exiger un retour de reproduction versionné et comparer les canaux logiques avec un oracle indépendant qui distingue le padding. Éviter de déduire d’une mise à jour 11.5 que ce cas est résolu.

[Contrats NVIDIA Linux](../docs/nvidia-linux.md) · [Windows](../docs/nvidia-windows.md) · [Plans préconstruits](../docs/plans-tensorrt-preconstruits.md) · [Coûts du lecteur ×4](portabilite-kirari-20261130/diagnostic-nvidia-x4/README.md)

### 3.2 SPAN Balanced, variantes SPAN et ArtCNN

SPAN reconstruit les détails des sources et alimente RIFE en images suffisamment proches des vraies. Noter le cran et le modèle exact, notamment Balanced, Performance, Sharp1 et Qualité. Les versions FP16 à accumulations FP16 ou FP32, les poids FP8 et les layouts ne sont comparables que lorsque la question et la qualité le permettent.

- Le moteur NVIDIA dispose de convolutions natives, de voies TensorRT et d’optimisations de réutilisation selon la recette. Les branches et mesures historiques documentent les profils et les limites. Un résultat pour le cran Performance FP8 ne qualifie pas Balanced.
- Le choix de lancer SPAN B à l’avance a été évalué sur RC11 en 1080p ×4 avec grade. Les deux appariements donnent un meilleur p95 d’intervalle de présentation, 24,25 à 18,18 ms. Le retard p95 change en sens opposé selon le bras et les témoins dérivent au-delà de la garde de 5 %. Le paramètre reste expérimental.
- L’alias des activations et le changement d’ordre des blocs restent des candidats de coût mémoire si le contexte GPU permet de les chronométrer. Conserver l’identité de poids et le témoin. Pour les tuiles, tester la stabilité temporelle et la netteté des images synthétiques, ainsi que l’économie réellement observée.

[SPAN natif](../docs/span-native16.md) · [Bilan SPAN](../docs/span-bilan.md) · [SPAN anticipé](portabilite-kirari-20261130/diagnostic-nvidia-x4/span-b-ahead/README.md) · [Tuiles SPAN](../docs/tuiles-span.md)

### 3.3 TemporalFix

TemporalFix traite la source avant l’agrandissement et l’interpolation. Il prend sept images avec trois voisines de chaque côté, stabilise celle du milieu et reflète les bords de séquence quand le contrat le prévoit. `light`, `normal` et `strong` chargent respectivement les poids S1, S2 et S3. Le réglage pleine taille s’applique séparément. En demi-taille, une correction basse fréquence calculée sur la fenêtre réduite est remontée vers l’image d’origine. Ce chemin garde le détail source et réduit le coût réseau. Le cache d’encodeur évite de refaire le même travail pour les sept fenêtres successives.

| Travail | Résultat et décision |
|---|---|
| Tête de confiance N2 face à N6 | La tête du témoin authentifié passe le contrat numérique. Sur l’exécution Nvidia analysée, 0,918→0,631 ms pour la tête et 2,342→2,061 ms pour la fenêtre médiane. La cadence est inchangée dans la paire instrumentée. L’ABBA confirme le gain médian mais la variabilité au p95 maintient N6 comme défaut. |
| Candidat de filtre de confiance | Deux séries montrent environ 6,2–6,5 % de gain médian sur la fenêtre. La cadence reste autour de 157 i/s sur le profil cité. Vérifier d’autres images et les cas difficiles avant activation. |
| Construction S3 Strong plein format | Contrats FP16 linéaires authentifiés pour l’encodeur, les trois blocs et la confiance. Le froid public a produit un journal `conf` tronqué, un Inspector vide et un plan dépourvu de SHA. Le durcissement RC11 privé a refusé la reprise non attestée, reconstruit `conf` en 73,4 s et repris à chaud sans constructeur. |
| Strong plein format HDR ×4 sur pilote actuel | Runner préparé avec onze plans témoins. Cinq nouveaux moteurs à construire et à inspecter. Après retrait du constructeur, seize plans et reçus doivent rester identiques au chaud. La preuve SDR ×2 de l’ancien pilote reste informative pour le défaut, avec son propre périmètre. |
| Portable TemporalFix | Sonde NCNN de plusieurs morceaux qualifiée en privé. Le lecteur a un passage sans SPAN et le repli injecté a été exercé. La recette complète, le coût de la fenêtre et la combinaison portable de release restent ouverts. TemporalFix reste désactivé dans le comparatif SPAN/RIFE ×4 demandé. |

[TemporalFix et options](../docs/temporalfix.md) · [Attribution N2/N6](portabilite-kirari-20261130/diagnostic-nvidia-x4/tfix-n2-reader-attribution/README.md) · [Runner Strong HDR ×4](portabilite-kirari-20261130/diagnostic-nvidia-x4/tfix-s3-full-receipts/README.md)

### 3.4 RIFE 4.25, RIFE 4.22 Lite et DistilDRBA v2 Lite

RIFE 4.25 est la cible détaillée de ce port. La voie NVIDIA fusionnée sépare l’encodeur et les blocs de flot, puis réutilise le travail aux frontières de paire et d’instant. Les vrais noyaux des captures CUDA distinguent les layouts des activations, les formats de poids, la précision de l’accumulation et l’ordre du flot. Le témoin end-to-end combine TensorRT et noyaux spécialisés lorsque le résultat le justifie.

- **RIFE 4.25.** Les captures authentifiées couvrent plusieurs recettes. Les essais de regroupement D1 et de mutualisation de fragments B4 conservent les sorties dans leur périmètre, mais les gains changent selon le bras. Conserver les variantes sous leurs checkpoints. La piste L2 persistante du warp a changé la médiane de moins de 0,2 % et augmenté le p95 et le retard sur RC11. Elle est arrêtée pour cette recette.
- **RIFE 4.22 Lite.** Profil léger distinct avec ses propres poids, partition et limites. Une ancienne dérive d’encodeur est étudiée dans le bilan. Garder un témoin Lite identifié et vérifier les modes de paire, coupe et instant à sa taille. Le succès de 4.25 ou d’un autre Lite ne le remplace pas.
- **DistilDRBA v2 Lite.** Le modèle et sa variante S05 ont une chaîne aménagée autour des entrées/encodages. Le candidat 4K exact de la campagne 11.5 fonctionne sur son plan qualifié. La reproductibilité du constructeur à froid et la distribution du plan doivent être établies pour les utilisateurs. Les branches de certification restent privées tant qu’une publication adaptée n’est pas validée.
- **Écart de qualité en stress.** Les deux scènes réelles réussies ne couvrent pas les entrées synthétiques stressantes. Le RIFE 4.25 NCNN à 64×96 conserve des écarts sur certaines convolutions directes. Un PSNR moyen plus haut peut coexister avec un défaut local, un bord ou un masque différent. Si l’optimisation conserve la définition du calcul, examiner la différence et son origine. Pour une nouvelle approximation volontaire, séparer la variante qualité et la juger visuellement aux mêmes PTS.

[Bilan RIFE et DRBA](../docs/rife-bilan.md) · [RIFE fusionné](../docs/rife-fusionne.md) · [B4 CUDA](portabilite-kirari-20261130/diagnostic-nvidia-x4/rife-b4-shared-phases/README.md) · [Plan de la campagne](OBJECTIF-NVIDIA-PORTABLE-20261130.md)

### 3.5 GMFSS Fortuna Union pure

Le choix produit en interpolation vise **DistilDRBA v2 Lite, RIFE 4.22 Lite, RIFE 4.25 et GMFSS Fortuna Union pur**. Les deux modes d’utilisation hybride GMFSS/RIFE ont été jugés inconfortables par Tatoub à cause des sauts de framerate. Le secours automatique quand GMFSS ne se charge pas reste une situation distincte, qui doit apparaître clairement dans le lecteur et dans les journaux.

Le chemin GMFSS combine l’estimation GMFlow, les projections/splats, puis la fusion GridNet. Une optimisation de GMFlow ou de GridNet mérite un banc avec le consommateur et le repli, ainsi qu’une validation des occlusions et instants. Le test RC11 cache seul qui charge la paire GMFSS, refuse la fusion absente et produit 68 paires en RIFE 4.25 est un test de secours. Il confirme 99,25 % des images soumises dans la recette, et garde les neuf plans. Une qualification GMFSS pure doit prouver que GMFSS reste sélectionné et garde sa cadence. Le chemin natif de GMFlow est soumis à la garde de parité du chargement. Les plans exacts et les expériences GridFast, sous-blocs et dispersion vieillissent avec leur builder et leur runtime.

[GMFSS et coût des étages](../docs/gmfss-bilan.md) · [GMFlow](../docs/gmflow-natif.md) · [Repli RC11 vérifié](portabilite-kirari-20261130/diagnostic-nvidia-x4/rc11-gmfss-cache-fallback/README.md)

## 4. Le moteur portable et son raccord au lecteur

### 4.1 Choix du runtime et limites de l’automatisation

La décision la plus récente retient **NCNN/Vulkan et Slang/SPIR-V** pour le port portable expérimental. Le lecteur garde les responsabilités décrites en section 2. Le meilleur chemin Vulkan natif existant sert de témoin et de repli. La campagne **GLSL Expand** a été arrêtée. Le travail de traduction réutilisable vit dans les recettes et adaptations de Kirari.

Il y a trois livrables distincts dans le convertisseur Kirari.

1. **Modèles.** Repartir des ONNX ou des graphes d’origine, les découper avec leurs contrats et générer `.param`/`.bin` pour NCNN quand il convient. `pnnx` convertit une fois par modèle. Des corrections manuelles sont acceptées pour stabiliser ce format. Les paramètres et poids doivent être authentifiés. Valider chaque opérateur sur la voie Vulkan réellement utilisée, y compris les replis de l’exécuteur. Une couche NCNN capable sur CPU peut être indisponible sur Vulkan. Tester l’exécution GPU entière et rejeter les copies hôte implicites.
2. **Recettes.** Exporter la topologie accessible des CUDA Graphs, l’ordre, les poids, formes, formats et dépendances. Générer les liaisons et le plan de dispatch Vulkan, puis vérifier sa relecture. Le convertisseur relie neuf captures SPAN/RIFE disponibles à leurs profils et assemble des partitions RIFE vérifiées. Les contrats et les trous restent explicites dans le manifeste.
3. **Noyaux et colle.** Porter les instructions, warps, épilogues, réutilisations et prologues accessibles. Partager les implémentations mathématiques et contrats quand c’est possible. Remplacer les usages spécifiques au GPU par leurs équivalents Vulkan ou garder une variante par capacités. Pour les tactiques internes de TensorRT, repartir de la sémantique du réseau et des performances observées, puis reconstruire une recette appropriée. Les plans TensorRT compilés ne fournissent pas un format source pour NCNN.

Le calcul et la cadence restent deux qualifications. Réutiliser la recette NVIDIA donne un bon oracle de sortie et expose les endroits où son implémentation évite un mouvement de données. Le SPIR-V, le pilote et le layout des tenseurs peuvent changer le coût. La stratégie est de reprendre toutes les optimisations pertinentes de RIFE 4.25 et SPAN Balanced, mesurer sur le graphe complet et garder la meilleure variante qualifiée. [Conception du convertisseur et contrats](portabilite-kirari-20261130/kirari-bake/README.md)

### 4.2 Ce que les alternatives ont montré

Le comparatif a commencé sur les blocs TemporalFix, SPAN et RIFE, et sur les primitives convolution 3×3, warp bilinéaire et fusion. Il a progressé vers des graphes et des recettes de lecture. Les chiffres par opération venaient parfois de tailles, précisions, transpositions ou charges scalaires différentes. Les reproductions en lecture sont seules adaptées à une comparaison de débit final.

| Piste examinée | Preuve et point d’arrêt |
|---|---|
| Slang + NCNN Vulkan | Compatibilité, partage des tampons et preuves de parité du prototype. Slang sert aux noyaux propres. NCNN sert aux portions dont le support Vulkan et les formats conviennent. |
| Vulkan natif GLSL existant | Très bon témoin interne, surtout sur les convolutions coopératives. La voie de repli et les passes qui gagnent sont utiles. La réécriture généralisée GLSL Expand est arrêtée. |
| MNN Vulkan, IREE, Burn, NCNN de comparaison | MNN et NCNN passent des blocs FP32. IREE exécute certains graphes, parfois sans MMA. Burn a exécuté des portions via WGPU. Les preuves isolées ne montrent pas une intégration de lecture supérieure. Ils restent des archives de comparaison. |
| CubeCL, Slang RHI, Triton Vulkan | Primitives et explorations intéressantes. Le support, l’intégration des files, les formats et la performance complète décident. Aucun de ces chemins n’est requis par la cible portable actuelle. |
| SYCLomatic/AdaptiveCpp, MLIR, TVM, Polygeist, voie maison de graphes | Distinguer conversion syntaxique, capacité de compiler un noyau sur la cible, exécution intégrée et performance. Les meilleurs microbancs n’établissent pas une lecture universelle. La recette maison de graphe et les contrats de dispatch sont réutilisables dans le port Slang/Vulkan. Les autres voies restent au point d’arrêt. |

[Campagne portable](portabilite-kirari-20261130/README.md) · [Archives et étapes anciennes](OBJECTIF-NVIDIA-PORTABLE-20261130.md#ancienne-campagne-de-comparaison)

### 4.3 Interop, repli et coûts mis en évidence

Les sondes ont vérifié le partage de `VkMat` et de tampons Slang sur le dispositif NCNN, puis l’emprunt du vrai contexte Vulkan. L’ingestion H.264 sous Vulkan a passé une comparaison NV12 et PTS. La voie lecteur employant un module optionnel a exercé une vraie lecture combinée, une erreur de chargement, un seek et une fin de fichier P010. Le ticket de dépendances doit être publié avant le dispatch, le ticket de fin uniquement si ce travail est parti. Le repli spécial se tente une fois et garde les ressources valides. Une annulation et une perte du périphérique restent des cas dédiés.

Pour le comparatif de lecture, fixer **SPAN Balanced, RIFE 4.25 ×4 fixe, grade HDR actif, TemporalFix off et Afficher les FPS actif**. Garder source, même fenêtre PTS, résolution, cadence, échelle et conditions d’affichage. Les mesures historiques Auto Instantané ont leurs propres recettes. Les rapports d’export n’établissent pas un débit de lecture.

| Mesure locale Linux/RTX 4070 Ti | Ce qu’elle montre |
|---|---|
| SPAN portable scalaire à environ 533–539 ms médian sur les passages cités, contre environ 32,2 ms pour le plan Vulkan optimisé chargé dans le lecteur | L’agrandissement scalaire domine cette recette lente. Il faut remplacer les convolutions incriminées et vérifier leur consommateur. |
| RIFE NCNN à chaud, 29,53 ms médian et 32,79 ms p95 sur 77 soumissions | Horodatage posé dans le command buffer NCNN après ses dépendances. Les fenêtres englobantes de l’ancien lecteur incluaient une partie de l’attente. |
| Ingestion autour de 0,12 ms, grade autour de 0,93–1,11 ms en moyenne, warp autour de 0,86 ms, ring écriture autour de 0,26–0,29 ms et lecture autour de 1,48–1,65 ms, rendu GPU autour de 0,45–0,63 ms | Ordres de grandeur de passages instrumentés distincts. Le décodage matériel et l’attente des file/surfaces demandent encore une attribution séparée. |
| Colle RIFE compacte, compilation du shader autour de 2,6 s contre 28,3 s sur le passage lecteur cité | Les paquets compatibilité et compact ont des clés et empreintes distinctes. La voie compacte se sélectionne si ses fichiers sont valides. L’ancien paquet reste un recours. |
| Fermeture à chaud origine → compact → compact → origine, 18,19 s → 0,17 s → 0,15 s → 17,98 s | La mesure localise l’attente dans `vkDestroyDevice` avec le pilote testé. La latence de lecture RIFE à chaud varie peu. Le pilote reste un élément de la recette. |

Une surcouche privée corrige les scopes où les requêtes Vulkan incluaient des attentes. Elle passe 154 assertions sur cinq cas et son véritable lecteur a été lancé sur la RTX. Conserver cette preuve séparée du chemin publié. Le test d’erreur d’artefact avec reprise et le test de cadence doivent suivre toute intégration du prototype.

[Coût du lecteur et fermeture](portabilite-kirari-20261130/diagnostic-nvidia-x4/vulkan-reader-host/README.md) · [Contrat d’intégration](../src/gpu/vulkan/backend/shared_models/INTEGRATION.md) · [Coûts et profil HDR ×4](portabilite-kirari-20261130/diagnostic-nvidia-x4/README.md)

### 4.4 SPAN Balanced portable · problème, résultat et expérience suivante

Le vrai plan 4K de lecture a l’empreinte `f2a1ce6498adc70f`. Il comporte 36 dispatchs et utilise l’accumulation FP16 pour les HALO concernés. Un microbanc historique FP32 a un autre profil. En remplaçant les seize C1/C2, dont quatre vues avec pas 256, le port Slang donne les **24 883 200 mots FP16 de sortie 4K exactement identiques** au stock. L’oracle indépendant FP32 donne environ 75,45 / 78,80 / 74,32 dB par canal sur cette image.

Le banc résident origine → candidat → candidat → origine donne **23,53 / 26,58 / 27,66 / 25,66 ms**. Le candidat coûte 2,01 à 3,05 ms de plus sur cet essai. Le témoin reste le choix de performance. La différence de latence peut venir du codegen, des accès, de la pression registres ou du déroulage. Les preuves suivantes séparent ces hypothèses.

1. **Spécialiser les paramètres d’adressage.** Quatre valeurs, largeur, hauteur, pas d’entrée et de sortie, étaient lues via push constants. Le Slang qui les spécialise à la création du pipeline passe de 110 à 38 sites `OpLoad`, avec MMA et barrières Slang identiques. Trois tuples couvrent les seize dispatchs. Vérifier la parité et mesurer l’ancien Slang face au Slang spécialisé.
2. **Laisser le pilote décider du déroulage final.** Deux boucles d’épilogue passent de `[ForceUnroll]` à `[unroll]`. Cette variante garde les quatre constantes de spécialisation, les 16 MMA statiques et le même ordre de calcul prévu. Le nombre de sites statiques change, et les boucles réexécutent les opérations. Mesurer seulement ce facteur après parité.
3. **Optimiser la frontière avec le consommateur.** Si un résultat isolé gagne, vérifier les cas denses et stridés, puis la lecture entière et la qualité sur plusieurs entrées. Une future fusion C1→C2 peut refaire le halo de C1 ou conserver trop de données vivantes. Mesurer l’occupation et L2 avant de la promouvoir.

[Graphe acc16 et ABBA](portabilite-kirari-20261130/kirari-bake/span-slang-halo-network/README.md) · [Adressage et déroulage](portabilite-kirari-20261130/kirari-bake/span-halo-acc16-attribution/README.md)

### 4.5 RIFE 4.25 B4 portable · supprimer la matérialisation de X4

Dans le prototype NCNN, la colle de B4 produit un grand X4 planaire FP32. À 1920×1088, il occupe 233 963 520 octets, environ **223 Mio**, et devient l’entrée de la convolution suivante. Le coût logique d’écriture et de lecture ne donne pas les octets DRAM. La solution issue du `glue_staged` CUDA répartit la préparation par tuiles, garde deux tranches K=16 en mémoire partagée et calcule la projection à pas 2 dans le même dispatch.

- Les deux produits du **nœud 65** sont l’activation HWC16 FP16 960×544 pour la convolution suivante et le flot compact HWC4 FP16 1920×1088 pour la tête. Le shader reprend l’ordre MMA et les arrondis du noyau CUDA capturé. Le SPIR-V de la sonde a 20 sites `GLSL.std.450 Fma`. `OpFmaKHR` propose un contrat d’arrondi unique quand la capacité et l’extension sont actives. La voie générique mérite une comparaison par pilote.
- Le **nœud 66** et les huit résiduels qui suivent ont une preuve RTX avec entrées issues de CUDA. Le nœud 66 reproduit 4 177 920 mots, les huit résiduels 33 423 360 mots. La tête reproduit 8 355 840 mots de flot et diffère sur au plus 30 mots de masque à 1 ULP dans la paire de référence.
- Le premier raccord aurait converti en entier les deux encodages E et quatre Y NCNN vers le layout CUDA. Ce détour représentait au minimum **150,41 Mio de trafic logique** lorsque les encodages sont neufs. La variante privée lit les vues FP32 pack1/4 et leur `cstep` réel, puis arrondit chaque lecture à FP16. Elle enregistre 65→66→huit résiduels→tête dans un seul `VkCompute`. Deux tampons HWC32 alternent entre résiduels. Le flot et le masque rejoignent les vues prévues du lecteur.
- Le prévol CPU confirme 1 904 lectures et arrondis, les gardes de formes, la réflexion des 12 descripteurs/12 mots push et les deux spécialisations. Les véritables objets hôtes CUDA archivés reproduisent exactement les 2 304 mots, 16 biais et 16 pentes du nœud 65 du paquet Slang. Le même témoin indépendant reproduit les 2 304 mots et 64 biais/pentes du nœud 66 capturé sur GPU. Pour le nœud 65, la relecture du tampon GPU et la parité des deux sorties restent à faire.

La première qualification doit comparer les deux produits 65 bit à bit à CUDA sur l’entrée archivée. Ensuite propager les deux aux consommateurs réels, vérifier la qualité de sortie et la garde du masque. Chronométrer B4 entier avec sa tête et ses tampons de lecture, puis faire une lecture HDR ×4, avec des états d’encodage froid, réutilisation d’une image, réutilisation des deux et reprises de cadence. Le relevé par bloc historique sur un instant réutilisé donne B4 9,05 ms, B3 3,86 ms, colle cumulée 6,10 ms et warp 0,40 ms. Quand les deux encodages sont recalculés, la somme des colles est 7,06 ms. Ces données servent à choisir l’expérience. Le test actuel reste privé et le premier lancement GPU a été refusé par le contrôle automatique sur la condition des quatre jalons fonctionnels.

[Nœud 65 et oracle CUDA](portabilite-kirari-20261130/kirari-bake/rife-capture-bridge/b4-native-glue65/README.md) · [Raccord direct NCNN](portabilite-kirari-20261130/kirari-bake/rife-capture-bridge/b4-native-glue65/FRONTIERE-NCNN.md) · [Provenance indépendante des poids](portabilite-kirari-20261130/kirari-bake/rife-capture-bridge/b4-native-glue65/POIDS-NATIFS.md) · [Nœud 66 et consommateurs](portabilite-kirari-20261130/kirari-bake/rife-capture-bridge/b4-native-stride2/README.md)

## 5. Les recherches qui ont changé le plan

### 5.1 mpv-AnimeJaNai

Le travail amont a servi de source d’idées et d’expériences. L’analyse suit les techniques transférables, leurs prémisses et les preuves Kirari obtenues.

| Idée | Reprise et verdict Kirari |
|---|---|
| Filtre de confiance, découpages et réutilisation TemporalFix | La fenêtre et la tête N2 montrent un potentiel. N3 dans un autre bloc a échoué la qualification. Mesurer les cas réels et maintenir le garde-fou de fidélité. |
| Présélection des tuiles | Extraction et validateur CPU, sondes GMFSS/RIFE/SPAN. Mesurer quelles tuiles sont réellement gardées à temps, puis le service et la netteté à PTS fixes. |
| Arène split-K GMFSS | Prototype CPU conservé. Aucun split utile dans le chemin examiné. Réouverture si une capture établit une économie d’au moins 10 Mio. |
| Ordre spatial des blocs | Sondes CTA GMFSS et SPAN. Parité stricte, effets aux bords, L2 et service du consommateur restent nécessaires. |
| Réorganisation des phases RIFE/GMFSS | RIFE D1 reproduit 27 156 480 mots FP16 sous deux consommateurs. Un appariement coûte +10,14 %, l’autre change de −0,17 %. Les registres augmentent de 80 à 122. La voie de référence reste en place. |
| Réductions, dispersion et occlusions | La sonde GMFSS a confirmé l’ordre sur 16 destinations C8 dans les slots étudiés. Les collisions non couvertes et le rendu complet restent un autre problème. |
| Alias FP16, FP8 et halo UV | Le prototype alias SPAN compile. FP8 conserve son propre contrat qualité. La conversion/halo UV donne un levier seulement si une trace du vrai lecteur montre un coût de copies, avec couleurs et durées de vie intactes. |

Un échec de parité doit rester enregistré avec le contexte. Pour une nouvelle organisation explicitement approximative, fabriquer un A/B aveugle avec mêmes PTS, garder l’oracle indépendant et juger contours, grain, scintillement, occlusions, aplats et conservation du trait. La hausse de PSNR et la baisse d’erreur de stress se contrôlent par image et par sortie intermédiaire.

[Analyse amont](tfix-libaji033-20261130/ANALYSE-AMONT-MPV-ANIJ.md) · [État expérimental compilé et mesuré](tfix-libaji033-20261130/ETAT-IMPLEMENTATION-MPV.md) · [Comparaison visible](tfix-libaji033-20261130/comparaison-visible/README.md)

### 5.2 Slang face à CUDA

La recherche séparée a constitué une table CUDA → Slang et un ensemble de sources primaires pour les blocs réellement utilisés. Slang ajoute la possibilité de partager des interfaces et génériques entre API, d’exprimer les capacités par cible, d’exposer les liaisons par réflexion et de spécialiser les paramètres du pipeline. Les wrappers et les variantes cibles restent utiles dès qu’une garantie numérique ou une instruction est spécifique.

- **Priorités par niveau.** Dans une invocation, tenir l’accumulateur et son épilogue dans les valeurs privées. Dans un sous-groupe, utiliser les primitives `Wave` pour les échanges et `CoopMat` pour les fragments. Dans un groupe, placer le halo et les tranches consommées en `groupshared`. Entre dispatchs, déclarer correctement disponibilité et visibilité. Les lanes actives, les tailles garanties et les formes de coopmat diffèrent selon les pilotes.
- **Spécifiques CUDA.** Les TMA, WGMMA, `cp.async` et autres leviers d’une architecture peuvent demander un chemin garde-capacité. La qualité de l’interpolation texture dépend de ses règles d’arrondi. Le contrat explicite de FMA se vérifie dans l’IR et les capacités du périphérique. Un CUDA Graph et un command buffer Vulkan réutilisé n’ont pas la même interface de mise à jour des paramètres. Conserver les descripteurs, leur durée de vie et le plan d’ordonnancement effectif.
- **Témoignages mesurés.** Le port OIDN de NVIDIA compare 35,89 ms CUDA à 24,39 ms Slang/Vulkan en 4K haute qualité sur RTX PRO 4500. Son premier port Slang était plus lent que le GLSL stock. La réduction des dépendances et la génération des boucles contribuent aux variantes finales. Le KIT publie des résultats Vulkan plus rapides sur RTX 4070 pour son implémentation, proches du natif sur RX 7900 XTX et en retrait sur RX 6800 XT et Arc B580. Un signalement NCNN montre aussi une régression coopmat différente sous Windows et Linux sur le même GPU.
- **Mesurer le bon niveau.** Distinguer octets logiques, instructions mémoire, compteurs L1/L2, trafic externe et placements de registres. Si les octets logiques baissent et la DRAM reste stable, la voie initiale peut déjà être servie en cache. Plus de shared ou de registres peut réduire l’occupation. Les compteurs et, quand disponibles, les propriétés du pipeline compilé aident à attribuer un gain.

[Étude Slang avec table, sources et tests discriminants](portabilite-kirari-20261130/SLANG-FACE-A-CUDA.md) · [Résultats OIDN NVIDIA](https://github.com/nvpro-samples/vk_oidn/blob/main/docs/validation_and_performance.md) · [Étude du KIT](https://publikationen.bibliothek.kit.edu/1000195383/185641879) · [Signalement NCNN](https://github.com/Tencent/ncnn/issues/6501)

### 5.3 Ce qu’on a corrigé dans notre méthode

| Constat | Règle de reprise |
|---|---|
| Nous avons rapproché un microbanc SPAN FP32 d’un plan lecteur à accumulations FP16. | Authentifier la recette réellement chargée et sa précision avant de transposer une mesure. Le banc acc16 utilise l’artefact effectivement chargé. |
| Des horodatages de la timeline incorporaient une attente et gonflaient les fenêtres imputées au modèle. | Poser les requêtes après les dépendances dans la soumission concernée et garder en parallèle le temps de service vu par le lecteur. |
| Les premiers résultats de décors comptaient surtout la couverture. | Juger la continuité d’images consécutives, le déplacement de matière et les disocclusions. L’atlas manuel et le témoin RIFE donnent des références séparées. |
| Un essai de portée étroite a été résumé trop tôt par « 100 % ». | Nommer précisément le profil couvert, les états, la plateforme, la représentation et les preuves encore nécessaires avant promotion. |
| Des comparaisons de ports ont pris la parité ou la vitesse d’une primitive pour la vitesse du lecteur. | Vérifier les frontières, conversions, temps d’attente, rythme et fidélité. Pour les ports numériques, comparer la sortie du consommateur réel. |
| La colle RIFE écrivait une activation pleine taille avant un consommateur immédiatement suivant. | Calculer la même frontière par tuile dans la fusion, lire les layouts NCNN directement et vérifier le trafic réel. |
| Un moteur pouvait avoir le bon fichier plan et des preuves de construction incomplètes. | Invalider le cache brut en l’absence de reçu valable, publier des rapports complets et tester les échecs tardifs et la reprise cache seul. |

## 6. Publication, versions et branches à préserver

### 6.1 Ce que prouve la prérelease

La prérelease publique `v0.13.0-rc.11` pointe sur `fb6b1b58d4d3054904bbaff3ec60e23b322b2168`. Son moteur public `trt-ade577c98c9a` est TensorRT 11.5.0.63. Le module Linux inspecté annonce ABI `0x42` et layout `0xb7be1118b57903de`. Les archives Linux, les versions, les 16 ONNX et le contrat de distribution ont été vérifiés. Les essais sur RTX Ada couvrent plusieurs recettes distinctes, dont refus de cache vide sans constructeur, reprise chaude, SPAN Performance froid et lecture HDR ×4 à chaud. L’essai HDR ×4 public utilise RIFE 4.25 fusionné, SPAN Balanced natif, grade avant warp, Wayland et FPS visibles. La fenêtre dure six secondes, sa grille a 497 positions et onze plans sont restés inchangés.

Le paquet Windows 11.5 a une preuve **CPU et distribution**. Le ZIP et l’index signé, le module PE x86-64, les versions et les 16 modèles communs ont été contrôlés. La CI construit et exerce la fumée du ZIP et de l’installateur. Une RTX sous Windows doit encore vérifier le chargement effectif des DLL, le constructeur officiel à froid, l’Inspector et le SHA, la reprise cache seul, Vulkan en repli, HDR, seek et présentation. Distinguer une première prérelease et une release stable. Une mesure Ada Linux ne qualifie ni Windows ni Ampere/Blackwell, Radeon, Intel ou Apple.

Les workflows fournissent deux voies. `release.yml` lie la version CMake et l’étiquette au bon commit, demande la CI, les règles, les tests et la fumée, puis publie les archives et l’index. `release-rapide.yml` permet le parcours de prérelease avec ses gardes propres. Pour les deux, vérifier les octets du paquet obtenu, les bibliothèques et la signature avant d’en tirer une conclusion. La dernière qualification de RC11 peut être rejouée sur ses archives. Le journal de CI seul ne remplace pas un démarrage et un passage sur RTX.

Le prévol distribution Windows se rejoue avec `python -B reports/portabilite-kirari-20261130/diagnostic-nvidia-x4/rc11-windows-distribution/check.py` et les archives RC11. Les options `--assets` et `--receipts` permettent de pointer vers des archives restaurées. Le contrôle sur le poste Windows utilise le répertoire installé et le SM réel selon le mode d’emploi du banc.

[Publication Linux RC11](nvidia-stack-upgrade-20261130/RC11-LINUX-PUBLICATION.md) · [Prévol Windows et commandes](portabilite-kirari-20261130/diagnostic-nvidia-x4/rc11-windows-distribution/README.md) · [Workflow régulier](../.github/workflows/release.yml) · [Release rapide](../.github/workflows/release-rapide.yml) · [Signature](../docs/signature-des-releases.md)

### 6.2 Construire et distribuer le constructeur sur Linux et Windows

Le choix Linux est le téléchargement du petit paquet officiel NVIDIA après acceptation de la licence. Le lecteur prépare sa propre installation et ses caches, sans exiger d’installer le paquet système. Windows conserve le constructeur prévu par son produit et son paquet. Le fichier `versions.env`, les locks de distribution et les empreintes des bibliothèques, du module et des poids font partie du contrat. Pour le diagnostic, distinguer la bibliothèque de développement disponible sur le poste, par exemple NVRTC 13.5.37, de celle du paquet précisément mesuré, par exemple 13.4.92 sur une recette antérieure. La mise à jour des dépendances vise d’abord la cohérence et la fraîcheur de l’application.

Les plans locaux et les plans importés signés ont des chemins distincts. Un plan importé doit être compatible avec les manifests, les tactiques et le runtime attendus. La distribution éventuelle de plans certifiés GMFSS ou DistilDRBA nécessite une décision explicite et un contrôle des licences et des signatures. La construction locale, la reproductibilité, les replis et le cache chaud restent des preuves utiles même lorsqu’un plan certifié existe.

### 6.3 Correctif de reçus TensorRT

Le défaut reproduit avec le vrai cache et un faux constructeur sur les sources `6a7fe551` permettait dans certains cas au mode cache seul d’auto-attester un plan brut sans reçu, ou à un build de réussir avec rapport incomplet. Au départ, cinq des huit scénarios ciblés échouent. Le correctif exige un journal de construction complet, un Inspector avec couches et liaisons, retire les reliquats avant reprise et refuse la publication si le nouveau SHA ne peut pas être écrit. La présence d’un reçu brut est vérifiée à la reprise. La voie ordinaire garde la vérification accélérée par estampille. Les plans certifiés gardent leur garantie propre.

Le patch adapté à `6a7fe551` passe les **8 cas ciblés / 92 assertions**, puis **221 cas / 5 238 assertions CPU** avec les graphes réels. Deux injections indépendantes d’échec en fin de publication valident le refus `FileUnwritable`, puis le refus cache seul même si le plan d’un octet a été renommé. L’ancien lien RC11 privé a, séparément, déjà validé la réparation de `conf` sur RTX.

La copie isolée `build/chantier-nvidia/upgrade-11.5-20261130/builder-hardening-main-6a7fe551-GDKved` regroupe le patch des reçus et le patch de pile 11.5 adapté au même commit. Le premier prévol Release à en-têtes 11.5 a échoué de façon attendue avec la source 11.3. Ajouter le patch de pile complet est la correction, avec ses contrats de versions, d’identité, de distribution et de tests. Le binaire à qualifier doit ensuite être compilé avec le constructeur brut effectivement activé, et son reçu doit lier `source_revision`, les deux SHA de patch, `CMakeCache.txt`, `compile_commands.json`, `versions.env`, l’application et le module. La présence de `RAW_VENDOR`, `NO_FALLBACK` et de l’empreinte officielle b63 doit être vérifiée dans les options réellement compilées.

**Dernier état contrôlé du build.** Le premier binôme d’amorçage 11.5 a été produit. Le cache CMake ultérieur affiche `RAW_VENDOR=ON` et l’export des commandes. Le journal de reconstruction raw est alors encore vide et aucun reçu du binôme n’est présent. Présenter ce lot comme « relink raw et attestation ouverts » jusqu’au lien effectif et à la vérification des SHA. Le lanceur a déjà passé les contrôles CPU d’identité et de refus de mélange de binaires.

Le lanceur HDR ×4 utilise un reçu authentifié et exige son SHA. Il refuse un lecteur ou un module échangé, un ancien prévol au mauvais reçu et un binaire sans les options requises. Le profil de contrôle est créé à part. Il ne faut pas semer les caches du lecteur de la personne qui utilise la machine.

[Patch et preuves CPU](nvidia-stack-upgrade-20261130/builder-receipts-hardening/README.md) · [Patch de la pile 11.5](nvidia-stack-upgrade-20261130/kirari-stack115-candidate-6a7fe551.patch) · [Recette HDR et reçu du binôme](portabilite-kirari-20261130/diagnostic-nvidia-x4/tfix-s3-full-receipts/README.md)

### 6.4 Branches expérimentales et chantiers arrêtés

Le clone contient `origin/codex/dev-coreml`, `dev-cuda-direct`, `dev-hip`, `dev-nvof`, `dev-slang`, `dev-triton` et `dev-zml` à `17b30e45` au relevé, ainsi que `origin/codex/dev-gmfss-rife-hybrid` à `4b7e15a6`. Les premières branches de conservation peuvent partager un même point initial. Les expérimentations ultérieures existent aussi dans le worktree et les rapports. Vérifier la dernière révision de la branche et l’existence effective du code avant de l’utiliser comme point de reprise.

Le choix autonome CUDA direct et les autres moteurs expérimentaux ne font plus partie du choix stable de Kirari. Les noyaux CUDA qui composent le moteur TensorRT restent essentiels. Vulkan garde son rôle de repli. Les modes hybrides GMFSS/RIFE sont conservés à part. L’export, les autres runtimes, la campagne GLSL Expand et les conversions qui n’ont pas gagné restent au point d’arrêt défini dans leur dossier. La page des chantiers en pause contient aussi des autorisations antérieures ponctuelles, par exemple Triton, dont le périmètre et la date importent.

[Moteurs](../docs/moteurs.md) · [Points d’arrêt](../docs/chantiers-en-pause.md) · [Avant la 1.0](../docs/a-faire-1-0.md)

## 7. Flux optique, décors, plaques et grade HDR

### 7.1 Quelles fonctions reprendre

La branche NVOF vise à proposer une carte de scène matérielle par paire et à suivre des mouvements de caméra, éléments locaux, occlusions et lueurs. Une preuve peut arriver après la décision d’un instant. Il faut mesurer le taux de résultats disponibles avant échéance, leur réutilisation et leur âge. Un résultat de scène arrive avec l’identité de source, de paire et d’époque pour empêcher les reprises sur un seek ou une coupe.

- **Calques de décor.** Une affine globale décrit un mouvement dominant et un modèle secondaire peut suivre un autre plan. Un motif périodique peut avoir plusieurs phases plausibles. Les zones de premier plan, les plis, déformations et portions ambiguës peuvent conserver le résultat de RIFE. Contrôler une bande près de la silhouette et ses disocclusions. Les seuils de cohérence géométrique et le retour vérifié à temps sont deux contrôles distincts.
- **Plaques.** Une plaque est une reconstruction destinée à la présentation. Garder source, SPAN canonique, caches et entrées NVOF exempts de pixels déjà reconstruits par la plaque. Appliquer le résultat sur une vue ou copie de présentation clairement identifiée. Garantir provenance et durée de réutilisation avant d’élargir le masque.
- **Lueurs HDR.** Une lueur doit être supportée par l’image et s’éteindre lorsque la preuve disparaît. Distinguer la lueur réellement transportée, la géométrie résultant d’un déplacement de calque et la persistance temporelle de l’historique HDR.
- **Ordre du grade.** Tester grade avant warp, interpolation puis grade et garde sur les vraies images à PTS comparables, avec calques désactivés et actifs en contrôles séparés. Une qualification peut observer une interaction. Pour changer l’ordre par défaut, il faut la continuité d’activation, d’extinction et de cadence, ainsi que les cas SDR/HDR et overlays. TemporalFix se situe en amont et peut modifier l’entrée du détecteur. C’est une variante à mesurer sur le même plan.

[Carte de scène](../docs/carte-de-la-scene.md) · [Contrat de plaque et provenance](nvof-decor-20261128/suivi-local/plaque-grade-contrat.md) · [Ordre du grade](nvof-lumieres-2026-11-28/grade-order.md)

### 7.2 Cas de reprise prioritaire · plan latéral du grillage

Le cas demandé est le plan de `Nia Liston`, épisode 7, personnage de profil marchant devant un grillage qui défile, autour de 21:05–21:09. La bonne édition est celle qui contient ce plan. Les fichiers étudiés ont une fenêtre de lecture vidéo seule d’environ **1266,557–1270,019 s**. Les premiers passages ont élargi l’admission de cartes et de calques, notamment 39 paires puis 91–92 et environ 90 cartes enrichies sur deux passages. Tatoub a ensuite confirmé un défaut visuel restant, vitesse irrégulière et morceau non corrigé près du personnage.

Sur l’analyse continue ultérieure, trois instants ont admis le secondaire dans la fenêtre, à **1267,120**, **1267,6205** et **1269,122 s**. Sur la lecture instrumentée, 106 raffinements secondaires sont partis, 101 résultats ont été relus après leur décision et quatre cartes au total ont été enrichies. Les trois instants peuvent retrouver la phase selon le proxy géométrique. Le rendu conserve des mouchetures et alterne avec des images RIFE. Ces résultats expliquent pourquoi la couverture seule n’enseigne pas la qualité du glissement.

L’atlas manuel 2× prouve ce que peut faire une translation cohérente. Il est bâti avec les vraies images, une affine cumulative et des masques qui excluent l’acteur et son empreinte de filtre. Le panneau oblique et les parties sans preuve restent au témoin. Il sert de référence pour une détection automatique locale, multi-plans ou parallaxe.

Pour reprendre, émettre le secondaire suffisamment tôt, tracer le retour avant décision, transporter texture et masque dans les coordonnées du décor et contrôler les PTS consécutifs. Exiger une garde RGB, l’exclusion du volume balayé par l’acteur, des tests de disocclusion, de bord et de coupe, et une vitesse cohérente du grillage. Tester ensuite l’idée de détection après TemporalFix sur la même quantité d’images et sur un plan témoin de mouvement organique. Le CLI `tools/bench/qualite/nia_motion_campaign.py --dry-run` dans le checkout expérimental prépare la campagne CPU. Les commandes de lecture et les journaux se trouvent dans la qualification.

[Lecture continue aux mêmes PTS](nvof-decor-20261128/suivi-local/video-continue-pts-exacts-20261129.md) · [Transport du secondaire](nvof-decor-20261128/suivi-local/secondary-transport-coherent-20261129.md) · [Atlas manuel](nvof-decor-20261128/suivi-local/nia-plan-manuel-20261129.md) · [Captures et critères](nvof-decor-20261128/qualification-calques-et-captures.md)

### 7.3 Cas de reprise du grade · extinction d’une lueur

Le montage synthétique 1080p à 24000/1001 a reproduit une traîne de lueur d’environ 0,58 s après le premier zéro. Le code historique combine une descente de 700 ms de `EffectMask::sure_level_`, une recherche de preuve de paire précédente jusqu’à 250 ms dans `EffectBook::for_source` et un classement Effet lissé. Le correctif expérimental doit pouvoir retirer le masque quand l’image courante et les preuves temporelles ne soutiennent plus l’effet. Conserver les témoins pulse, sans-pulse, noirs et zones hors halo.

Le témoin source seule et RIFE 4.25 ×2 avec grade écran et capture vidéo seule passent dans leur périmètre. Le cas SPAN + grade avant warp + calques/plaque reste rouge dans le diagnostic intégré. Une ablation laisse NVOF et guide actifs, coupe calques/plaque et passe, avec halo calme p95 maximal **0,0471 ΔE ITP**. Cela oriente le travail vers l’interaction spatiale. Reproduire avec les filtres et les coordonnées de calques tracés avant de changer le classifieur de lueur.

Pour observer le signal PQ, relire une image vidéo seule déjà rendue. Un second appel au grade peut avancer l’historique de `2-area.hook` et de ses suiveurs. Contrôler l’invariance d’une observation avec A,B,C et A,B,B,C. Faire jouer les portes d’extinction et de transport en continu au même PTS. La réintégration de release exige les preuves géométriques, temporelles et la cadence. En attendant, les correctifs restent isolés.

[Lueur après extinction](nvof-lumieres-2026-11-28/afterglow.md) · [Ablation et diagnostic intégré](nvof-lumieres-2026-11-28/prewarp-integrated-diagnostic.md) · [Observation de l’historique du grade et plaque](nvof-lumieres-2026-11-28/grade-history-observer-and-plate.md) · [Qualification](nvof-lumieres-2026-11-28/qualification.md)

## 8. Compétences, outils et mode d’emploi

Le dépôt embarque les compétences Kirari sous [`.agents/skills/`](../.agents/skills/). Le profil du poste ajoute des compétences NVIDIA et des outils Codex. L’état d’un outil local peut changer entre postes et entre sessions. Vérifier le fichier réel et le mandat du chantier. Une compétence donne un protocole, un outil donne une mesure, un reçu donne la preuve associée à un passage.

### 8.1 Compétences Kirari versionnées

| Compétence | Moment où l’ouvrir | Comment elle s’applique ici |
|---|---|---|
| [`kirari-context-efficiency`](../.agents/skills/kirari-context-efficiency/SKILL.md) | Reprise longue, gros diffs, journaux de construction et bancs multi-étapes | Identifier le prochain jalon avec ses preuves et fichiers. Indexer localement les logs complets, lire la tranche utile et préserver les sorties exactes. Garder un manifeste et une matrice contrat→preuve. |
| [`kirari-gpu-bench`](../.agents/skills/kirari-gpu-bench/SKILL.md) | Temps GPU, service, microbanc ou lecture réelle | Définir résultat, seuil et arrêt avant de réserver la carte. Même profil Release, mêmes ressources et précisions. Alternance ABBA, logs bruts, CPU/GPU et présentation séparés. |
| [`kirari-gpu-interop`](../.agents/skills/kirari-gpu-interop/SKILL.md) | FFmpeg/Vulkan/CUDA, NVDEC, libplacebo, files, sémaphores, slots | Relever propriétaire et consommateur de la ressource, valeurs de timeline, queues, accès et heure de réutilisation. Dans le prototype, trace des frontières NCNN et après les waits. Exercer seek, repli et fermeture. |
| [`kirari-model-optimization`](../.agents/skills/kirari-model-optimization/SKILL.md) | Transformation d’ONNX, quantification, partitions, précision | Fixer source et poids par SHA. Inspecter le graphe, les liaisons et son oracle FP32. Tester le découpage TemporalFix, les îlots FP32 et les choix TensorRT sans mélanger recettes. |
| [`kirari-nvidia-qualification`](../.agents/skills/kirari-nvidia-qualification/SKILL.md) | Tout noyau CUDA, plan, packaging et tactiques NVIDIA | Preuve ptxas avec registres, spill, stack et SM. Contrat et oracle indépendants avant le chronomètre. Inspector des moteurs NVIDIA. Capture/rejeu et repli qualifiés. |
| [`kirari-scientific-review`](../.agents/skills/kirari-scientific-review/SKILL.md) | Décision coûteuse ou attribution d’un écart | Formuler les contre-hypothèses, le témoin raisonnablement optimisé et le test qui peut réfuter la piste. Appliqué aux causes du SPAN acc16 et aux conclusions du comparatif. |
| [`kirari-video-quality`](../.agents/skills/kirari-video-quality/SKILL.md) | Réseau, warp, masque, cache temporel, ordre HDR, fidélité des pixels | Fixer les PTS, oracles, métriques par image et zones qui changent. Examiner contours, coupures, trames tenues, parallaxe, extinction. Séparer garde arithmétique et préférence visuelle. |
| [`trt-cpp-runtime-quickstart`](../.agents/skills/trt-cpp-runtime-quickstart/SKILL.md) | Charger un `.engine` et exercer les liaisons en C++ | Utiliser l’API TensorRT moderne des noms de tenseurs et des adresses, puis le contexte et le stream exacts. Vérifier layouts, tailles, I/O et durée de vie. |
| [`trt-onnx-quickstart`](../.agents/skills/trt-onnx-quickstart/SKILL.md) | Construire un plan et qualifier son ONNX | Relever version, precision, modèle SHA, profils et opérateurs. Comparer à ONNX Runtime. Faire un contrôle indépendant des canaux utiles quand le format ajoute du padding. |
| [`ponytail-review`](../.agents/skills/ponytail-review/SKILL.md) | Revue sur demande d’un diff déjà préparé | Chercher les abstractions et dépendances redondantes. Préserver slots, cadence, replis et preuves. Pour une spécialisation GPU, relier la revue au banc de la chaîne. |

### 8.2 Compétences complémentaires NVIDIA et Vulkan

Les noms ci-dessous servent à retrouver les procédures locales. Les étapes réellement exécutées se lisent dans les reçus de chaque modèle. Certaines procédures servent à choisir ou borner un essai.

- **Navigation et construction** — `nvidia-skill-finder` aide à trouver la procédure NVIDIA spécifique. `modern-cpp-cmake` cadre les cibles, presets et dépendances. `cuda-kernel-authoring` aide à dimensionner un noyau et vérifier ses bords. `choose-launch-configuration` relie géométrie, registres, partagé et occupation. Compiler en Release et conserver l’architecture émise.
- **Débogage des noyaux** — `debug-cuda-kernel-correctness` prépare un oracle et une reproduction minimale. `compute-sanitizer-diagnose-cuda-bugs` choisit `memcheck`, `racecheck`, `synccheck` et `initcheck` selon les modifications. Pour B4, archiver la référence exacte et les quatre rapports pertinents.
- **Optimisations du calcul** — `avoid-warp-divergence`, `optimize-global-memory-access`, `optimize-shared-memory-tiling` orientent les expériences avec les compteurs d’accès, de banques et de registres. `write-cuda-gemm-kernel` et `write-cuda-reduction-kernel` s’appliquent lorsque le format ou la fusion justifie un noyau propre. `kernel-cute-writing` vise CuTe DSL et a son propre outillage. Les preuves du projet distinguent CUTLASS/CuTe, noyaux CUDA directs et tactiques TensorRT.
- **Profilage et captures** — `gpu-profiling-workstation` oriente Nsight Systems, Nsight Compute, RenderDoc ou Tracy. `perf-nsight-systems` sert au chemin critique et aux files. `perf-nsight-compute-analysis` sert aux noyaux isolés. `perf-workload-profiling` aide à poser les événements et les plages NVTX. `perf-torch-cuda-graphs` donne un protocole de capture et de replay pour les prototypes PyTorch. Le lecteur C++ a ses propres captures et budgets.
- **TensorRT et cuDNN** — `trt-strong-typing-migration` fixe le type dans le graphe pour TensorRT 11. `trt-perf-analysis` assemble l’Inspector et les temps de couche. `trt-torch-quickstart` sert au prototype Torch-TensorRT si cette voie est testée. `modelopt-quant-recipe-search` exige une garde qualité et sépare les recettes PTQ. `cudnn-install` et `cudnn-compile-and-serialize` concernent les essais de plans cuDNN. `perf-optimization-casebook` fournit des précédents et pistes à vérifier sur la vidéo.
- **CompileIQ** — Les compétences `compileiq-bootstrap`, `compileiq-booster-pack`, `compileiq-search-space`, `compileiq-author-objective`, `compileiq-run-search`, `compileiq-debug` et `compileiq-validate-result` décrivent le prévol, le témoin d’injection, le choix du domaine, la fonction de score, la recherche et la validation indépendante. Pour Kirari, ouvrir ce chantier seulement sur un noyau isolé avec parité et variante de référence. Fixer la sortie invalide, les caches, la variance et le garde-fou de sélection. Une recette ACF qualifiée appartient à un compilateur et un profil.
- **Vulkan** — `vulkan-compute-sync` sert à choisir les dépendances entre producteurs et consommateurs, l’accès et le stage de la barrière, et le cycle de vie des images. Pour la lecture, préciser si le GPU emprunte la file du lecteur, si la soumission NCNN attend un signal et où le signal de fin est posé.
- **Recherche et documentation** — La recherche approfondie a servi à la table CUDA→Slang et aux études OIDN et KIT. Les sources primaires, les témoignages de première main et les essais Kirari ont des portées distinctes. Les compétences d’architecture, revue, débogage, stratégie de tests et documentation aident à maintenir le dossier de décision, chaque fois sur un objet précis.

### 8.3 Outils concrets et preuves qu’ils produisent

| Outil | Utilisation dans Kirari | Conserver |
|---|---|---|
| Git, GitHub, `git archive`, SHA-256 | Identifier base de code, versions et sujets. Préparer une archive isolée exacte et recoller une preuve à un commit. Inspecter les workflows et leurs artefacts. | Révision, diff, SHA, job et archives exactes. |
| `rg`, `rg --files`, Serena, clangd, CocoIndex | Recherche de texte et chemins avec `rg`. Navigation C++ par symboles et appels avec Serena ou clangd, une fois la base de compilation correcte. Recherche conceptuelle via CocoIndex, puis confirmation dans les fichiers réels. | Références de code et `compile_commands.json` du preset. Les modèles et builds restent hors index de code. |
| RTK, Context Mode, SuperCompress | RTK réduit les sorties ordinaires. Context Mode interroge de gros journaux localement par champs. SuperCompress contrôle la capacité de session et condense les extraits volontairement transmissibles. | Logs bruts et preuve de sortie de commande. Les sources exactes à modifier, poids, traces et données privées restent locales. |
| CMake, Ninja, Catch2, `clang-format-20` | Construire des cibles scindées, régler les dépendances du préfixe et les options réellement compilées. Exercer les contrats avec tests de production simulée et vrais ONNX. | Cache CMake, commandes, logs, tests ignorés avec leur cause, SHA binaires. Débogage pour l’itération, Release pour les mesures. |
| `nvcc`, `ptxas`, `cuobjdump`, `nvdisasm` | Générer les noyaux. Lire PTX et code machine effectif, examiner instruction, spill, stack, registres, partagé et SM. | Options, versions, log `-Xptxas=-v`, extraits désassemblés et correspondance à la capture. |
| `trtexec`, constructeur embarqué ou acquis, `IEngineInspector` | Vérifier les routes disponibles et dossiers runtime. Construire, inspecter, isoler la précision et tester les E/S. Enregistrer `--profilingVerbosity=detailed` et `--exportLayerInfo` lorsque le banc le permet. | Journal RUNNING/PASSED, rapport Inspector, plan, SHA, timing cache, shapes, tactiques, licences. |
| ONNX, ONNX Runtime, Polygraphy, GraphSurgeon, Netron, ModelOpt | Inspecter, dériver les modèles, isoler les sorties, produire un oracle indépendant et quantifier seulement avec le contrat qualité. | SHA des poids, liste d’opérateurs, comparaison par tenseur et par image, seuils et versions. |
| Slang, `pnnx`, NCNN, `spirv-val`, `spirv-dis`, `spirv-opt` | Émettre SPIR-V par cible et tester le module contre l’environnement Vulkan. Inspecter descripteurs, spécialisation, mémoire et MMA. Convertir et auditer les graphes NCNN avec vrai GPU et tampon résident. | Commandes, packages, version du compilateur et des SPIRV-Tools, modèle et module SHA, liste de couches et preuve des replis. |
| `nvidia-smi`, `vulkaninfo`, propriétés Vulkan et télémétrie locale | Identifier UUID, driver, GPU, mémoire, puissance, files, tailles de sous-groupe et formes coopératives. Vérifier le GPU réellement employé. | Situation de départ et de fin, capacités, conditions du bureau et événements de dérive. |
| Nsight Systems, requêtes Vulkan, NVTX, Wayland | Attribuer attentes, lancement, GPU et présentation. Poser les timestamps au bon niveau de la commande. Séparer mesure instrumentée et comparaison finale. | Trace brute, PTS, période de timestamp, confirmations, p50/p95/p99 et attribution. |
| Nsight Compute, RenderDoc, Tracy, Compute Sanitizer | Attribuer code machine, accès, occupation et coût CPU selon le moteur. Vérifier erreurs de mémoire, synchronisation ou durées de vie sur les chemins concernés. | Profils, compteurs, limites du pilote, résultats et code retour. |
| FFmpeg, FFprobe, FFV1, captures vidéo seules | Extraire ou décoder les PTS, préparer les fixtures et les séquences visuelles sans perte. Contrôler NV12/P010, matrice, gamut et PQ. Choisir la même fenêtre. | SHA source ou fixture, PTS exacts, commandes, provenance et artefacts d’image du banc. |
| Scripts `tools/bench/`, `tools/prepare/` et scripts privés sous `reports/` | Qualifier les recettes et reprises existantes. Vérifier l’option en regardant le code et l’aide. L’installateur des modèles partagés vérifie les empreintes et sépare les paquets. | Commande, profil effectif, témoin et résultat brut. Le script de recherche historique n’a pas valeur de réglage utilisateur. |
| NVIDIA MCP local, Codex et tâches parallèles | Le MCP local propose état GPU, versions et synthèses ptxas, Nsight et Inspector. Les agents traitent des modules indépendants en parallèle. Le fil Slang sépare la recherche spécialisée. | Identité des reçus et contexte des expériences. Les résumés remontent les éléments décisifs sans effacer les preuves. |

Sur ce poste, les essais mentionnent notamment CUDA `/opt/cuda`, TensorRT 11.5.0.63 dans le répertoire candidat, Slang `v2026.18.2`, SPIRV-Tools `2026.4`, NCNN `20261020` avec raccord privé et le préfixe de dépendances `/home/ta2b/ajp-deps-main`. Un autre poste doit retrouver les versions de sa recette. Pour les API externes, préférer les en-têtes effectivement chargés, la documentation officielle versionnée et `--help`. Le serveur documentaire CUDA hébergé reçoit des questions génériques. Garder la télémétrie, les fichiers de profils, sources privées et poids sur le poste.

Vérifier les outils sans ouvrir le GPU avant un banc, par exemple `command -v cmake ninja clangd rtk nsys ncu compute-sanitizer ffprobe spirv-val`. Les environnements Python historiques sous `~/.local/share/kirari-nvidia-tools/` et `~/.local/share/kirari-modelopt/` ne sont pas embarqués dans Git. Ils séparent inspection et recherche. Les mises à jour d’outils ou de compétences doivent avoir leur propre preuve d’installation et de compatibilité. Les intégrations CUDA MCP, Nsight ou les éditeurs tiers se jugent sur leurs fonctions réellement disponibles.

[Consignes de contribution](../AGENTS.md) · [Carte du dépôt](../docs/README.md) · [Scripts de banc](../tools/bench/) · [Étude de portage et sources officielles](portabilite-kirari-20261130/SLANG-FACE-A-CUDA.md)

## 9. Mode opératoire pour reprendre les commandes

### 9.1 Prévol local et lecture des reçus

Depuis la racine du dépôt, relever d’abord les sources et l’espace disponible.

```bash
git status --short --branch
git show -s --format='%H %s' HEAD origin/main
git worktree list
df -h . /tmp
rg --files --no-ignore build/chantier-nvidia -g '*receipt*.json' -g '*preflight*.json'
```

Le relevé récent donnait approximativement 31 Gio libres sur le volume du projet. C’est une mesure datée. Les traces de vidéo sans perte, les fatbins et les builds peuvent chacun occuper plusieurs Gio. Mesurer les dossiers concernés avec `du -sh` et identifier ceux qu’un banc peut régénérer. Conserver les preuves, archives signées, caches qualifiés et profils utilisateur. Un dossier de construction, un log ou un fichier de verrou existant ne démontre pas qu’un job est vivant. Utiliser son handle et les marqueurs de fin, et vérifier les binaires produits avant de redémarrer.

Pour un développement courant, configurer (au besoin avec le préfixe local des dépendances) `linux-prefix`, puis lancer la cible et les tests de son module. Les mesures se font en Release sur Linux ou sous le preset Release Windows pertinent. Le dépôt décrit les règles de sources, `-Werror`, formatage, présélection des tests et options. Les chemins des ONNX doivent être disponibles si une suite annonce un skip sur RIFE, GMFSS, DistilDRBA ou TemporalFix.

```bash
cmake --preset linux-prefix
cmake --build --preset linux-prefix
ctest --preset linux-prefix --output-on-failure
```

Le build `build-cpu` du candidat cache illustre une preuve autonome. Le constructeur y est un processus de test, la suite tourne avec les vrais graphes, et le module NVIDIA n’est pas chargé. Pour le build `build-release` de la pile 11.5, préserver le répertoire établi en section 6. Rechercher un SHA du nouveau binôme seulement après 1) la compilation raw ON avec les options vérifiées, 2) le lien des deux cibles, 3) le contrôle du nom et de l’empreinte officielle du constructeur et 4) la preuve versions/cache/commandes/binaires. Une option CMake activée dans le cache ne suffit pas à prouver que le module déjà présent a été relinké.

### 9.2 Qualification matérielle et dossier de mesure

L’accès matériel doit respecter l’état du poste. La compilation et le prévol CPU sont distincts du lancement GPU. Un lancement RIFE B4 a été refusé par le contrôle automatique parce qu’il appliquait la consigne de Tatoub d’attendre les quatre jalons fonctionnels. Lancer ensuite le banc quand son autorisation ou la condition applicable est établie. Ne pas prendre un contrôle de disponibilité de la carte pour une autorisation de lancer un essai.

Quand le créneau est ouvert, les bancs locaux emploient **les deux verrous existants**. Selon le runner, ils sont pris par le script. Éviter de les reprendre autour d’un script qui les prend déjà. Le GPU reste séquentiel et la priorité revient à la qualification NVIDIA. La préparation, la revue du code et les analyses locales avancent en parallèle.

```text
/run/user/1000/kirari-banc-zml-1000.lock
build/chantier-nvidia/rtx.lock
```

Chaque run doit avoir un répertoire neuf et un témoin. Relever commit/patch, binaire/module SHA, versions et matériel, source/période PTS, forme, opt-in, ordre HDR, caches froid/chaud et état du bureau. Utiliser un profil isolé. Pour la lecture, conserver le retour de présentation, le retard, les instants synthétiques, les répétitions volontaires, les manques et pertes. Mesurer p50, p95, si possible p99, et mémoire. Pour l’attribution d’une cause, faire une trace courte. Pour conclure sur la vitesse, faire des passages Release sans profileur, dans un ordre alterné et avec seuil fixé.

### 9.3 Démarrages utiles par chantier

| Si tu reprends… | Entrée de travail | Ce qui clôt le prochain jalon |
|---|---|---|
| Le constructeur 11.5 actuel | Section « Candidat issu de origin/main » de la recette HDR. Préparer `run_hdr.py --prepare` avec le reçu signé par empreinte pour les deux binaires. | Le prévol vérifie les empreintes exactes, 11 plans témoins et la grille. Ensuite seulement, le passage froid reconstruit cinq moteurs avec journal/Inspector/SHA, et le chaud confirme les 16 plans sans constructeur. |
| Le défaut d’écriture du cache | Patch `main-6a7fe551-receipts-hardening.patch` et rapport de reproduction, puis test exact dans une nouvelle archive. | Cinq scénarios trouvent le défaut sur le témoin. Huit cas passent sur le candidat. Réexercer l’erreur tardive et la reprise cache seul. |
| SPAN acc16 | `span-halo-acc16-attribution/prepare.py` et `span-slang-halo-network/run_locked.py --cpu-plan` sur les binaires à empreintes vérifiées. | Au GPU, parité image 4K à chaque variante, puis latences isolées, consommateurs et lecture. Identifier si la cause est le codegen ou un coût mémoire. |
| RIFE B4 | `b4-native-glue65`, `FRONTIERE-NCNN.md`, `POIDS-NATIFS.md` et vérificateur de la chaîne. | Poids lus en vrai au nœud 65, parité des deux sorties et des consommateurs, puis service B4 et lecture. Garde des bords, découpes, états d’encodage et masque. |
| GMFSS pur | Journaux du repli public et plan de la chaîne GMFlow→splat→GridNet. | Démarrage avec plan/authentification, parité et cadence sans basculer en RIFE. Tester le repli dans un bras séparé. |
| Le poste Windows | Rapports RC11 et `check.py` du prévol distribution, puis plans et runtime des vraies installations. | Qualification d’un poste RTX Windows signée et liée au même paquet, puis analyse des replis/reprises. |
| Le flux optique | Section 7, branches de conservation et traces des plans réels. | Échéance, fidélité continue, provenance de plaque, extinction HDR et comportement aux changements de scène. |

[Relance S3 HDR](portabilite-kirari-20261130/diagnostic-nvidia-x4/tfix-s3-full-receipts/README.md) · [SPAN acc16](portabilite-kirari-20261130/kirari-bake/span-halo-acc16-attribution/README.md) · [B4 CUDA→Slang](portabilite-kirari-20261130/kirari-bake/rife-capture-bridge/b4-native-glue65/README.md) · [Banc de qualité](../docs/banc-qualite.md)

## 10. Ordre conseillé pour la personne qui reprend

1. **Fixer la base, versions et reçu NVIDIA.** Boucler le binôme 11.5 exact sur `6a7fe551` corrigé. Les preuves CPU et relink RC11 accélèrent la revue. Qualifier la recette HDR ×4 du nouveau candidat, puis les scénarios RIFE/DRBA/GMFSS et le paquet Windows avec les bons matériels.
2. **Finir la boucle performance sur NVIDIA.** Priorité aux portions qui dominent le temps et où le gain est défendable. Réutiliser les mesures AnimeJaNai, les découpages, les captures et l’Inspector. Mesurer une variable à la fois et conserver les résultats négatifs.
3. **Fermer la géométrie de RIFE B4 portable.** La lecture directe NCNN, les poids hôtes authentifiés et les enchaînements 66–tête sont prêts pour une preuve matérielle unifiée. Ensuite passer à la recette complète, puis aux autres blocs et optimisations. Conserver les chemins qualité et fallback.
4. **Attribuer le coût SPAN et des frontières.** Mesurer les deux variantes acc16 de façon indépendante. En parallèle hors GPU, examiner les autres convolutions et les contrats de cache, descripteurs, files et présentation. Comparer les meilleurs chemins qualifiés Vulkan et NVIDIA à réglages identiques.
5. **Élargir le périmètre portable.** Une RTX fournit une comparaison commune. Tester AMD, Intel et Apple sur leur vraie pile. Choisir les formats, tuples coopératifs et replis par capacité. La traduction Vulkan vers Metal avec KosmicKrisp est une voie à qualifier, et Metal natif ne constitue plus une condition absolue.
6. **Réintégrer au vu des preuves.** Publier à partir d’une base et d’un paquet authentifiés. La release stable requiert les preuves matérielles de sa portée. Garder les prototypes et expériences de flux optique dans les branches de travail jusqu’à la qualification et l’accord applicables.

Dans une nouvelle mise à jour, noter ce qui a changé depuis ce document, le résultat, son périmètre, la limite et le prochain essai discriminant. Si une piste devient trop difficile sans expérience utile, expliquer le blocage avec la dernière preuve. Une optimisation qui rend une image différente doit avoir sa propre question de fidélité. Une implémentation qui passe aujourd’hui peut être maintenue comme témoin tant que le nouveau candidat est étudié.
