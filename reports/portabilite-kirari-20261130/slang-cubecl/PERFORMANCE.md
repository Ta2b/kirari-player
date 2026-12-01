# Comparatif portable : formes, témoins et protocole de débit

Kirari HEAD `198ac94c`, 30 novembre 2026. Ce second axe est indépendant des six fixtures de qualification initiales et ne réouvre pas le chantier NVIDIA Slang/Triton en pause. Les sources de production et les résultats historiques ne sont ni modifiés ni relancés.

## Périmètre représentatif de calcul

`tools/bench/kernel_portable/slang_rife/README.md` indique deux activations **HWC16 à demi-résolution** dans l'encodeur RIFE 4.25. À résolution source 1920×1080, la forme représentative est donc 960×540×16. Le présent corpus synthétique est FP32, stride HWC16 contigu, poids OIHW FP32, padding nul de la convolution, flot HWC2 en pixels et clamp de la warp. Il ne reproduit pas la suite d'opérateurs exacte de l'encodeur réel, qui utilise des activations/poids FP16 et des points d'arrondi propres. La forme est réelle ; le signal, les poids et la fusion conv+warp+gate sont synthétiques.

| Périmètre | Quantité analytique pour 960×540 C16 |
|---|---:|
| Éléments de sortie | 8 294 400 |
| Conv dense, stencil complet | 1 194 393 600 MAC ≈ 2,389 GFLOP, légèrement moindre aux bords |
| Entrée packée FP32 | 39 407 680 octets |
| Sortie FP32 | 33 177 600 octets |
| Intermédiaires supplémentaires du `split` | 66 355 200 octets résidents (C et W) |
| Écriture + relecture minimales supplémentaires du `split` | 132 710 400 octets logiques, pas une mesure DRAM |

Le `fused` fait conv+warp+LeakyReLU+mix en 1 lancement. Le `split` fait exactement la même expression en 3 lancements séparés (conv, warp, mix), avec matérialisation FP32 de C et W. Le dernier shader de mixage lit `gate` de l'entrée originale. Tous les calculs restent FP32 ; aucun changement de qualité pour mesurer un gain de fusion. Si la fusion perd, conserver ce résultat : réduction de trafic logique ne garantit ni moins de registres ni meilleur débit.

La fixture réaliste est générée par `perf_fixture.py` NumPy 2.5.5, PCG64 déterministe, oracle FP64 indépendant par neuf contractions matricielles et interpolation à quatre contributions ; entrée dyadique, stockage FP32. Le test du générateur contre l'ancien oracle Python est bit-identique sur 9 sorties (trois formes dont 1×1 et 1×7). Le checker traite en tranches d'un million d'éléments, contrôle SHA256 et seuil élément par élément `atol=1e-5, rtol=2e-5`, NaN/Inf interdit. Les seuils des six fixtures historiques sont inchangés. Les données synthétiques ne suffisent pas à la validation vidéo ou des erreurs accumulées d'une chaîne entière.

Fixture réellement générée CPU dans `/dev/shm/kirari-cubecl.m5uCuD/perf-rife16-540p` (manifest SHA256 `99d4dcddcb552e63e7153f7ca53fd0b548f1eaf6bff8603c08f5e19ae89e69af`, environ 133 Mio). Pour économiser la place persistante, le générateur recrée à l'identique les données ; `--self-test` reste rapide. La variante 480×270 C16 est une forme de repli pour diagnostic, pas un substitut à 540p dans un tableau de débit.

## Témoin réel, autres témoins non directement comparables

| Candidat | Contrat et traitement |
|---|---|
| Slang scalaire FP32 | Nouveau module `portable.slang`, 4 entrées, 64 threads, 1 sortie scalaire/thread, OIHW. Les SPIR-V `perf-shaders/*.spv` passent `spirv-val` Vulkan 1.2. |
| CubeCL scalaire FP32 | CubeCL `0.11.4`, wgpu 30.0.2, `WgpuRuntime<SpirvCompiler>`, lancement contrôlé, même géométrie et OIHW. Build Release O1 hôte (JIT GPU distinct). |
| Vulkan actuel FP32 (`net_conv.comp`) | Pour **conv seulement**, calcul équivalent, activation HWC16 sans copie/reformat, poids statiques `[KY,KX,CIN,COUT]` en vec4 par groupe sortie, pré-rangés une fois (hors commande résidente, coût/conservation du pack à noter). `prepare_vulkan_witness.py` vérifie le repack inverse bit-identique. Six configurations du lowerer courant QUADS4 × WG64/128 × PIX1/2/4 sont préparées. |
| Vulkan actuel `net_grid_sample.comp` | Lit grille normalisée, `align_corners`, padding border/zeros ; le flot actuel est un déplacement pixel. Une conversion grille + arrondi à 540p/960p est un autre contrat. Ne pas comparer directement au warp pixel sans inclure ce producteur et requalifier l'oracle. Module SPIR-V actuel compilé statiquement, pas exécuté. |
| CUDA actuel `launch_warp_planes` | `warp_lib.h` fixe image plans FP16, flot FP16 en plans ou HWC, sortie FP16 en plans ou HWC, éventuellement confiance/repli. Son calcul pixel bilinéaire est proche mais représentation/points d'arrondi diffèrent ; le comparer au HWC **FP32** serait trompeur. Le warp fusionné RIFE fait en plus deux images, masque, resize et autres étapes. |
| CUDA actuel convolution RIFE native | Les noyaux FP16/Tensor Cores, packs et épilogues de l'encodeur portent un autre contrat que cette Conv FP32 brute. Comparaison valide seulement dans une lane FP16 complète avec mêmes poids, mêmes arrondis et consommateur. Ne pas recopier d'anciennes latences au tableau actuel. |

Le témoin Vulkan Conv est compilé **depuis le vrai shader du dépôt**, `src/gpu/vulkan/shaders/net_conv.comp` et ses includes. Base [`perf-witnesses/net_conv.spv`](perf-witnesses/net_conv.spv) SHA `5e16f60df364da5c16eae11e049f5ac17c795a3d8e2c7b923a8b40974c91d5d5`. `spirv-opt --set-spec-const-default-value --freeze-spec-const --fold-spec-const-op-composite` fixe les ids de `net_conv_consts.glsl` et le `WorkgroupSize` (64/128), puis `spirv-val`; le mode `LocalSize 1 1 1` de glslang n'est pas le groupe effectif quand le BuiltIn `WorkgroupSize` est présent, qui a précédence selon [Vulkan](https://docs.vulkan.org/refpages/latest/refpages/source/WorkgroupSize.html). Aucun optimiseur additionnel. Le runner `vulkan_conv_witness.cpp` reprend le banc résident commun. Pack généré CPU `/dev/shm/kirari-cubecl.m5uCuD/perf-vulkan-witness`.

Les six variantes directes Q4 sont un **ensemble partiel** de l'autotune de production (`net_lower_conv.cpp` : Q1/Q2 également, variantes de subgroup, Winograd selon critères). Le banc actuel ne gère pas dispatch-z >1 pour Q1/Q2. Pour revendiquer une supériorité sur *le moteur Vulkan*, il faudra inclure les candidats réellement admissibles et le meilleur candidat choisi selon une calibration séparée, ou mesurer le moteur Vulkan dans son chemin complet. Les six variantes ne sont pas sélectionnées à partir d'une simple qualification fonctionnelle.

## Qualification réelle préalablement aux temps GPU

À 05:15:15 UTC, créneau RTX exclusif accordé après le prévol (non conforme pour chrono, bureau actif). La **qualification fonctionnelle seule** a exécuté 14 bras sous les deux verrous, sans calibration ni mesure : conv, warp, fused et split Slang/CubeCL (8 bras), puis six variantes du shader Vulkan réel. Tous 14/14 PASS, max abs 0, toutes les sorties ont exactement le SHA256 de l'oracle correspondant. Cela couvre 116 121 600 scalaires vérifiés. Tous les `stderr.txt` vides, code de retour 0, aucune ligne `measure`/`gpu_us`, appareil exact `NVIDIA GeForce RTX 4070 Ti`. La géométrie 2D 32768×4 groupes de 64 a été exercée pour le grand corpus. Aucun résultat de débit ne peut être inféré.

Résumé et reçus : [`perf-quality-540p-20261130/summary.json`](perf-quality-540p-20261130/summary.json) ; une sortie de 33 Mo par bras a été vérifiée puis son SHA conservé et seul le dossier temporaire créé par le script a été supprimé. En cas d'échec le script conserve la sortie dans son dossier provisoire. Les preuves historiques plus petites continuent d'exercer les bords impairs/non-dyadiques.

## Protocole chronométrique (préparé, pas lancé)

1. Prévol poste réellement disponible : vérifier absence d'autre calcul/décodage/rendu concurrent non prévu, état d'affichage, température, puissance, fréquence, mode et driver. Prendre les mêmes deux verrous ; ne pas changer de réglage GPU. Si bureau chargé, replanifier. Les phases de compilation, préparation/reformat statique, copie entrée/sortie et parité sont séparées des chronos matériels.
2. Vérité de périmètre : groupe 64, grille identique des candidats portables. Un échantillon = fenêtre GPU d'un lot de **8 copies du même travail logique**, divisée par 8 en µs/op. En `split`, chaque copie est une séquence conv+warp+mix dépendante, soit 24 dispatchs par fenêtre. Le shader Vulkan de référence possède naturellement sa géométrie WG/PIX propre. Aucun transfert hôte, aucune allocation de tampon, aucune compilation JIT dans la fenêtre. Les sorties écrites au même tampon entre lancements passent les barrières nécessaires ; le banc Slang utilise la barrière compute existante, CubeCL utilise les dépendances du runtime wgpu. Les timestamps sont matériels, mais les bornes wgpu et Vulkan direct ne sont pas littéralement la même primitive ; comparer aussi batch 4/16 si la fenêtre est petite ou suspecte. Pas de chiffres de temps CPU assimilés au GPU.
3. Dans chaque process : test de sortie intégral avant mesure ; 4 lots de préchauffage par passage ; 2 passages × 12 fenêtres documentées ; nouvelle validation de sortie après. Le JIT froid et ses caches ne sont pas inclus ; mesurer séparément si objectif runtime. La parité préalable sur la grande forme est déjà verte, mais ne dispense pas du contrôle de sortie par run.
4. ABBA, 2 blocs par opérateur : A=Slang, B=CubeCL. `perf-plan-540p.json` contient 8 commandes de parité et 32 commandes chronométriques ordonnées (`A B B A` ×2 sur chaque op), avec noms/empreintes exactes. La parité des 6 variantes Vulkan étant acquise, une **calibration future sur GPU calme** sélectionne le meilleur Q4 (et, si nécessaire, autres variantes du lowerer) sur 2 passages courts, puis gèle son choix avant comparaison ABBA face à chaque concurrent de conv. Ne pas choisir la meilleure d'une dizaine de variantes sur un seul échantillon, et ne pas utiliser les contrôles actuels (non chronométrés) pour présélectionner par vitesse.
5. Rapporter valeurs brutes des deux passages, p50/p95/p99 en µs/travail logique, ratios appariés par bloc ABBA, payload et résidence, configuration et preuve d'oracle. Seuil préalable pour parler d'amélioration crédible : réduction p50 ≥10 % face au meilleur challenger comparable sur les deux blocs, p95 sans augmentation >3 %, direction cohérente sur les deux répétitions et sortie conforme. Sinon conclure indéterminé ou pas de gain démontré. Si les fréquences/états divergent, l'erreur est >5 %, ou les deux blocs s'inversent, arrêter/replanifier plutôt que publier de classement. Pour les fenêtres très courtes, ajuster batch et refaire **les deux** bras à même géométrie. Ces seuils concernent le débit expérimental, pas la promotion du lecteur, qui réclame ensuite bloc réel et chaîne combinée sur cartes cibles.

`perf_plan.py` n'exécute jamais un backend ; il génère les commandes et calcule les quantiles des journaux, divisant la durée de lot par 8. Il exige le nombre de timestamps prévu et l'identité de l'opérateur. Les logs bruts sont à archiver hors outputs temporaires avant toute suppression des gros tableaux après contrôle SHA. Le plan attend toujours une autorisation explicite du coordinateur avant toute commande chronométrique.

```bash
d="$PWD/reports/portabilite-kirari-20261130/slang-cubecl"
scratch=/dev/shm/kirari-cubecl.m5uCuD
# Génération si le scratch a disparu (aucun GPU) :
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 "$d/perf_fixture.py" generate \
  "$scratch/perf-rife16-540p" rife-encoder-hwc16-540p
# Préparation statique du témoin vrai Vulkan :
python3 "$d/prepare_vulkan_witness.py" "$scratch/perf-rife16-540p" "$scratch/perf-vulkan-witness"
# Après créneau GPU explicite seulement, mode check, pas de chrono :
flock -n /run/user/1000/kirari-banc-zml-1000.lock \
  flock -n "$PWD/build/chantier-nvidia/rtx.lock" timeout 210s \
  env VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 "$d/perf_quality.py" "$d/perf-plan-540p.json" "$scratch/perf-vulkan-witness" \
  "$scratch/perf-quality-outputs" "$d/perf-quality-540p-nouvel-essai" --execute
```

## Meilleures pistes optimisées, au même contrat

### Lane A FP32, sans nouvelle dépendance

Les scalaires initiaux refont les coordonnées de warp par canal et la lecture de voisinage par canal de sortie. Essai porteur : faire traiter 4 canaux d'un pixel par invocation (vectorisation HWC), réutiliser les coordonnées et poids d'interpolation, puis une tuile conv partagée (halo zéro explicite, vecteurs C4/C16). Dans Slang, générer une variante FP32 `float4`; dans CubeCL, `Vector<f32,4>` et mémoire partagée, avec API de la version pinée et garde des bords. Comparer aux mêmes layouts, poids et oracle, ainsi qu'au témoin shader direct existant qui traite Q4 et plusieurs pixels par invocation. Qualifier séparément le lancement checked/unchecked CubeCL (garde manuelle et toutes longueurs validées) : le candidat courant inclut les contrôles du frontend, ce qui peut coûter quelque chose. Aucun changement de production.

### Lane B FP16 réaliste, coopmat / CubeK / CUDA natif

Le vrai encodeur RIFE 4.25 lit FP16, accumule en FP32, ajoute biais, arrondit FP16 **avant** LeakyReLU puis de nouveau à sa sortie. La lane optimisée doit respecter exactement ce contrat : même poids officiels, mêmes activations, mêmes endroits d'arrondi, sortie feed-forward au consommateur. Le témoin historique local `tools/bench/kernel_portable/slang_rife/encoder.slang` contient déjà `CoopMat<half,…>` pour A/B et `CoopMat<float,…>` pour accumulateur, halo partagé et variantes D16 Vulkan/D8 MSL ; sa documentation couvre des buffers HWC16 et CUDA/TRITON témoins. Le relire comme référence de source, pas relancer le chantier NVIDIA historique sans décision. Construire un paquet distinct pour un bloc réel autorisé, qualifier formes coopératives du GPU (M16N16K16 FP16/F32 sur RTX, autres capacités selon matériel). [Slang CoopMat](https://docs.shader-slang.org/en/latest/external/core-module-reference/types/coopmat-04/index.html).

Pour CubeK, la version publiée **`cubek-convolution 0.3.1`** déclare `cubecl ^0.11.1`, compatible en résolution avec la version pinée 0.11.4 (compatibilité réelle encore à compiler). Archive source publique légère lue, SHA256 `0e1b1dc2ec66b4016976f55ad762adac48d07987427b377cc3045bf34ebca225`. Dans la source `src/launch/base.rs`, `launch_ref<const N_SPATIAL>` accepte `ConvolutionInputs::Forward { input, weight, bias, out }`, `ConvolutionArgs { stride, padding, dilation }`, `MatmulElems`. `Strategy::Inferred { algorithm, tile_kind }` expose `SimpleSyncCyclic`, `SimpleSyncStrided`, `SimpleSyncTilewise`, et variantes async/TMA ; `AcceleratedTileKind::{Cmma,Mma}`. `src/components/global/layout/weight.rs` attend `(out_c, kh, kw, in_c)`, interprété en tuile matmul ; repack statique OIHW→OHWI, pas de reformat HWC activations. Commencer par CMMA avec les capacités exposées sur Vulkan/SPIR-V, trois variantes sync du même bloc, contrôler type de sommes et épilogue, puis comparer la meilleure à Slang coopmat et aux témoins CUDA/Vulkan FP16 déjà existants à égalité de contrat. Les variantes TMA/MMA ne sont pas des garanties sur une carte Vulkan arbitraire. La bibliothèque fournit aussi `launch_direct`; si l'API ne garantit pas l'arrondi FP16 intermédiaire de RIFE, séparer l'épilogue et inclure son coût. [CubeK](https://github.com/tracel-ai/cubek) · [publication 0.3.1](https://crates.io/crates/cubek-convolution/0.3.1).

Pas de dépendance CubeK ajoutée ni construction lancée ; les points d'appel ci-dessus proviennent de l'archive publiée, pas d'une hypothèse sur la branche main 0.4-pre. Le meilleur contre-argument est qu'une bibliothèque matmul générique ou un halo partagé scalar peut consommer plus de registers/LDS et forcer des copies/reformats que le kernel spécialisé. L'expérience qui tranche est le bloc complet avec consommateur, non pas un seul GEMM ni la présence d'une instruction MMA.

**État final :** qualité 540p validée sur RTX, débit et options optimisées **non mesurés**. Pas de classement, pas de décision produit, pas de qualification AMD/Intel/Apple ni chaîne vidéo entière.
