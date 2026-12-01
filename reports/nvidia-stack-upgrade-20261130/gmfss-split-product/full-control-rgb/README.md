# GMFlow full-control — propagation exacte des neuf sorties vers le RGB

## Contrat figé avant capture

- Plan survivant historique : `build/chantier-nvidia/lot3-gmflow-full-control-20261129/qualified/model.plan`, SHA-256 actuel `60e95ecd5e7482347bddbd7933f8e8e1b13b6accf399b25ab17703e65c0fb3f7`. Il n'existe pas de SHA historique du fichier plan dans son reçu avant ce prévol ; la comparaison stricte des 27 SHA bruts historiques (neuf rôles par cas) est l'attestation de comportement obligatoire avant toute évaluation. Pas de rebuild, pas de sortie debug ajoutée.
- Le `trtexec` OSS historique c554… et `libnvinfer.so.11` 11.5.0.63 fb123… sont épinglés. Le chargeur est attesté avant et pendant l'exécution ; `libnvinfer` est ouverte dynamiquement, donc `ldd` seul ne l'atteste pas.
- M3 historique reste rouge, 34/36, erreurs MetricNet translation et occlusion. Aucun seuil remplacé, aucun candidat promu. On ne recapture que translation, AB, BC, sans changer l'ordre des entrées. Occlusion non évaluée ici.
- 27,924,480 octets de sorties par cas, pic brut 110,315,520 octets incluant l'entrée transitoire, cap 150 MB. Les sorties RGB restent en RAM ; seuls résultats, empreintes et journaux sont conservés.

## Méthode indépendante

1. Rejouer les trois entrées exactes une fois chacune, sous les deux verrous GPU, moteur inchangé. Vérifier input SHA, neuf output SHA, Inspector et masque historique. Aucune mesure de vitesse.
2. CPU ORT 1.31 FP32 : reconstruire le whole-pair indépendant avec les poids d'origine, comparer explicitement 14 frontières de la coupure de référence (half0/half1, six flots et six métriques). Stop si l'une diffère ; on ne substitue pas silencieusement une référence plus facile.
3. Tenir FeatureNet indépendant fixe. Variante complète = 9/9 sorties réelles GMFlow substituées (half0/1, six flots et 14 plans de l'entrée MetricNet) ; MetricNet suffixe et softsplat FP32 indépendants, puis fusion FP32 entière d'origine. Le temps par côté suit `gmfss_side_time`: t et 1−t. Cette preuve isole le changement GMFlow, **pas** le calcul native CUDA du lecteur final.
4. Translation à t=.25/.5/.75, AB et BC à t=.5. À .5 de translation, interventions causales : masques seuls sur oracle, et sorties réelles complètes sauf les masques restaurés depuis l'oracle. Compare les erreurs RGB globales et spatiales, les comptes pixels au-delà de 1/255 et .01, et la différence des erreurs RGB temporelles aux instants successifs de translation. Cette dernière mesure décrit la divergence temporelle du réseau, pas un vrai flot physique ni un score de scintillement compensé par le mouvement.
5. Les métriques RGB servent à contextualiser la dérive des masques ; aucun nouveau seuil d'admission ad hoc. Le résultat M3 reste le verrou, même en cas de RGB excellent. Le RGB indépendant n'est pas le ground truth artistique.

## Commandes

Depuis la racine du dépôt :

```bash
case_dir=reports/nvidia-stack-upgrade-20261130/gmfss-split-product/full-control-rgb
py=/home/ta2b/ajp-nvof-venv/bin/python
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 10 "$py" -B "$case_dir/probe.py"
# Seulement après réservation exclusive RTX :
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$py" -B "$case_dir/probe.py" --capture --out "$case_dir/result-v1"
# GPU libéré; traitement CPU indépendant, sorties RGB en RAM :
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 10 "$py" -B "$case_dir/probe.py" --evaluate --out "$case_dir/result-v1"
```

Prévol CPU : exit0, I/O Inspector 10/10, plan/poids/oracle/binaire/bibliothèque/14 frontières historic vérifiables. Au moment du prévol, le calcul GPU et le RGB complet ne sont **pas mesurés**.

## Résultats — 30 novembre 2026

Capture GPU puis CPU terminaux exit0 (`result-v1/capture.json`, `result-v1/rgb-summary.json`). Exact 27/27 SHA historiques bruts, même Inspector 735 couches, même contrat 10 I/O, même libnvinfer effectivement chargée. Les 3×14 frontières du whole-pair sont **toutes bit-exactes** ; l'analyse statique confirme également l'indépendance des six sorties FeatureNet (82 ancêtres, aucune frontière GMFlow et aucun nœud FlowNet/MetricNet). Total des preuves : 86,810,152 octets, en deçà de 150 MB. Aucun changement de modèle ni de seuil.

| Cas / instant | PSNR RGB global (dB) | Max absolu | P99 absolu | Pixels >1/255 | Pixels >.01 |
|---|---:|---:|---:|---:|---:|
| AB .5 | 98.413 | .00018764 | .000047207 | 0 | 0 |
| BC .5 | 97.253 | .00131555 | .000047266 | 0 | 0 |
| Translation .25 | 59.375 | .13939470 | .00416333 | 41 751 | 7 086 |
| Translation .5, toutes sorties GMFlow | 54.089 | .23675343 | .00630643 | 67 615 | 17 228 |
| Translation .75 | 56.569 | .16036695 | .00475690 | 46 747 | 10 412 |
| Translation .5, masques seuls | 72.306 | .02152888 | .00093398 | 2 721 | 116 |
| Translation .5, tout sauf masques | 54.154 | .23649225 | .00623614 | 64 529 | 17 102 |

Population 2,073,600 pixels RGB recadrés 1920×1080 ; comptes par maximum absolu des 3 canaux. L'erreur temporelle résiduelle change aussi substantiellement sur translation : P99 .0082705 entre .25 et .5, .0089409 entre .5 et .75, 25,390 et 29,120 pixels >.01 respectivement. Ce n'est pas une mesure de scintillement compensée par mouvement.

**Conclusion.** Les deux vrais couples, sur ce corpus limité, conservent une excellente fidélité RGB à l'oracle indépendant. Sur translation le contrôle dense FP32/noTF32 exact échoue encore significativement en aval alors que ses seules sorties continues avaient franchi M3. Les 184/187 flips sont réellement consommateurs et leur effet est mesuré, mais ils ne sont **pas** la cause dominante du défaut RGB : restaurer les masques de référence ne rétablit ni le pic ni le P99. Le modèle complet ne compense donc pas le défaut masque. L'ordre des différences continues (flots vs entrée continue MetricNet vs half RGB) reste inconnu tant que leurs interventions indépendantes ne sont pas exécutées ; l'amplification par le splat/warp est une hypothèse, non une attribution démontrée. Pas de promotion GMFSS, pas de révision de M3 34/36, pas de chrono. Une prochaine expérience CPU ciblée, sans reconstruire ni retuner, peut isoler ces trois familles sur la capture translation existante.

## Attribution des trois familles (sans GPU supplémentaire)

`probe.py --attribute --out .../result-v1` a refait exactement le même RGB oracle (SHA identique), puis trois interventions indépendantes à t=.5 sur translation. `quantization_boundary.py .../result-v1` atteste directement, à partir des 27 bruts authentifiés, les arrondis FP16. Les deux commandes terminent exit0.

| Intervention seule | PSNR RGB (dB) | Max absolu | P99 absolu | Pixels >1/255 | Pixels >.01 |
|---|---:|---:|---:|---:|---:|
| 6 flots | 60.607 | .10654742 | .00342499 | 29 407 | 5 154 |
| 12 canaux continus MetricNet | 83.112 | .00619847 | .00028026 | 23 | 0 |
| half0 et half1 RGB uniquement | 55.281 | .23637232 | .00457395 | 39 271 | 11 977 |

Deux résultats importants :

- **half0/half1 sont chacun 1,658,880/1,658,880 valeurs bit-exactes à l'oracle FP32 simplement arrondi FP16**. Ce défaut RGB synthétique est donc entièrement déclenché par le contrat de frontière FP16, sans aucune erreur TRT supplémentaire sur ces deux sorties. Le pic half-only au canal 2, y245, x702 est .23637. Le réseau indépendant en aval amplifie cette petite quantification fortement sur la mire translation ; la localisation précise softsplat/IFNet/GridNet reste inconnue.
- Flots : environ 71.4–72.1 % de valeurs capturées égales bit pour bit à l'oracle arrondi FP16. Au-delà de l'arrondi, P99 absolu .015625 (niveau1), .0078125 (niveau2), .00390625 (niveau3) ; max .125/.0625/.03125. L'intervention flow-only combine arrondi de frontière et écart interne, on ne peut pas attribuer le résultat à une seule cause. MetricNet continu contribue peu isolément, pas d'additivité supposée.

Les deux preuves sont `result-v1/translation-continuous-attribution.json` et `result-v1/translation-boundary-rounding.json`. Elles réfutent un diagnostic « corriger seulement Add_28, les deux masques ou la précision interne GMFlow suffit ». Une prochaine piste distincte serait vérifier la faisabilité d'une frontière RGB maintenue FP32 ou reconstruite exactement depuis source à la fusion, et l'effet d'un stockage du flot moins sensible ; cela nécessite un contrat CUDA/TensorRT/Vulkan explicite et des preuves indépendantes. Cette piste n'est pas implémentée ni mesurée et ne changerait pas à elle seule le verdict M3 rouge.

## Consommateurs exacts et piste mixed IFNet

`half_consumers.py` CPU exit0, mêmes bruts 27/27 et oracle/half-only SHA identiques. Coupure indépendante ORT FP32 `/ifnet/Add_16_output_0`, GridNet : les trois contrôles cut/whole sont bit-exacts. Résultats translation t=.5 :

| Intervention | PSNR RGB (dB) | Max absolu | P99 | Pixels >1/255 |
|---|---:|---:|---:|---:|
| Entrées IFNet half0/1 seules arrondies FP16 | 55.2813 | .236376 | .0045733 | 39 281 |
| RGB splattés seuls arrondis FP16 | 106.9258 | .00008619 | .00001758 | 0 |
| Les 9 sorties réelles GMFlow, sauf half0/1 restaurés FP32 | 60.2973 | .109949 | .0036173 | 32 956 |

La sortie IFNet FP32 entre la paire half F32 et son seul arrondi F16 diffère de 43.066 dB, max .529198, p99 .0157553. Le GridNet n'est pas la source de l'amplification — il consomme cette dérive IFNet ; seule la branche IFNet directe justifie la nouvelle précision. Le splat RGB niveau 1 isolé est négligeable sur cette fixture. Le défaut restant lié notamment aux flots est distinct : restaurer half n'est pas une solution GMFSS totale.

### Cartographie implémentation RC11 exacte

- `app/play/upscale_gmfss.cpp::allocate_gmfss` alloue `frames` & tous les tenseurs nommés half0/1, motion, warped et time en F16 ; les sorties de paire disposent de deux banques asynchrones. `list_splats` utilise half0/1 comme premiers 3 canaux des niveaux `warped0_1`/`warped1_1` ; `fusion_inputs` référence également les mêmes half0/1 directement.
- `gpu/cuda/backend/tensorrt_gmfss.cpp::gmfss_frames` exige deux RGB source F16 et écrit le tenseur 6 plans F16 avec padding centré. `gmfss_pair_flow_glue.cu::half_sample` effectue le resize ×.5 avec `warp::lerp2` FP32 ; `reduce_rgb`/`reduce_rgb_s05` arrondissent en F16. Pour s05 `Normalize=true`, le quarter GMFlow est explicitement calculé à partir de half arrondi, donc ne pas changer ce calcul. `source_half32.py` reproduit le même bilinéaire à .5/.5 sur les octets source F16 historiques ; **6/6 demi-images FP32 bit-exactes oracle** (translation, AB, BC, 1,658,880 éléments chacune). Ce calcul peut alimenter une branche indépendante sans toucher aux poids/flots ni au contrat GMFlow existant.
- `gmfss_pair_engine.cpp::enqueue_flow` écrit half0/1, motion et concat MetricNet via CUDA GMFlow natif ou moteur TRT découpé ; FeatureNet lit directement les sources pleine taille, indépendance statique déjà prouvée. `gmfss_fused_engine.cpp::enqueue_ifnet` passe half0/1 & time au TRT IFNet ou à `GmfssIfnetNative::run`; ce dernier reçoit `const __half*`, repasse ses resize/warp et packing conv en F16, une conversion F32 tardive serait insuffisante. `enqueue_native` GridNet ne reçoit que sortie IFNet `rife_` + six warped. `tensorrt_gmfss.cpp` exige F16 pour les splats, que cette variante n'a pas besoin de modifier.
- Le `TrtEngine` générique RC11 impose Half lors du chargement (ligne 184) et du bind (ligne 250), même si `TensorType::F32` et l'allocation GPU générique existent. Un plan mixte ne peut donc pas être injecté dans l'application actuelle. Le plus petit test est **standalone** ; intégration éventuelle devra répertorier types réels du moteur & les vérifier au bind, opt-in limité à l'IFNet mixte ou wrapper spécialisé, jamais assouplissement générique des contrôles.
- Variante d'intégration minimale si qualifiée : garder half0/1 originaux F16 de la paire et des splats ; calculer deux compagnons F32 (bilinéaire depuis `frames` avant réemploi) sur la même voie, par banque, durée de vie paire identique au lecteur. Le nouveau plan IFNet reçoit ces compagnons au lieu des deux half ; `time`, sa sortie F16 et GridNet restent inchangés. Coût mémoire 2 côtés × 2 banques × 3 ×576×960×4 = 26,542,080 octets supplémentaires en 1080p rembourré ; coût calcul/traffic une réduction une fois par paire, non mesuré. Ne pas recaster les anciennes demi-images F16. Fallback utilise les anciens F16 ; identité recette/plan distincte nécessaire.

### Prototype standalone prêt (CPU seulement)

`mixed_ifnet.py` a dérivé le graphe `mixed-ifnet-cpu/mixed.ifnet.onnx` SHA `c2f18d29608abd9ece8ec58a6043b99ab9c90508ae6160c7ce9d50b30409d05f`, 21,348,959 octets, depuis full-f32 historique SHA `796bcaf98e0d3fa5b0cff301c45420a1449aeab470f10439867b617d3fd57863`. Seulement les **2 Cast** d'entrée half0/half1 F16→F32 supprimés (789→787 nœuds, 6 usages recâblés) ; 120 initializers identiques octet par octet ; time F16, sortie F16. Checker ONNX complet et inférence formes/types stricte. ORT CPU 3/3 translation, AB, BC **bit-exact à oracle indépendant extrait du modèle fusion FP32 puis arrondi FP16**, max erreur de la frontière sortie seule .00024414 (vs oracle non arrondi). Reçu `mixed-ifnet-cpu/receipt.json`, budget CPU 31,302,241 octets.

Commande GPU **seulement après réservation explicite et >3GiB libres** :

```bash
case_dir=reports/nvidia-stack-upgrade-20261130/gmfss-split-product/full-control-rgb
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /home/ta2b/ajp-nvof-venv/bin/python -B "$case_dir/mixed_ifnet.py" --gpu "$case_dir/mixed-ifnet-gpu-v1"
```

Un build (build3/tiling0, `--noTF32 --noCompilationCache`, I/O chw selon graphe fort), Inspector exige Float half0/1 et Half time/sortie, kLINEAR, profils fixes, poids conv Float, aucune tactique TF32 exposée. Cap plan 225 MB (témoin full-f32 historique 177.8 MB), cap total 300 MB incluant les bruts transitoires. Les 3 entrées source FP32 exactes, 3 sorties indépendantes FP16 de référence déjà archivées. Stop première divergence bitwise comme **diagnostic local conservateur**, conserver les métriques même rouge, pas de reroll. Aucun chrono ni qualification finale ; le garde RGB intégral historique 3 fixtures et M3 restent indépendants et inchangés. Un premier moteur GPU valide ne prouverait pas la stabilité des tactiques froides.

**Exécution réservée GPU 30/11, terminal.** `mixed-ifnet-gpu-v1` : un build en 15.5154 s, taille 177,812,404 octets, SHA `f4700bbd69d1e1cc9493b970dfd5814c2fb94ae04d51be1f86e0208e16470507`. Inspector identique à la relecture : 114 couches, 44 poids conv Float, 0 tactique TF32 exposée, deux entrées Float kLINEAR et time/sortie Half. Runtime b63, version 110500 (11.5), vérifié effectivement chargé. Première inférence translation, trois entrées capturées byte-exact, résultat non bit-identique à l'oracle local arrondi F16 : **83.6566 dB, max .003540039, P99 .000244141**. Arrêt conformément à la porte locale conservatrice ; AB/BC GPU non lancés, aucun chrono. Ce rouge local ne démontre ni violation ni passage de la garde RGB intégrale, qui reste obligatoire et inchangée. Le plan exact et unique output brut sont conservés sans rebuild ; une éventuelle nouvelle preuve distincte peut propager cette sortie dans GridNet CPU indépendant pour situer sa dérive RGB, sans toucher au moteur. Pas de promotion.

**Continuation CPU distincte du raw arrêté.** `mixed_ifnet_rgb.py`, exit0, archive `result-v1/mixed-ifnet-rgb.json`. Plan SHA f470... et output SHA `34d8f4dfb2074f1e8565458ea0d7776a874490bd90d75aec0a969c835790fb59` attestés ; référence et full-control rejoués avec SHA RGB historiques exacts, contrôle half-restored identique. Les six warps GMFlow réels restent identiques entre les bras direct IFNet :

| Sortie finale sous oracle GridNet FP32 | PSNR RGB | P99 | Max | Pixels >1/255 |
|---|---:|---:|---:|---:|
| Full-control historique | 54.0890 | .0063064 | .236753 | 67 615 |
| IFNet idéal F32, mêmes warps | 60.2966 | .0036174 | .109949 | 32 966 |
| IFNet idéal arrondi F16, mêmes warps | 60.2943 | .0036175 | .109955 | 32 969 |
| **Raw IFNet TRT mixte réel, mêmes warps** | **60.2933** | .0036192 | .109951 | **32 957** |

La sortie réelle comparée à l'IFNet idéal arrondi F16 sur les mêmes warps atteint **94.08846 dB RGB**, max .001436, P99 .00007771, zéro pixel >1/255 et zéro >.01. L'arrondi FP16 de sortie IFNet ne déclenche pas la forte amplification des arrondis d'entrée (92.70594 dB RGB, max .00040174). La divergence numérique locale a donc une faible conséquence sur ce cas ; le gain de 6.204 dB sur la mire translation est reproduit par le vrai raw GPU sans modifier les splats, même si les écarts de GMFlow restent importants. Cette preuve ne blanchit ni le rouge local conservateur, ni M3, et ne constitue pas un test de fusion native ou de cadence. Aucune autre exécution GPU, aucune promotion. Fin de ce chantier local ; plan/raw préservés pour une éventuelle qualification intégrale ultérieure.

## Dernier test causal : stockage des six flots

CPU-only `flow_boundary.py`, exit0, archive `result-v1/flow-boundary-causal.json`. Même IFNet direct à demi-images FP32 restaurées, mêmes half RGB de splat et MetricNet **capturés réels** ; seule la famille six flots change. Les SHA oracle et actual du précédent résultat sont bit-exacts.

| Flots consommés par splat | PSNR RGB vs whole oracle | P99 | Max | Pixels >1/255 |
|---|---:|---:|---:|---:|
| Oracle FP32 véritable | 71.9998 | .00097144 | .021323 | 2 743 |
| Même oracle juste arrondi FP16 | 60.9978 | .00337656 | .089308 | 29 062 |
| Captures TRT full-control F16 exactes | 60.2966 | .00361741 | .109949 | 32 966 |

L'arrondi FP16 seul des flots dégrade donc fortement la mire (~11 dB dans ce contexte) ; l'écart de calcul interne au-delà de cet arrondi contribue aussi, mais moins au PSNR global final sur cet exemple (~.7 dB entre les deux derniers bras, sans supposer additivité : directement les deux sorties RGB diffèrent de 67.27 dB, max .10689). Cela ne réfute pas les erreurs M3 des masques ; même les flots oracle F32 ne restaurent pas tout car MetricNet garde les captures réelles. Deux frontières précises justifient désormais des pistes séparées : RGB F32 au **seul IFNet direct**, puis flot F32 jusqu'au **softsplat**, sans recast devant le consommateur. Le stockage de six flots XY FP32 demande 2,903,040 valeurs par paire 1920×1152 rembourré ; nouveau compagnon F32 conservant les mouvements F16 existants 11,612,160 octets/banque, 23,224,320 sur deux banques. Remplacer la seule partie XY ferait +11,612,160 octets sur deux banques si layout mixte implémenté. Le `soft_splat` actuel exige trois plans F16 dans `motion`; il faudrait des vues XY F32 + métrique F16 ou nouveau motion F32 et contrat de cadence/cache distinct. Le chemin GMFlow natif `flow_l1` et autres écrit des `__half`; le graphe dense full-control a des Casts de frontière, un candidat devrait supprimer ces Casts XY sans changer les six valeurs mathématiques, puis qualifier réellement les consommateurs. Aucun de ces changements de flot n'est implémenté ni testé GPU ici. Ne pas promouvoir GMFSS, garde M3 intacte. Tous les artefacts de preuve sont conservés.

## Candidat GMFlow avec sorties XY FP32

Les six sorties sont issues de deux `Div` et quatre `Mul` FP32. Elles traversent chacune un Cast final FP32→FP16 et les valeurs arrondies ont zéro consommateur dans le graphe. `mixed_flow.py` remplace exclusivement ces six Cast par des `Identity` de même nom et passe leurs six bindings à FP32. Poids, nœuds de calcul, entrée, demi-images et entrée MetricNet sont conservés. Le modèle privé de 11 536 432 octets a le SHA `2dfc473a9240dd49fe8e405c7f6f67f4564a5c9d3fe017156deef291320487a3`.

ONNX Runtime CPU a retrouvé **24/24 flots bit à bit** contre l'oracle FP32 indépendant sur translation, occlusion, AB et BC. Après réarrondi des nouveaux flots, les **36/36 sorties** retrouvent les octets du témoin CPU d'origine. Sur translation, la seule quantification avait une erreur maximale de 0,0625 pixel sur ces flots. Preuves dans `mixed-flow-cpu/receipt.json` et `mixed-flow-cpu/mire-occlusion.json`. Ces mesures ne couvrent pas les tactiques TensorRT ni le splat natif.

`mixed_flow_trt.py` passe le prévol CPU des quatre paires. Le comparateur reproduit le refus M3 historique de MetricNet sur translation et occlusion, 34/36, et le contrôle de contrat rejette l'ancien Inspector FP16. Après réservation RTX, l'option `--local-authorized` exécute une seule construction froide avec la recette historique et un cache vierge, audite les dix bindings, relève la parité M3 sur les quatre paires et conserve les sorties de la mire translation pour un passage RGB causal. Pas de chronométrage prévu sur cette première porte. Le banc n'a pas encore tourné sous TensorRT.

Si les six flots réels franchissent leur garde, tester leur contribution RGB avec le squelette `flow_boundary.py`, puis qualifier une variante privée du lecteur. `GmfssPairEngine::enqueue_flow` lie aujourd'hui deux plans FP16 dans le même tenseur que le troisième plan écrit par MetricNet. La variante privée peut ajouter un compagnon XY FP32 par banque, conserver le pointeur du plan métrique FP16 et les layouts existants pour le repli. Il faudra faire suivre la vue XY aux deux consommateurs CUDA (`gmfss_kernels.cu`, `gmfss_splat_indexed.cu`), et adapter l'identité de groupe des splats indexés si nécessaire, car elle compare le pointeur motion. Le relayout des flux remaillés dans `tensorrt_gmfss.cpp` doit garder son repli ou obtenir une qualification dédiée. Les séquences de paires, changement de modèle, seek, couverture et garde MetricNet restent à vérifier avant toute promotion.

Le [consommateur CUDA privé](mixed-splat/README.md) compile sur `sm_89` pour les chemins atomique et indexé. La mire CPU valide un cas qui détecte un arrondi prématuré et un partage erroné des poids de projection. Le binaire de parité est prêt pour la RTX.

## Rejeu RGB des flots FP32 avec IFNet fixé

`mixed_flow_rgb.py` a effectué un prévol CPU de la future comparaison et vérifié que l'oracle complet et le rendu historique retrouvent leurs SHA RGB sur les trois paires. Pour la mire, le bras comparatif tient fixe la sortie **réelle** de l'IFNet TensorRT mixte précédemment capturée et vérifiée. Pour AB et BC, il tient fixe l'IFNet FP32 de référence. Les trois colonnes conservent aussi les mêmes demi-images, MetricNet et FeatureNet pendant la projection. Le seul changement entre les deux dernières colonnes est le stockage FP16 ou FP32 du **même** flot de référence. La mesure est prise à `t=.5` sur le crop 1920×1080.

| Paire | Flot TensorRT historique FP16 | Flot de référence arrondi FP16 | Même flot en FP32 |
|---|---:|---:|---:|
| Mire de translation | 60,2933 dB | 60,9944 dB | 71,9449 dB |
| AB | 106,6461 dB | 106,6641 dB | 106,6650 dB |
| BC | 101,7321 dB | 101,7480 dB | 101,7496 dB |

Sur la mire, retirer l'arrondi du flot de référence fait passer le nombre de pixels au-delà de 1/255 de **29 025 à 2 747** et le pire écart de 0,08931 à 0,02132. Les deux paires réelles ont zéro pixel au-delà de 1/255 dans tous les bras. Cela confirme une erreur amplifiée par le placement sous-pixel sur la mire, avec un effet négligeable sur ces deux paires réelles. Rapport `result-v1/mixed-flow-rgb-rehearsal.json`.

Une fois la capture TensorRT mixte disponible, l'option `--tensorrt-capture` vérifie le plan, son Inspector avant et après désérialisation et les neuf SHA de sortie. Elle remplace ensuite les flots de référence par les six flots **capturés en FP32**, puis teste aussi les neuf sorties propres au nouveau moteur. On pourra alors distinguer le bénéfice du format FP32 d'un changement de tactique ou d'une divergence MetricNet. L'évaluation est CPU, `CUDA_VISIBLE_DEVICES=''`. La porte GPU M3 garde notamment la condition de masques binaires et au plus 17 flips par plan. La capture mixte, le consommateur CUDA réel et la lecture à cadence n'ont pas tourné dans ce rejeu.

Le contrôle nul injecte les neuf captures historiques élargies sans changer leurs valeurs. Les trois branches du futur rejeu reproduisent bit à bit le même RGB, y compris celle qui remplace toutes les sorties. Reçu `result-v1/mixed-flow-rgb-null-control.json`.

## Capture TensorRT et propagation réelle des flots

TensorRT 11.5.0.63 a produit un plan de 31,28 Mio en 270,709 s. L'Engine Inspector atteste les dix bindings dont les six flots FP32 et 521 entrées. Les 24 sorties XY passent le garde sur les quatre paires. M3 reste à **34/36**, avec les masques de l'entrée MetricNet refusés sur les mires translation et occlusion. Sur translation le plan mixte donne 174/176 flips, au-delà de 17 par plan. La mire CUDA des deux projections passe à erreur maximale 0,0000951 face à la référence et Compute Sanitizer relève zéro erreur.

Le rejeu CPU a authentifié le plan, son Inspector et les neuf sorties de la capture translation. À IFNet TensorRT mixte, MetricNet et demi-images fixes, garder les flots réellement produits en FP32 donne **64,78 dB et 8 577 pixels au-delà de 1/255**, contre **60,30 dB et 32 808 pixels** avec ces mêmes flots arrondis en FP16. Injecter les neuf sorties du nouveau moteur donne 64,85 dB et 8 178 pixels. Le pire écart reste à 0,106 sur les bras FP32 et la référence idéale atteint 71,94 dB à flots oracle FP32 dans ce contexte. Le stockage FP32 apporte donc un gain causal mesuré, avec une erreur résiduelle qui nécessite encore de qualifier l'arithmétique et les masques amont. Reçus `mixed-flow-trt-v1/decision.json` et `result-v1/mixed-flow-rgb-capture.json`. Aucune admission ni mesure de cadence de cette variante GMFSS.

## Attribution du résidu avec les sorties TensorRT FP32

La mire translation a été rejouée à t=.5 sur CPU avec `mixed_flow_rgb.py --tensorrt-capture --attribute-boundaries`. Le rendu témoin reproduit le SHA du rejeu précédent. Les bras conservent le même MetricNet capturé et le même GridNet. Ils remplacent séparément les flots, les demi-images lues par les projections ou la sortie IFNet par leurs valeurs indépendantes de référence.

| Intervention | PSNR RGB | Pire écart absolu | Pixels > 1/255 |
|---|---:|---:|---:|
| Témoin mixte | 64,85 dB | 0,10598 | 8 178 |
| Demi-images dans les projections | 64,85 dB | 0,10598 | 8 181 |
| Flots FP32 | 72,32 dB | 0,02134 | 2 414 |
| Demi-images dans les projections et flots FP32 | 72,32 dB | 0,02134 | 2 413 |
| Sortie IFNet | 64,86 dB | 0,10598 | 8 204 |
| Demi-images dans les projections et sortie IFNet | 64,86 dB | 0,10598 | 8 208 |

L'écart résiduel du candidat mixte sur cette mire suit principalement les valeurs internes des flots GMFlow. Restaurer les flots divise le pire écart par près de cinq. Les traces translation et occlusion doivent encore départager les divergences au sein de GMFlow, puis vérifier les masques M3. [Reçu du rejeu](result-v1/mixed-flow-rgb-boundary-attribution.json).

Le rejeu complémentaire `mixed_flow_rgb.py --tensorrt-capture --attribute-flow-ports` a gardé le même SHA témoin et restauré les flots un par un puis par niveau. Restaurer les deux flots du **niveau 1** donne 70,43 dB et 3 052 pixels au-delà de 1/255, contre 64,85 dB et 8 178 pour le témoin. Les niveaux 2 et 3 seuls donnent 65,35 dB et 7 104 pixels, puis 64,87 dB et 8 157 pixels. Restaurer chaque direction de niveau 1 séparément donne 66,52 dB et 67,14 dB. L'erreur de cette mire est donc propagée principalement par le niveau 1 dans les deux sens. Aucun des bras ne localise le premier opérateur divergent, et le marquage Add_28 historique a changé les sorties du moteur avant de pouvoir servir de témoin. [Rejeu par port](result-v1/mixed-flow-rgb-flow-port-attribution.json) · [Refus de l'instrumentation Add_28](../gmflow-add28-localization/README.md).
