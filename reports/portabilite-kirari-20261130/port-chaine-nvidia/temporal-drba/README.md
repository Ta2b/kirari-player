# Port TemporalFix et DistilDRBA vers Vulkan

Le candidat RC11 ajoute l'écriture des seuls plans utiles de `pair12` dans le moteur DistilDRBA fusionné et invalide le cache du trio après un appel refusé. L'inventaire couvre **182 opérations Conv ou ConvTranspose** sur 23 pièces authentifiées. Vulkan Kirari reconnaît chacune en mode direct et coopératif. Slang produit du SPIR-V valide pour les 35 signatures. IREE couvre les 182 opérations après adaptation de ses métadonnées, désactivation ciblée du MMA et extraction du dernier Resize des encodeurs TemporalFix.

Le candidat, les outils et les preuves sont isolés dans ce dossier. Le lecteur, les moteurs et le dépôt de travail n'ont reçu aucun changement. Les résultats matériels cités ci-dessous proviennent des campagnes antérieures indiquées.

## Correctif du lecteur DistilDRBA

- [Patch RC11 autonome](0001-rc11-drba-pair12-rgb.patch) avec la primitive d'écriture RGB extraite du runtime Vulkan et son appel depuis `UpscaleStage::run_drba`. [Patch de l'arbre de travail](0001-working-tree-drba-pair12-rgb.patch) pour l'arbre qui possède déjà cette primitive. Les deux candidats sont des alternatives.
- `DrbaFusedEngine` expose l'interface d'écriture facultative `DrbaPair12Writer`. Le lecteur lui confie la troisième image. Le shader existant `rgb_window` écrit les plans 3 à 5 de l'entrée NCHW FP16 à sept plans. Les noyaux `pre` et `finish` ne lisent que ces trois plans. `pair01` contient l'instant et les deux autres images. Sa préparation garde le chemin dense.
- La fenêtre et le noir de bord viennent des mêmes paramètres que `rife_input`. L'adresse de la sous-vue est décalée de trois plans. La soumission passe par `VulkanKernelOps` sur la file existante. Les deux voies chargent les mêmes plans réseau et gardent le format de la clé. Le moteur entier reçoit ses entrées denses lorsque le constructeur refuse le fusionné.
- Les plans économisés représentent **16 711 680 octets d'écritures de sortie** par reconstruction de `pair12` en 1920×1088, ou **66 846 720** en 3840×2176. Le calcul dénombre quatre plans FP16. Le trafic physique et le temps lecteur restent à mesurer.
- Le moteur consomme `next_times_only` avant la validation des vues et ne republie les vues réutilisables qu'après le succès de la chaîne. En cas de refus, le prochain appel repart de l'encodage du trio. L'extension du test existant compare les plans utiles au remplissage dense, empoisonne les quatre plans inutilisés, compare les résultats à l'octet et vérifie le premier passage après un refus. Le test matériel a été compilé.
- [Reçu du patch](patch-receipt.json) et [compilation](compile-receipt.json). Application à blanc sans tolérance de contexte, 7 unités RC11 dont le TU `vulkan_backend.cpp` de la convergence, 3 unités sur l'arbre de travail avec `-Werror -fsyntax-only`. Les quatre shaders FP16 de stock recompilés sont binaires identiques à RC11 et passent `spirv-val` Vulkan 1.2. Les correctifs RC11 TemporalFix/RIFE et DistilDRBA touchent des ensembles de fichiers disjoints.

Le réemploi des réductions et de l'encodage entre instants appartient déjà au Vulkan stock. Les mécanismes NVIDIA encore absents de ce candidat incluent l'écriture scalaire de `pair01` et son contrat de restauration du plan dense, la fusion des projections avec les réductions, les produits partiels du premier bloc et le bloc final Winograd vertical. Les routes NVIDIA directes sont conditionnelles à la recette authentifiée, à la taille, aux gardes du matériel et aux options. Ici, aucun gain de cadence ni remplacement de ces routes n'est démontré.

## TemporalFix disponible sur les trois niveaux

La [convergence privée existante](../../portable-convergence-source-v2/README.md) fournit S1 Light, S2 Normal, S3 Strong sur entrée 1920×1080, modèle demi-taille 960×540, encodeur par source et fenêtre mise en cache. `KIRARI_AB_TFIX_VK_PRIVATE=1` expose le backend privé. `temporal_fix` sélectionne la force dans le lecteur. Le réglage est distinct d'Auto et peut rester Off pour le banc HDR sans retrancher les trois forces. La chaîne refuse les formes et la pleine taille hors de ce périmètre et reprend la lecture sans TemporalFix.

Les [reçus conf](../../tfix-conf-pack-reuse-v1/README.md) couvrent les comparaisons bit à bit des fenêtres first002/013 à chaque force, les mesures ABBA de la fenêtre et la lecture S1 seule à 1080p24. Ce reçu de port réemploie le candidat. Il ne reproduit aucun benchmark GPU et ne transpose pas ses débits à la chaîne HDR.

Le **Resize final de l'encodeur** explique les trois dernières erreurs IREE. La forme exacte est `[1,4,270,480] → [1,4,540,960]`, FP16, bilinéaire demi-pixel. L'extraction du bloc avant Resize suit la frontière du noyau CUDA `tfix_native_net.cu::traits_kernel`. Les quatre Conv et leurs poids restent identiques. Le Resize isolé a passé les six imports Vulkan et produit **2 073 600 codes FP16 exacts par force** entre ONNX Runtime CPU et une formule indépendante sur la même entrée. Le raccordement IREE→Resize Vulkan, les barrières, la parité bout en bout et la performance restent à qualifier. [Reçu Resize](tfix-resize-receipt.json).

## Inventaire de convolution RC11

[Invocations exactes](conv-inventory.tsv), [chemins et empreintes ONNX](conv-inventory.json), [matrice par invocation](conv-methods.tsv) et [synthèse machine](conv-methods-summary.json). Une ligne associe un nœud à ses entrées/sorties NCHW, noyau, groupe, pas, bord, dilatation, types externes, cadence et source du dispatch CUDA conditionnel. Les recettes ont été retrouvées sur disque et chaque pièce a été vérifiée contre son manifeste. Les tactiques et le type d'accumulateur internes d'un plan TensorRT ne se déduisent pas du type ONNX.

| Recette | Opérateurs | Granularité CUDA |
| --- | ---: | --- |
| TemporalFix S1, S2 et S3 à 960×540 de travail | 36 par force, 108 au total | 4 encodeur par source, 7 B0, 11 B1, 11 B2, 3 tête par fenêtre, blocs et tête en lot de six |
| DistilDRBA v2 Lite 1920×1088 | 37 | 4 encodeur lot trois par trio, 11 par bloc et par instant, 4 projections transposées au total |
| DistilDRBA v2 Lite s05 3840×2176 | 37 | 4 encodeur lot trois, 11 par bloc. La réduction 8 conserve les formes d'entrée des pièces de la route 1080p à réduction 4. Les poids sont authentifiés séparément |

Le natif TemporalFix est un choix opt-in après garde et comparaison au chargement. Les plans ordinaires sont NCHW FP16. Le natif commence sur l'image planaire, utilise ensuite les vues par pixel FP16 à entrées arrondies à 16 canaux et sorties à 8 canaux, et essaie les sommes FP16, mixtes puis FP32. Les 24 paires depthwise/pointwise observées dans les trois forces se rapportent à 24 Conv groupées et leurs 24 Conv 1×1 affines. Le natif peut les combiner dans les poids d'un dispatch `TfixNativeNet`. Les trois Conv de confiance peuvent aussi partager un `head_kernel` si la tête est admise. Une seule invocation ONNX ne représente donc pas toujours une soumission CUDA.

DistilDRBA 1088p passe par TensorRT et sa colle CUDA, ou par la recette CUDA directe distincte. L'encodeur direct travaille en lot trois avec accumulation FP32 et écrit sa projection avec les réductions. B0 et B1 ont leur entrée groupée en FP32, une seconde conv au pas 2, huit résidus et la projection par phases. Le premier bloc peut garder ses partiels entre instants. B2 est candidat au format par pixel 112→56 à la frontière, à son cache de première convolution et à huit résidus Winograd verticaux. Le plan TensorRT standard peut garder B2 si la garde native l'écarte. Le candidat compact 4K demeure TensorRT et suit ses propres gardes d'entrée et de sortie. L'inventaire n'affirme pas que toutes les voies conditionnelles ont été sélectionnées dans un même run.

## Conversion par méthode

| Méthode | Résultat dans ce chantier |
| --- | --- |
| Vulkan Kirari | 46/46 imports au niveau pièce. 364/364 imports individuels des 182 opérations isolées, direct et coopératif. L'import vérifie les formes et les passes de préparation. |
| Slang SPIR-V | Les 35 signatures individuelles couvrant les 182 opérations compilent et passent `spirv-val`. Sonde de référence planaire, stockage FP16 et accumulations FP32. Aucun équivalent des fusions Tensor Core CUDA ni qualification numérique GPU. |
| IREE Vulkan Ada | 23/23 graphes bruts refusés faute de métadonnée shape. Métadonnées strictes inférées avec égalité des nœuds et initializers, 23/23 importés, 17/23 compilés. B2 TemporalFix échoue trois fois à la conversion vers subgroup MMA et la suppression de cette capacité restaure les trois, 20/23. Les trois encodeurs échouent sur le Resize `arith.mulf` mixte. Les trois tronçons avant Resize compilent et conservent leurs Conv, donc couverture cumulée 182/182. |
| NCNN/pnnx, MNN, Burn/WGPU, TVM CUDA | Pistes historiques du [débrief](../../DEBRIEF-TOTAL-20261130.md). Aucune tentative par invocation dans ce chantier. |
| TVM Vulkan | Le paquet historique ne contient pas la cible Vulkan. Aucune conversion par invocation. |
| MLIR GPU manuel, Slang RHI, CubeCL, recette CUDA Graph, Polygeist, DPC++/SYCLomatic, AdaptiveCpp PCUDA Vulkan, Triton Vulkan, CrossTL, HIP/rocWMMA, Arm ML SDK/VGF et LuisaCompute | Les essais du débrief portent sur des sondes distinctes. Les cellules de ces 182 opérations restent « non tenté ». Les échecs de toolchain d'une sonde ne sont pas des échecs mesurés sur ces convolutions. |

Le [reçu par nœud](per-conv-receipt.json) rattache chaque entrée aux logs et à la signature Slang. Les quatre reçus IREE conservent chaque échec, y compris [l'entrée brute](iree-receipt.json), [les shapes inférées](iree-inferred-receipt.json), [la variante sans MMA](iree-inferred-no-mma-receipt.json) et [l'encodeur coupé](iree-inferred-no-mma-split-encoder-resize-receipt.json).

## Reproduction CPU

Depuis la racine du dépôt. Les répertoires d'entrée sont les bases et les caches authentifiés utilisés pendant la campagne.

```bash
candidate=reports/portabilite-kirari-20261130/port-chaine-nvidia/temporal-drba
export PYTHONDONTWRITEBYTECODE=1
python3 "$candidate/prepare.py"
python3 "$candidate/check.py"
python_bin="$HOME/.animejanai-tools/venv-gpu/bin/python"
"$python_bin" "$candidate/inventory.py"
"$python_bin" "$candidate/check_per_conv.py"
"$python_bin" "$candidate/check_iree.py"
"$python_bin" "$candidate/check_iree.py" --infer-onnx-shapes
"$python_bin" "$candidate/check_iree.py" --infer-onnx-shapes --no-mma
"$python_bin" "$candidate/check_iree.py" --infer-onnx-shapes --no-mma --split-tfix-encoder-resize
"$python_bin" "$candidate/check_tfix_resize.py"
python3 "$candidate/matrix.py"
```

L'importeur par nœud accepte aussi `--jobs-json` avec `{"pieces":{"modèle/étape":{"path":"chemin ONNX","sha256":"64 hex"}}}`. Les chemins peuvent être absolus ou relatifs à la racine. Il cible les Conv et ConvTranspose aux formes statiques inférables. Pour un corpus différent, passer `--kirari-only` et des chemins distincts avec `--scratch-dir`, `--output-dir` et `--receipt`.

La validation suivante du candidat DRBA est le test `[.drba_fused]` sur GPU, puis le passage lecteur avec les mêmes poids, en image et mouvement. Le mode mixte TemporalFix+SPAN+interpolation sous HDR gardera ses propres seuils de cadence et de fidélité.
