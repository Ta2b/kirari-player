# Préparation et qualification de blocs IREE/Burn

Lot expérimental isolé, 30/11/2026, aucune modification du moteur de production. Les trois sous-graphes réels FP16/NCHW et oracles CPU FP32 communs sont authentifiés dans [`../fixtures.json`](../fixtures.json) et [`../reference-cpu.jsonl`](../reference-cpu.jsonl). Le plan d'intégration est celui du chantier parent, sans classement avant lecture GPU réelle.

## IREE : import, variantes, qualification GPU autorisée

IREE 3.14.0 (compiler `3.14.0rc20261115 @ 5332c68297a68fafd596277d7686f91009ebf1cb`, LLVM 24.0.0git), archives PyPI vérifiées SHA-256. Les trois importations, compilations LLVM-CPU et exécutions CPU strictes étaient déjà réussies ([compilation](artifacts/iree-compilation.json), [parité CPU](artifacts/iree-cpu-parity.json)). RIFE original comporte une sortie sans rang : le dérivé ONNX n'ajoute que sa forme inférée ; en ôtant ce seul champ, la sérialisation est identique à l'original. Les deux autres ONNX sont inchangés.

Le codegen Vulkan standard pour TFix/SPAN échoue sur Ada et RDNA3 en MMA, et en générique à cause de `vector.bitcast` f32/f16. Les quatre réglages ponctuels `generalize-matmul`, `im2col`, `O2`, `no-default-tuning` échouent aussi sur Ada, même avec `--iree-opt-numeric-precision-reduction=false`. Les reçus sont sous [`artifacts/variants/`](artifacts/variants/).

**Variante ciblée no-MMA** : [`no_mma_iree.py`](no_mma_iree.py) produit `--compile-to=executable-sources` (HAL avant choix du lowering), remplace exclusivement les listes de capacités `wgp.mma = [...]` par `[]` dans ce module, puis reprend par `--compile-from=executable-sources` vers `executable-configurations`, et enfin par `--compile-from=executable-configurations` vers VMFB. La modification est vérifiée byte-à-byte par inversion ; compute FP16, stockage, graphe/poids, toutes autres propriétés et opérations sont intactes. Le compilateur peut choisir un ordre d'accumulation différent : il faut donc qualifier numériquement ce candidat, même si l'ABI reste FP16.

Les quatre compilations ont réussi sans ouvrir de GPU : TemporalFix Ada et RDNA3 (14 listes de capacité retirées, VMFB 201125 et 201253 octets), SPAN Ada et RDNA3 (6 listes, 363078 et 349994 octets). Le sélecteur utilise notamment `SPIRVBaseDistribute`, `BaseVectorize` et `MatmulPromoteVectorize`, non une voie coopérative. La suppression MMA **peut être rédhibitoire en débit** ; elle débloque seulement la vérification de fonctionnement. Reçus de dérivation, SHA et journaux par cible : [`artifacts/variants/`](artifacts/variants/).

Le runner [`qualify_vulkan.py`](qualify_vulkan.py) ouvre Vulkan uniquement avec `--execute-vulkan`, sélectionne un GPU physique par UUID et nom, et prend exclusivement les deux verrous du chantier avant toute énumération/ouverture Vulkan. Son entrée HAL `...$async(0rrr_r)` est confirmée sur les modules ; la mémoire HAL FP16 est allouée device-local, un signal fence valide la sortie, et celle-ci est rapatriée une seule fois pour l'oracle CPU. Aucune série de chronométrage par défaut ; une série future exige trois tolérances d'activation explicites. Le test du même ABI avec le module CPU RIFE a reproduit le SHA FP16 du témoin CPU synchrone ([reçu](artifacts/rife-runner-cpu-abi.json)). Le paquet IREE expose les UUID de device en 32 hex sans séparateurs tandis que `nvidia-smi` utilise des tirets ; le runner normalise les deux avant comparaison stricte.

Les contrôles qualité GPU ont été exécutés sous créneaux explicites du chantier, sur RTX 4070 Ti, driver NVIDIA 620.70.06. Aucun chrono, aucun seuil vidéo/activation institué, aucun résultat AMD ou Intel. Les sorties sont de bonne forme et FP16, finies pour les trois cibles Ada ci-dessous, et l'oracle a le SHA du manifeste commun :

| Bloc / variante | Max abs. | p99 abs. | RMS | Reçu |
|---|---:|---:|---:|---|
| TemporalFix B2 Ada no-MMA | .008698404 | .001751973 | .000591279 | [JSON](artifacts/temporalfix-vulkan-ada-no-mma-quality.json) |
| SPAN C64 B4 Ada no-MMA | .002842784 | .000340432 | .000096640 | [JSON](artifacts/span-vulkan-ada-no-mma-quality.json) |
| RIFE 4.25 B4 Ada standard | .022484779 | .004696846 | .000920478 | [JSON](artifacts/rife-vulkan-ada-quality-retry.json) |
| RIFE B4 cible générique, RTX | non fini | — | — | [échec conservé](artifacts/rife-vulkan-generic-quality.json) |

Commandes de compilation et contrôles hors GPU :

```sh
py=/home/ta2b/.local/share/kirari-modelopt/venv/bin/python
p=reports/portabilite-kirari-20261130/iree-burn
"$py" -B "$p/graphs.py"
"$py" -B "$p/qualify_vulkan.py" --case rife --target ada
"$py" -B "$p/qualify_vulkan.py" --case rife --cpu-abi-test
"$py" -B "$p/qualify_vulkan.py" --case temporalfix --target ada --variant no-mma-target
"$py" -B "$p/qualify_vulkan.py" --case span --target rdna3 --variant no-mma-target
```

Les commandes de compilation `variants_iree.py` et `no_mma_iree.py` écrivent de nouveaux reçus et refusent de remplacer les essais déjà enregistrés ; conserver ces résultats avant tout re-jeu. Pour une nouvelle qualification GPU **autorisée**, sans chrono, ajouter `--execute-vulkan --device vulkan://UUID --expect-device-name 'nom physique' --report <nouveau JSON sous iree-burn>`. Sur RTX, choisir Ada uniquement ; ne pas assimiler la compilation RDNA3 à une exécution AMD. Comparer ensuite au Vulkan actuel et au témoin CUDA avec ses vrais consommateurs et cadence, selon le protocole parent. Aucun usage de la valeur `--iterations` sans nouvel accord et garde numérique d'activation prédéfinie.

Sources primaires : [guide ONNX IREE](https://iree.dev/guides/ml-frameworks/onnx/), [guide Vulkan](https://iree.dev/guides/deployment-configurations/gpu-vulkan/), [sélection MMA dans KernelConfig.cpp](https://github.com/iree-org/iree/blob/5332c68297a68fafd596277d7686f91009ebf1cb/compiler/src/iree/compiler/Codegen/SPIRV/KernelConfig.cpp), [ciblage Vulkan](https://github.com/iree-org/iree/blob/5332c68297a68fafd596277d7686f91009ebf1cb/compiler/plugins/target/VulkanSPIRV/VulkanSPIRVTarget.cpp).

## Burn : import réel et qualification CPU

[`burn-probe`](burn-probe/) est une crate indépendante. Les trois ONNX FP16 sont préparés par [`prepare_burn.py`](prepare_burn.py), le script Rust `build.rs` invoque l'import officiel `ModelGen` 0.22.0 sans simplification/partition et produit les trois `Model` typed `Tensor<4>` avec poids `.bpk`. Versions directes `burn`, `burn-store`, `burn-onnx` = 0.22.0 ; les versions transitives résolues sont figées dans [`Cargo.lock`](burn-probe/Cargo.lock) (certaines crates internes sont en 0.22.1). Les [trois couples générés Rust/poids et SHA](artifacts/burn-generated/) sont conservés, ainsi que les empreintes des dumps d'import. Le premier build a révélé un désaccord de signature `ModelGen::input` renvoie `&mut ModelGen` ; la correction est attestée par le [second build CPU complet](artifacts/burn-host-retry.log), exit 0.

Le binaire Flex a été compilé `dev` avec Rust/cargo 1.99.0, sans debug symbols/incrémental, à un job CPU, scratch dédié `/dev/shm/kirari-burn-SgNWiz` (~1.6 Gio ; binaire 25.6 Mo maintenu en RAM puis préservé par lien dur dans `flex-bin/`). SHA binaire `497beba793892a67f389728833afef83b956bbe17fd3614d28bba10a99f4d2ea`. Ce n'est pas un binaire à mesurer en performance. Burn Flex déclare et exécute FP16, `Device::configure` fixe FP16 avant création de tenseur, `Model::from_file` charge les poids générés, `device.sync()` confirme fin de calcul, et l'output est vérifié en shape/dtype/backend. Pas de repli FP32 silencieux. Les tenseurs de comparaison transitent par `memfd` sans générer les grands fichiers de SPAN sur disque.

| Bloc Flex CPU | Max abs. | p99 abs. | RMS | Reçu |
|---|---:|---:|---:|---|
| TemporalFix B2 | .012148321 | .003215793 | .001059023 | [JSON](artifacts/burn-flex-temporalfix.json) |
| RIFE 4.25 B4 | .029719353 | .007019043 | .001347590 | [JSON](artifacts/burn-flex-rife.json) |
| SPAN C64 B4 | délai 120 s | — | — | [échec conservé](artifacts/burn-flex-span.json) |

Les écarts de ces sorties CPU Flex et des sorties GPU IREE sont des caractérisations de blocs synthétiques, pas des seuils de vidéo ni des preuves de supériorité entre moteurs. SPAN est importé et compilé dans le runner Flex mais son exécution CPU `dev` à un thread a dépassé 120 s ; aucun résultat SPAN Flex n'est donc allégué, et ce délai d'un binaire non optimisé ne mesure ni une cadence portable ni un débit GPU.

Chemin de reproduction, en restant hors GPU :

```sh
py=/home/ta2b/.local/share/kirari-modelopt/venv/bin/python
p=reports/portabilite-kirari-20261130/iree-burn
"$py" -B "$p/prepare_burn.py"
scratch=$(mktemp -d /dev/shm/kirari-burn-XXXXXX)
bash "$p/burn-probe/build-bounded.sh" "$scratch" flex 2
"$py" -B "$p/prepare_burn.py" --case temporalfix --backend flex \
    --binary "$scratch/target/debug/kirari-burn-probe"
```

Le premier build Vulkan avec la crate combinée a été arrêté au stade `cubek-matmul` par le contrôle d'espace du scratch (~3 Gio, exit 143, [journal complet](artifacts/burn-vulkan-build.log)), pas par une erreur de modèle. Le port pratique sépare donc import et runtime : [`burn-generated-runner`](burn-generated-runner/) ne dépend plus de `burn-onnx` mais compile exactement les `.rs/.bpk` déjà générés, vérifiés SHA-256 avant toute construction. Le [nettoyage tracé](artifacts/burn-private-scratch-pruned.json) ne porte que sur les bibliothèques et sources inactives de notre scratch selon `cargo tree` Vulkan ; les archives `.crate` permettent leur réextraction, le binaire Flex et les preuves sont conservés. L'unique reprise minimale autorisée `build-bounded.sh "$scratch" vulkan 3 "$p/burn-generated-runner"` (`--offline --locked`, -j1, délai 240 s) a également été arrêtée par le quota au stade `cubecl-opt` (exit 143, [journal](artifacts/burn-vulkan-generated-build.log)). Retirer les dépendances host d'import change certaines empreintes Rust et a imposé une recompilation en doublon. **Pas de binaire Burn Vulkan final ni d'exécution GPU Burn.** Les six anciens doublons de bibliothèques (`rlib`/`rmeta`) de notre tentative abandonnée ont été supprimés, [liste verrouillée](artifacts/burn-old-duplicates-removed.tsv), pour ramener le scratch à 2 885 758 976 octets alloués (~2,69 Gio). Le moniteur utilise désormais `du -sB1` (pages allouées tmpfs, plutôt que tailles apparentes) avec marge 32 Mio.

Estimation de la reprise après cet arrêt : le graphe `cargo tree` minimal compte 241 noms de paquet actifs, dont 224 ont au moins un artefact de bibliothèque et 17 n'en ont aucun (cela ne garantit pas que les 224 sont le bon hash de features). Les 17 manquants incluent `cubek-matmul`, `cubek-convolution`, `cubek-attention`, `cubek-reduce`, `burn-cubecl`, `burn-cubecl-fusion`, `burn-fusion` et `burn-wgpu`, total 7 378 547 octets source. Les ratios déjà mesurés taille source → `rlib/rmeta` sont 14–168× (burn-nn 42,5× ; cubecl-std 71,2× ; cubecl-ir 167,9×). Hypothèse de moyenne 60–120× : 0,44–0,89 Go pour les manquants ; environ 0,40 Go supplémentaires de bibliothèques downstream déjà présentes sous l'ancienne empreinte pouvant nécessiter recompilation ; 0,25–0,50 Go de marge linkage/objets transitoires. Pic estimé 3,7–4,4 Gio ; cette estimation a motivé la demande d'une exception bornée à 5 Gio alloués.

**Exception autorisée et build Vulkan réussi, exit 0** : `build-bounded.sh "$scratch" vulkan 5 "$p/burn-generated-runner"`. Prévol MemAvailable = 20 779 532 KiB et tmpfs libre 17 788 653 568 octets, un job, délai 240 s, garde marge 128 Mio et arrêt si MemAvailable <6 Gio. Reprise Rust achevée en 1m39s, scratch 4 053 659 648 octets alloués (~3,78 Gio), binaire dev non optimisé de 263 903 888 octets. Les trois couples `.rs/.bpk` copiés dans son `OUT_DIR` ont exactement les SHA générés initialement. Le binaire reste en mémoire `/dev/shm/kirari-burn-SgNWiz/target/debug/kirari-burn-vulkan-generated`, SHA `3cf80487394e9735ae98c731db0c44a0ee03ee7aee51b52c644dcb0ba6797ba3`. Preuve : [JSON binaire](artifacts/burn-vulkan-binary.json) et [journal complet](artifacts/burn-vulkan-generated-build-5g.log). Pas d'exécution GPU dans le build ; aucun chrono exploitable à partir du binaire dev.

L'exécuteur Vulkan demande explicitement `--execute-vulkan`, indice discret, nom physique, PCI physique et nouveau `--runtime-dir` dans le scratch. Le wrapper Python prend les deux locks, isole le cache XDG et vérifie la sortie FP16 avant comparaison à l'oracle. Le runtime Burn/Vulkan est construit avec sa feature autotune normale : pendant une qualification de sortie, il peut lancer des essais JIT/autotune internes dont les temps/décisions ne sont pas qualifiés. Ne réutiliser aucune sélection persistante de ce cache privé pour une future mesure. Ne pas appeler ce mode sans créneau GPU réservé et identité matérielle confirmée.

**Qualification de fonctionnement Burn Vulkan réalisée**, sur créneau GPU explicitement réservé : les trois blocs ont exécuté avec `Device::vulkan(DiscreteGpu(0))` et `device.sync()`, sortie shape et dtype FP16 exactes, même device de sortie, finies, face au SHA oracle commun. La carte a été vérifiée à chaque subprocess par nom NVIDIA GeForce RTX 4070 Ti et adresse PCI `0000:01:00.0` (UUID NVML `734b8f77-0247-bd1e-82eb-5a94bb031e31`), fingerprint runtime `spirv_4318_10114`. Aucun autre mode backend compilé pour ce binaire, aucun repli CPU choisi. Un délai strict 60 s par cas, cache neuf différent pour chaque cas, aucune mesure externe de temps ni comparaison vidéo :

| Bloc Vulkan | Max abs. | p99 abs. | RMS | Reçu |
|---|---:|---:|---:|---|
| TemporalFix B2 | .011576414 | .002396032 | .000795926 | [JSON](artifacts/burn-vulkan-temporalfix-quality.json) |
| RIFE 4.25 B4 | .078548431 | .010087013 | .002126225 | [JSON](artifacts/burn-vulkan-rife-quality.json) |
| SPAN C64 B4 | .003476024 | .000428468 | .000118355 | [JSON](artifacts/burn-vulkan-span-quality.json) |

La sortie RIFE Vulkan a des écarts plus grands que le bras Flex CPU testé ; examiner les opérations/accumulations en cause avant toute admission de qualité. Les trois résultats prouvent que le code généré ONNX→Burn peut effectivement s'exécuter sur cette RTX, pas la qualité vidéo finale, les performances ou l'interop avec les buffers du lecteur. Aucun résultat AMD/Intel/Apple. Les trois tests ont terminé et libéré les verrous ; scratch final 4 055 080 960 octets alloués. Exemple de contrôle qualité seulement, à ne lancer qu'après autorisation d'un nouveau créneau et avec cache **neuf** :

```sh
"$py" -B "$p/prepare_burn.py" --case temporalfix --backend vulkan --execute-vulkan \
    --binary "$scratch/target/debug/kirari-burn-vulkan-generated" \
    --gpu-index 0 --expect-device-name 'RTX 4070 Ti' --expect-pci 0000:01:00.0 \
    --runtime-dir "$scratch/runtime-quality-nouveau-cas" --timeout 60
```

Burn/CubeCL restent des candidats, non intégrés au lecteur. Pour un vrai banc, compiler `Release`, écarter tous ces caches de qualité, comparer à l'oracle et au témoin Vulkan/CUDA parité à l'identique, puis intégrer le consommateur et vérifier la cadence, en conservant le chemin NVIDIA de production.

Sources : [Burn ONNX 0.22.0](https://docs.rs/burn-onnx/0.22.0/burn_onnx/import/struct.ModelGen.html), [Device Burn 0.22.0](https://github.com/tracel-ai/burn/blob/v0.22.0/crates/burn-tensor/src/device.rs), [TensorData 0.22.0](https://docs.rs/burn-tensor/0.22.0/burn_tensor/struct.TensorData.html), [exemple upstream d'import](https://github.com/tracel-ai/burn-onnx/tree/96660512a3fa72cf21c4a77226659b37e95d9f64/crates/model-checks/alexnet).

### Série de service résidente (préparée, 30/11)

Nouveau `resident_service.py` : IREE réutilise l'ABI/fence existantes, seuils **de répétabilité de la même variante** fixés à ses métriques déjà mesurées, 3 warmups et 10 mesures du service hôte, puis sortie SHA vérifiée hors chrono. Burn a un nouveau binaire distinct `burn-generated-runner/src/bin/resident_service.rs`, charge les poids et l'entrée une seule fois, synchronise avant tout chrono, vérifie la sortie initiale contre le contrôle précédent, chronomètre uniquement `forward`+`device.sync`, puis compare bit à bit la sortie après la série ; aucun transfert hôte dans les 10 mesures. Le wrapper vérifie d'abord indépendamment l'oracle et les trois métriques de sa propre variante, dans un cache privé neuf qui sert ensuite au warmup/timing, deux verrous.

Build CPU du nouveau binaire : exit 0, 1,57 s (dépendances déjà compilées), scratch RAM 4,1 Gio sous cap 5, SHA `c36355de03df3ba9b2020f1685adc387d9ad3050d6393e6c1dd64bfb9e5e5913`, `--help` OK. Toujours **dev host non optimisé**, donc seulement diagnostic de service et non comparaison Release équitable ; GPU kernels du runtime distincts. Tests IREE 6/6 verts, plan-only ne lance aucun GPU. La matrice comparative et ses sorties ne peuvent être qualifiées qu'après un créneau explicite. Les résultats de qualité historiques et caches ne sont pas réutilisés comme mesures de performance.
