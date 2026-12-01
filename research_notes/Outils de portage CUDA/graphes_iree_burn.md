# Automatiser les graphes Kirari vers IREE et Burn

Recherche et essais CPU du 30 novembre 2026. Cibles GPU compilées hors exécution. Aucun changement de production, aucun classement, aucun profil ou plan TensorRT modifié.

## Quelle base reprendre depuis TensorRT ?

### Takeaway

Le bon contrat réutilisable est le sous-graphe ONNX authentifié **avant** le builder TensorRT, avec ses poids, opset, forme, types et conventions d'entrée/sortie. Ne pas convertir un `.engine` ou `.plan`.

### Cited Findings

- TensorRT décrit le moteur/plan comme une sérialisation exécutable optimisée pour le déploiement ; contraintes de compatibilité GPU/plateforme/version et compilation des tactiques, même si les modes de compatibilité plus larges sont activés. Les options de refit ne sont pas un export ONNX. — [TensorRT 11.5.0, fonctionnement](https://docs.nvidia.com/deeplearning/tensorrt/11.5.0/architecture/how-trt-works.html), [compatibilité](https://docs.nvidia.com/deeplearning/tensorrt/11.5.0/inference-library/engine-compatibility.html), [refit](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/refitting-engines.html).
- IREE importe ONNX en dialecte Torch/MLIR puis compile statiquement vers un module VMFB de la cible ; Burn génère du Rust typé et des poids `.bpk` depuis ONNX. Ni le flux IREE ni le flux Burn n'accepte un plan TensorRT comme graphe d'entrée. — [guide ONNX IREE](https://iree.dev/guides/ml-frameworks/onnx/), [Burn ModelGen 0.22.0](https://docs.rs/burn-onnx/0.22.0/burn_onnx/import/struct.ModelGen.html).
- Le split RIFE Kirari sépare des blocs convolutionnels aux résolutions internes et glue native (warp, remontée et fin). Le modèle exact `bloc4` exporte Y4 à 52 canaux ; le consommateur n'est pas inclus dans ce segment. — `docs/rife-fusionne.md` du dépôt (local).

### Inferences

- Automatise : manifeste du sous-graphe → vérifie hash/opset/ABI → copie éventuelle de métadonnées dûment tracée → compile IREE ou génère Burn → empreinte outil/cible/forme/précision → test oracle → cache explicite. Réutiliser les partitions et ports du lecteur ; ne pas tenter de traduire une tactique fusionnée contenu dans le plan.
- Conserver les identités de paire/fenêtre, sources, slots, strides, conventions warp et accumulations du lecteur. Les partitions réduisent le travail d'import mais la glue et les plugins TRT demandent une voie portable séparée. Un modèle intégral, si disponible, reste un candidat différent de la chaîne découpée.

### Gaps

- Pas de traducteur général `.plan` → ONNX fidèle identifié dans les outils officiels, et main/RC ne sont pas altérés. L'Engine Inspector peut étayer un audit côté TensorRT, mais ne livre pas le graphe source portable ni ses poids reconstructibles.

## Import réel IREE et validateur Burn

### Takeaway

Les trois sous-graphes FP16/NCHW communs s'importent dans IREE 3.14.0 et se compilent pour CPU. Sur trois cibles Vulkan hors exécution, RIFE `bloc4` compile ; les deux autres échouent au codegen. Burn 0.22.0 annonce tous les opérateurs de ces trois partitions, mais son convertisseur n'a pas été construit sous la limite disque et son support effectif (précision, formes, attributs) reste à démontrer.

### Cited Findings

- IREE : packages stables PyPI `iree-base-compiler[onnx]` + `iree-base-runtime` et CLI `iree-import-onnx`; import de graphes depuis la version de l'opset conservée (pas de conversion vers 17 imposée ici). Pour Vulkan sélectionner `--iree-hal-target-device=vulkan --iree-vulkan-dispatch-abi=all --iree-vulkan-target=<arch>`, pour CPU `--iree-hal-target-device=local --iree-hal-local-target-device-backends=llvm-cpu`. — [guide ONNX](https://iree.dev/guides/ml-frameworks/onnx/), [guide Vulkan](https://iree.dev/guides/deployment-configurations/gpu-vulkan/), [release 3.14.0](https://github.com/iree-org/iree/releases/tag/v3.14.0).
- Burn 0.22.0 : `onnx2burn <input> <output_dir> --no-simplify --no-partition` (optionnel pour éviter deux transformations lors d'une qualification de référence). En interne `ModelGen::new().input(...).out_dir(...).run_from_cli()` génère les modules et des poids ; `Model::from_file` ou `from_bytes` doit charger les poids, `new` seul ne les charge pas. — [CLI épinglée](https://github.com/tracel-ai/burn-onnx/blob/96660512a3fa72cf21c4a77226659b37e95d9f64/crates/burn-onnx/src/bin/onnx2burn.rs), [guide](https://burn.dev/books/burn/onnx-import.html).
- Burn marque supportés `Conv2d`, `ConvTranspose2d`, `Add`, `Mul`, `Relu`, `LeakyRelu`, `Tanh`; `GridSample`, `Resize`, `DepthToSpace` le sont aussi sur la matrice mais ne figurent pas dans ces graphes. La table ONNX n'est pas un test de leurs paramètres ni du dtype d'un backend particulier. — [matrix 0.22.0](https://github.com/tracel-ai/burn-onnx/blob/96660512a3fa72cf21c4a77226659b37e95d9f64/SUPPORTED-ONNX-OPS.md).
- `burn-onnx` 0.22.0 `import` dépend déjà de Burn/Flex, burn-pack, burn-store et onnx-ir : sans binaire précompilé de release, ne pas supposer une petite compilation. — [Cargo.toml épinglé](https://github.com/tracel-ai/burn-onnx/blob/96660512a3fa72cf21c4a77226659b37e95d9f64/crates/burn-onnx/Cargo.toml), [release](https://github.com/tracel-ai/burn-onnx/releases/tag/v0.22.0). Le registre Rust local ne contient ni ces crates ni `onnx2burn`.

Mesures locales (preuves : `reports/portabilite-kirari-20261130/iree-burn/artifacts/iree-compilation.json`, logs des commandes et `iree-cpu-parity.json`) :

| Graphe / opset | Formes FP16 entrée → sortie | Import IREE | VMFB CPU | Vulkan Ada / RDNA3 / générique |
|---|---|---|---|---|
| TemporalFix bloc2, 18 | 1×26×270×480 → 1×11×68×120 | OK | OK | échec / échec / échec |
| SPAN C64 bloc4, 20 | 1×64×540×960 → identique | OK | OK | échec / échec / échec |
| RIFE 4.25 bloc4, 16 | 1×28×384×640 → 1×52×192×320 | OK* | OK | OK / OK / OK |

* RIFE original SHA `6118b4fa…` n'énonce pas le rang de sortie ; le dérivé `rife-sortie-inferee.onnx` SHA `8fd4b4ae41fabf1eff832fe8f5eb50f01fb56c7c13ad1b0f6aa96088d15e430b` ajoute uniquement la forme inférée ONNX, vérifié en retirant ce champ et en comparant le protobuf intégral à l'original. Le modèle commun original reste intact. SPAN `f6e79e4…` a plusieurs imports de domaines mais pas de nœud non standard dans la portion; TemporalFix `99aae939…` est utilisé tel quel.

IREE exact : wheel PyPI 3.14.0, compiler `3.14.0rc20261115 @ 5332c68297a68fafd596277d7686f91009ebf1cb`, LLVM 24.0.0git (le runtime wheel a la même version de paquet). Les erreurs Vulkan Ada/RDNA3 sont `failed conversion to GPU subgroup MMA ops` pour asso TemporalFix et `no GPU subgroup mma compute ops generated` pour SPAN ; pour cible générique les deux échouent à légaliser `vector.bitcast` de `<2xf32>` vers `<4xf16>`. C'est une limite constatée de cette combinaison version/graphe/cible, pas une impossibilité générale. Les journaux exacts sont conservés. RIFE Vulkan produit trois VMFB non vides, sans chargement matériel.

Contrôle **CPU uniquement** : mêmes octets d'entrée f16 issus du manifeste commun, IREE `local-sync` f16, référence ONNX Runtime 1.30.0 `CPUExecutionProvider` FP32 des poids FP16 livrés, aucune modification des seuils. Sorties de bonne forme/type, finies. Pas de seuil universel : les écarts sont rapportés, pas qualifiés de succès vidéo.

| Graphe | Erreur absolue max | p99 absolue | MAE |
|---|---:|---:|---:|
| TemporalFix | 0,009399 | 0,001884 | 0,0004735 |
| SPAN | 0,002610 | 0,0003553 | 0,00006626 |
| RIFE | 0,024724 | 0,005311 | 0,0003997 |

Reproduction locale (pas de GPU) :

```sh
cd /home/ta2b/Documents/Ultimate-Anime-VideoPlayer
PY=/home/ta2b/.local/share/kirari-modelopt/venv/bin/python
T=reports/portabilite-kirari-20261130/iree-burn
"$PY" -B "$T/graphs.py"
"$PY" -B "$T/run_iree.py" --cpu temporalfix span rife
"$PY" -B "$T/run_iree.py" --vulkan-target rdna3 temporalfix span rife
"$PY" -B "$T/run_iree.py" --vulkan-target generic temporalfix span rife
"$PY" -B "$T/qualify_cpu.py" temporalfix rife span
```

Les commandes de compilation Vulkan retournent 1 dans les trois lots du fait de TFix et SPAN ; ce n'est pas un problème de lancement. Le script continue les autres graphes et consigne les codes par graphe. Les wheels releases sont épinglés SHA-256 et gardés dans `.tools`; la bibliothèque native du compilateur de 317 Mio est extraite dans un `memfd` RAM sans copie sur disque. Pas de paquet système. `graphs.py` vérifie les trois identités et les formes et `qualify_cpu.py` ne stocke pas les grosses fixtures SPAN.

### Inferences

- Prochaine expérience IREE selon la raison d'échec : reproduire les convolutions concernées sur un mini-graphe de mêmes shapes/types, vérifier les passes SPIR-V et la prise en charge de la matrice coopérative ; une correction amont ou un paramètre de lowering connu est préférable à une modification du modèle. Un import FP32 de secours peut aider à isoler la cause, mais n'est pas le candidat FP16 demandé.
- Pour Burn, le premier prochain test est construire uniquement `onnx2burn` épinglé sur un poste disposant d'espace, générer les trois modules sans simplification, puis les lancer Flex CPU avec dtype f16 vérifié (si backend ne prend que f32, consigner comme oracle distinct). Tester ensuite Vulkan, CUDA et ROCm selon la capacité. Un succès de la table d'opérateurs n'est pas une importation réussie.

### Gaps

- Aucun modèle Burn réellement généré/exécuté ici, aucune garantie de parité Burn FP16. Aucune exécution GPU IREE et pas d'évaluation de cadence, qualité vidéo, interop, temps de JIT ou consommation sur les trois cibles. Les résultats CPU mesurent le calcul de partitions isolées, pas la fidélité en lecture.

## Déployer sans casser la cadence et les buffers ?

### Takeaway

IREE est un module AoT déjà compilé pour une architecture ; Burn fournit du code Rust avec backend runtime (CubeCL et CubeK pour GPU). Les deux offrent un point d'intégration, mais il faut prouver l'accès au même device et aux mêmes buffers sans copie implicite.

### Cited Findings

- IREE expose une API C et un HAL qui sait importer des allocations externes ; `DEVICE_ALLOCATION` sur Vulkan requiert buffer device address et utilise VkDeviceAddress, avec ownership explicitement documenté. — [allocator.h v3.14.0](https://github.com/iree-org/iree/blob/v3.14.0/runtime/src/iree/hal/allocator.h), [C API](https://iree.dev/reference/bindings/c-api/).
- IREE 3.14.0 a `iree_hal_vulkan_wrap_device` pour employer un VkDevice externe. L'appel reçoit les VkInstance/PhysicalDevice/Device, features/extensions réellement activées, ensembles de files compute, transfer et sparse. Ce n'est pas la preuve que n'importe quel VkBuffer d'un device différent se partage. — [Vulkan api.h v3.14.0](https://github.com/iree-org/iree/blob/v3.14.0/runtime/src/iree/hal/drivers/vulkan/api.h).
- Burn a changé ses types Tensor/Device dans 0.22 et repose sur CubeCL pour accélération CUDA, ROCm, Metal et Vulkan/WebGPU. Le runtime et ses allocations ne sont pas universellement interopérables. — [Burn release](https://github.com/tracel-ai/burn/releases/tag/v0.22.0), [CubeCL #291](https://github.com/tracel-ai/cubecl/issues/291), [tenferro interop #2116](https://github.com/tensor4all/tenferro-rs/issues/2116).
- Burn `CustomOp` et `OpOverride` sont les points d'extension de l'import, respectivement pour des nœuds absents et pour changer le code généré de nœuds déjà pris en charge. — [Burn import docs](https://burn.dev/books/burn/onnx-import.html).

### Inferences

- IREE : adapter C++ utilisant device externe et VM module, buffers `device-local` importés quand les flags/alignements nécessaires existent, pas de `to_host()` en chemin GPU, suivi des queues et de la fin de consommation, pas de réemploi ring en avance. Vérifier la convention de stockage NCHW/strides ; même adresse ne prouve pas même disposition ni absence de trafic.
- Burn : isoler une ABI C externe pour les partitions et modèles générés, choisir le backend via dispositif contrôlé ; garder les kernels de glue existants derrière le contrat, ne les remplacer que lorsque le partage mémoire, fences et compilation ont été prouvés. Cache de compilation JIT à version et architecture fixées ; `.bpk` n'est pas un plan précompilé.
- Pour départager à terme : graphes importés → partition sur GPU avec entrées/sorties résidentes → glue consommatrice → lecture réelle face au Vulkan actuel en conservant les replis. Tester les invalidations, seek, saturation et synchronisation timeline. Comparer seulement à même modèle, poids, dtype et résolution, après validation numérique.

### Gaps

- Aucun test d'import de VkBuffer/PJRT/CUDA depuis le lecteur, aucune trace montrant l'absence de transfert latent ou l'acquittement des slots pour IREE/Burn. Ces interfaces sont des pistes à qualifier, pas des garanties d'architecture ou de vitesse.
