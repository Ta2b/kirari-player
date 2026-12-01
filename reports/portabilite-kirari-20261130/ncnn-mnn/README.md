# NCNN/MNN — imports réels et gardes CPU (2026-11-30)

## Verdict du périmètre

- NCNN : les trois dérivations communes ONNX FP16 échouent **au chargement** malgré le retour 0 du convertisseur PNNX. Les trois dérivations promues FP32 et le contrôle synthétique fonctionnent sur CPU et passent la comparaison indépendante FP32. Ces objets ne qualifient pas la précision FP16 de production.
- MNN : le paquet upstream 3.6.2 Linux x86_64 cp312 échoue à l'import du convertisseur Python et du runtime sur glibc 2.44. Les deux SO demandent une pile exécutable (RWE), rejetée par le chargeur. Même constat d'en-têtes sur quatre anciennes roues, et libMNN.so C++ Linux 3.6.2. Les constructions source upstream CPU+Vulkan Image **et Buffer** sont réussies sans pile exécutable. Les trois conversions ONNX relevées FP32 réelles fonctionnent ; leur parité FP32 CPU est rouge par défaut mais verte avec le hint officiel Winograd=0 (sans modifier les graphes ni les seuils).
- Après autorisation des créneaux GPU et prise des deux verrous Kirari, les trois blocs **NCNN Vulkan FP32 et MNN Vulkan Buffer FP32 instrumenté** ont réellement passé leur qualification sur RTX 4070 Ti. Pas de répétition chronométrée ni classement, et l'occupation du bureau interdit une mesure comparative. Aucun changement des profils, du lecteur ni de ses poids originaux.

## Matrice vérifiée

Témoins : `../fixtures.json`, authenticité vérifiée par le script commun. Entrées PCG64 FP16, promotion exacte en FP32 ; l'oracle est ORT CPU FP32 du script commun, indépendant du runtime candidat. Ses SHA de données de sortie concordent avec `../reference-cpu.jsonl` pour tous les cas.

| Cas | PNNX direct f16 → load NCNN | PNNX levé f32 → NCNN CPU | Sortie | Max abs | RMSE |
|---|---|---|---|---:|---:|
| Synthétique | non essayé | vert | 1×2×5×7 | 2,38e-7 | 3,96e-8 |
| TemporalFix B2 | rouge -1 | vert | 1×11×68×120 | 8,77e-6 | 5,02e-7 |
| SPAN B4 | rouge -1 | vert | 1×64×540×960 | 4,41e-6 | 2,48e-7 |
| RIFE 4.25 B4 | rouge -1 | vert | 1×52×192×320 | 1,068e-4 | 3,97e-6 |

Garde de l'éprouvette FP32 : forme et dtype exacts ; tous éléments finis ; `abs(delta) <= 1e-4 + 1e-4*abs(oracle)` pour chaque élément, zéro dépassement. Pas une garde de qualité vidéo ni un remplacement des garde-fous de Kirari. Shape inference fixe le rang de sortie RIFE sur la copie FP32. Les valeurs de poids sont exactement préservées lors de la levée, les arrondis intermédiaires FP16 ne le sont pas.

### Qualification Vulkan réelle (une sortie, aucune répétition chronométrée)

NCNN C++ 20261020, dispositif physique NVIDIA GeForce RTX 4070 Ti (vendor PCI 0x10de, device 10114, index 0, pilote Vulkan valeur brute 2601615744). Gardes FP32 identiques à CPU ; SHA des entrées et sorties oracle toujours identiques au manifeste commun. Invariants des couches non-Input inspectés et reçus de transferts logiques archivés.

| Cas | Résultat | Max abs | RMSE | Couches non-Input Vulkan | H2D / D2H explicites (octets) |
|---|---|---:|---:|---:|---:|
| TemporalFix B2 | vert | 6,646e-6 | 4,184e-7 | 31 | 13 478 400 / 359 040 |
| SPAN B4 | vert | 3,219e-6 | 1,777e-7 | 9 | 132 710 400 / 132 710 400 |
| RIFE 4.25 B4 | vert | 2,527e-5 | 1,040e-6 | 51 | 27 525 120 / 12 779 520 |

Zéro valeur hors garde dans chacun ; un upload et un download explicites par bloc, `cpu_fallback=false` selon l'audit du dispatch, pas de trace hardware des transferts internes. Les reçus `logs/*.ncnn.vulkan.{json,stderr}` ont `service_ms_host_excluding_explicit_io=[]`. La commande exacte passait `--reps 0`, avec verrous `/run/user/1000/kirari-banc-zml-1000.lock` puis `build/chantier-nvidia/rtx.lock` et `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json`. Le GPU a été rendu libre après les trois cas. Le binaire lancé a SHA-256 `4c7121b392be31b26fe9e0c37092e258b8542053758f7ee40926397026c549e2`.

### Variante officielle NCNN FP16 — stockage exact ; résultats GPU sans verdict qualité

L'outil `ncnnoptimize` du SDK officiel 20261020 (SHA-256 `add1dfc949c2aea9f04c4a642363b59a1734928782bc056e25343a8808b11bec`) fournit le stockage FP16 avec flag 1 ou 65536. Le [code versionné](https://raw.githubusercontent.com/Tencent/ncnn/20261020/tools/ncnnoptimize.cpp) fixe explicitement ce mode ; [ModelWriter](https://raw.githubusercontent.com/Tencent/ncnn/20261020/tools/modelwriter.h) écrit les convolutions avec le tag FP16 0x01306B47. L'optimiseur peut transformer un graphe en général, mais ici la topologie (types, noms, arêtes) est identique à PNNX et les fichiers .param flags 0/1 sont byte-identiques ; le bin flag0 est byte-identique au bin PNNX original.

`verify_fp16_weights.py` parcourt rigoureusement les tags, poids et padding du format NCNN sur nos huit types. Chaque valeur de poids FP32 promue est exactement représentée par le FP16 ; biais et MemoryData non compressés restent byte-identiques. Le parseur exige la consommation de tous les octets ; aucune tranche ignorée.

| Cas | Valeurs de poids converties exactement | Biais FP32 inchangés | MemoryData FP32 inchangés | Bin avant / après (octets) |
|---|---:|---:|---:|---:|
| TemporalFix B2 | 31 680 | 467 | 192 | 129 400 / 66 040 |
| SPAN B4 | 114 688 | 256 | 0 | 459 792 / 230 416 |
| RIFE 4.25 B4 | 108 992 | 356 | 256 | 438 460 / 220 476 |

Les trois sorties CPU avec poids sérialisés FP16 et runtime CPU FP32 passent exactement les mêmes métriques que les poids sérialisés FP32. Cela valide le stockage, pas des calculs GPU FP16.

Deux modes GPU distincts réellement testés dans un second créneau sous les deux verrous, `--reps 0`, binaire SHA-256 `f2bc82284f3803d2878868b1cbedfffce092ebe3bb9c6018b35f764315670992` : `fp16-storage` demande storage/packed=true, arithmetic=false ; `fp16-arithmetic` ajoute arithmetic=true. Le lanceur exige les capacités du pilote et les formats VkMat 16 bits à l'entrée/sortie, mais une option demandée ne prouve pas l'accumulation interne de chaque opération.

| Cas | Stockage FP16 max abs / RMSE vs oracle FP32 | Arithmétique FP16 max abs / RMSE vs oracle FP32 |
|---|---:|---:|
| TemporalFix B2 | 0,007675 / 0,0005982 | 0,021146 / 0,001617 |
| SPAN B4 | 0,011204 / 0,0005585 | 0,016795 / 0,001023 |
| RIFE 4.25 B4 | 0,078283 / 0,003407 | 0,116372 / 0,005770 |

Les six sorties sont finies avec forme correcte, stockage externe device 16 bits, compteurs d'entrée/sortie explicites chacun 1 et audit de dispatch sans CPU ; le device packing observé est 1 (TFix) ou 4 (SPAN/RIFE) malgré packing host désactivé. Pas de garde produit FP16 définie : le verdict est `UNQUALIFIED_FP16_NO_QUALITY_THRESHOLD` et **aucun classement**. La garde FP32 non modifiée figure à titre diagnostic (nombreux écarts hors cette tolérance), pas comme verdict FP16. Le lanceur interdit un chrono FP16 tant que cette qualification n'est pas définie.

Reproduction hors GPU :

```bash
sdk=/tmp/kirari-ncnn-mnn.2OnqRB/ncnn-20261020-ubuntu-2404-shared
for id in tfix span rife; do
  # Dossier et fichiers d'essai neufs recommandés ; ici, artefacts déjà produits.
  "$py" -B "$p/verify_fp16_weights.py" "$p/artifacts" "$id"
done
```

Les commandes d'origine `LD_LIBRARY_PATH="$sdk/lib" "$sdk/bin/ncnnoptimize" INPUT.param INPUT.bin OUTPUT.param OUTPUT.bin 0` et flag `1` écrivent des témoins distincts dans `artifacts/optimize_f16_trial/`. Pour reproduire un essai GPU qualité seul, passer `fp16-storage` ou `fp16-arithmetic` en septième argument de `replay.sh qualify-vulkan`, avec le lanceur recompilé actuel.

## Rejeu CPU avec les artefacts privés présents

Depuis la racine du dépôt :

```bash
p=reports/portabilite-kirari-20261130/ncnn-mnn
py=/home/ta2b/.local/share/kirari-modelopt/venv/bin/python
"$py" -B "$p/test_probe.py"
(cd "$p" && sha256sum -c artifact-sha256.tsv)
for id in synth tfix rife span; do
  timeout 180 bash "$p/replay.sh" cpu-ncnn "$id" || exit
done
```

La boucle reprend les entrées communes en mémoire, aucun gros dump FP32 sur disque. `OMP_NUM_THREADS=2`, ORT CPU deux threads, option NCNN Vulkan = false, calcul/stockage FP16 = false, packing désactivé sur cette sonde. Les sorties JSON individuelles dans `logs/` portent empreinte du graphe d'import, original FP16, oracle sérialisé, entrées/sorties brutes et produit NCNN. Les erreurs directes sont dans `*.direct-fp16.load.log`. Les imports MNN sont dans `mnn.*.import.log` et `mnn.convert-tfix.log` ; la preuve ELF est `mnn.elf-readelf.log`.

## Reconstituer les dépendances / modèles

Python 3.12.16, NumPy 2.5.5, ONNX 1.21.0, ORT 1.30.0 ; les sorties de référence commune également reproduites avec ORT 1.32.0. Les versions et SHA-256 des roues officielles sont épinglées dans `package-lock.tsv` (URL directe PyPI) : PNNX 20261020, NCNN 1.0.20261020, MNN 3.6.2. Les roues sont d'abord authentifiées par SHA, puis extraites sans installation. Aucun paquet de système touché. SHA des SO extraites :

| Fichier | SHA-256 |
|---|---|
| pnnx (binaire extrait) | `4db234cb90a27dc15e04e0d0edf5706c7a488ab8e6235cf8c146c6ec80fd9355` |
| ncnn Python SO | `57558f6c961b2504f78b03414c5d785ab20d57dfa75dff8f7a7a3c87a62d6c5b` |
| MNN _mnncengine | `65b685ad5cd4e2062171efa32f1c3d11c99230b50d5efadda5eeaea387557ed2` |
| MNN _tools | `0f6acdc03d71230ab9c040a4027250267cc780df0b2bb75fc4c6c8da4213c6ab` |

Le dossier `runtime-ncnn/` et les graphes/poids `artifacts/` restent privés, ignorés par Git ; ils ne sont pas proposés à la distribution. Les copies PNNX (84,4 Mio), MNN upstream refusé (57 Mio) et le ZIP SDK NCNN (12 Mio) ont été supprimées de cette copie de travail *après* conversion/attestation et avec accord explicite de recycler ces artefacts ; les empreintes/URL officielles permettent de récupérer chacun. Le dossier temporaire privé `/tmp/kirari-ncnn-mnn.2OnqRB` contient les intermédiaires et le SDK Vulkan C++ NCNN décompressé (~30 Mio). Le total persistant est ~34 Mio.

Si la conversion doit être refaite, extraire le binaire PNNX authentifié dans un emplacement avec assez de place en respectant les plafonds et **ne pas extraire en parallèle des copies locales déjà conservées**. Le sous-ordre de préparation exige un dossier neuf :

```bash
# PNNX désigne le binaire officiel authentifié déjà extrait.
bash "$p/replay.sh" prepare-ncnn tfix "$PNNX" "$p/nouvel-essai-tfix"
# Autres identifiants : span, rife, synth.
```

Le sous-ordre ne remplace pas les artefacts vérifiés. Il part du graphe source authentifié, le promeut en FP32 et lance `pnnx input.onnx inputshape=[1,C,H,W]f32 fp16=0 device=cpu` avec noms explicites, puis teste le résultat CPU. Le préfixe d'installation peut être adapté par `KIRARI_PORTABLE_PYTHON`, `KIRARI_NCNN_RUNTIME`.

Pour MNN sur une plateforme dont le paquet upstream se charge correctement :

```bash
# À réaliser seulement avec un paquet upstream corrigé ; ici, l'import échoue.
KIRARI_MNN_RUNTIME=/chemin/vers/paquet-corrige \
  bash "$p/replay.sh" prepare-mnn tfix "$p/essai-tfix.mnn"
```

Le sous-ordre utilise le wrapper `_tools.mnnconvert` avec `-f ONNX --modelFile … --MNNModel … --bizCode kirari-portable` et compare ensuite via le lanceur CPU. Une sortie non créée ou garde rouge est un échec. Cette voie n'a pas été exécutée après le refus dlopen (code conversion tfix = 1, fichier absent). Aucun succès futur présumé.

## Lanceur NCNN Vulkan — exécutable et qualification

```bash
"$py" -B "$p/probe.py" plan-vulkan ncnn --device 'UUID dispositif autorisé'
"$py" -B "$p/probe.py" plan-vulkan mnn  --device 'UUID dispositif autorisé'
```

Ces deux actions produisent un plan JSON et n'initialisent aucun loader. Elles ne sont pas des essais GPU.

La roue Python NCNN permet de demander Vulkan, mais ses bindings `Extractor::extract` n'exposent que `Mat` hôte (aucun VkMat/VkCompute). Pour séparer réellement l'entrée/sortie des calculs, `ncnn_vulkan.cpp` utilise le package officiel C++ partagé Ubuntu 24.04 NCNN 20261020, `NCNN_VULKAN=1`, compilé et lié sans exécuter le GPU. ZIP SHA-256 dans `package-lock.tsv`, libncnn.so SHA-256 : `32863c60b0778ce4c08a1d7c683a797099907375385619cd392159bf84d9b848`. Les commandes reproductibles :

```bash
t=/tmp/kirari-ncnn-mnn.2OnqRB
sdk="$t/ncnn-20261020-ubuntu-2404-shared"
clang++ -std=c++23 -O2 -Wall -Wextra -Werror -isystem "$sdk/include" \
  "$p/ncnn_vulkan.cpp" -L"$sdk/lib" -Wl,-rpath,"$sdk/lib" -lncnn -o "$t/ncnn_vulkan"
# Ne lancer qu'au créneau GPU réservé ; le wrapper reprend les deux verrous.
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json \
  bash "$p/replay.sh" qualify-vulkan tfix "$t/ncnn_vulkan" 0 0x10de 'NVIDIA GeForce RTX 4070 Ti'
```

Paires alternatives : `span` + `span-c64-b4`, `rife` + `rife425-b4`. Pour les répétitions (par ex. `--reps 5`), le script effectue d'abord un passage séparé de qualification ; il n'exécute pas la série chronométrée si la garde indépendante échoue. La C++ transmet l'entrée FP16 et renvoie la sortie FP32 sur des pipes, sans dump disque. Absence de flag GPU = rejet avant initialisation (testé rc=2). Le test unitaire simule uniquement des reçus pour vérifier le rejet du CPU/faux transferts ; ce n'est pas de la validation matérielle.

Garde source : le code NCNN [net.cpp 20261020](https://raw.githubusercontent.com/Tencent/ncnn/20261020/src/net.cpp) montre une branche CPU si `support_vulkan=false`. L'éprouvette vérifie toutes les couches non-Input avant et après initialisation des poids et après l'exécution, limite aux huit types opératoires connus et demande VkMat device en entrée/sortie. Elle refuse les dispositifs CPU/virtuels ou une identité inattendue. L'absence de repli est attestée par ce guard de dispatch sur les trois exécutions, pas encore par une trace GPU ; le profilage devra le confirmer (en particulier les opérations internes).

Mesure future : un upload explicite avant le calcul et un download après le dernier calcul, comptés avec les tailles logiques des tenseurs device (pas des octets DMA mesurés) ; le chargement des poids et les copies GPU internes ne sont pas inclus dans ces compteurs. Les temps `service_ms_host_excluding_explicit_io` incluent l'enregistrement, la soumission, l'attente et les copies internes GPU : **ce ne sont pas des timestamps GPU** (SDK NCNN_BENCHMARK=0). Les conversions/packings host sont exclus ; le packing device peut être choisi par NCNN. La sonde FP32 n'est pas une configuration de classement.

MNN et intégration complète :

- NCNN : une session réellement branchée à Kirari devra négocier son `VkDevice`, sa queue, ses allocations et la durée de vie des buffers externes ; ne pas considérer une sortie correcte comme preuve de 100 % GPU ou un `VkMat` comme preuve de partage zéro-copie.
- MNN : nécessite d'abord un paquet upstream utilisable. Puis créer session Vulkan explicite, inspecter `getSessionInfo(BACKENDS)`, callbacks et affectation réelle par opérateur. L'option `ScheduleConfig::backupType` est CPU par défaut ; le diagnostic doit explicitement écarter ajustements silencieux. Pour les buffers, valider formats/strides et backend concret plutôt que d'interpréter un `Tensor::deviceId()` comme un VkBuffer.
- Pour les deux, garde indépendante par précision/forme, puis blocs consommateurs et chaîne complète, qualifiée sur chaque OS/GPU ; mesurer chaque coût de transfert et format, jamais un classement FP32 contre FP16.

### MNN : alternative source sûre, compilation préparée

Lecture seulement des en-têtes (HTTP Range, ~11 ko par roue) via `mnn_wheel_stack_probe.py` : roues officielles Linux x86_64 CPython 3.0.0, 3.2.0, 3.5.0, 3.6.1, les deux extensions ont toutes PT_GNU_STACK flags 7 (RWE). L'archive C++ Linux officielle 3.6.2 (314 662 232 octets) est trop large pour le cap initial et ses `libMNN.so` Debug/Release réclament aussi RWE selon leur en-tête sondé (~9 ko transférés). Ces sondes partielles ne vérifient pas le SHA complet des archives, aucune n'est exécutée. Reçus `logs/mnn-*.range-stack.json`.

La voie sûre est le checkout officiel MNN 3.6.2 commit `7e3c6fb5225d3ccf22807ee641332669df34650d`, dans `/dev/shm/kirari-mnn-source.1KvvnM`. Sparse checkout CPU/Vulkan, convertisseur, 3rd_party, CMake et outils audio/cpp requis. Configuration MinSizeRel sans backend SSE optimisé explicite, CUDA/OCL/TensorRT désactivés, Vulkan explicitement ON et converter ON. Pas de contournement de la protection : le linker emploie `--warn-execstack,--error-execstack` et la sonde finale exige PT_GNU_STACK RW. Le premier configure a trouvé un dossier tools/audio manquant, ajouté via sparse checkout ; le premier build avec GCC 16 a révélé un conflit `__STRICT_ANSI__` + gnu++11, corrigé par `CMAKE_CXX_EXTENSIONS=OFF` sans modification source ni changement de sécurité. Le configure corrigé planifie 785 objets ; une dernière inclusion tools/cpp/ConfigFile.hpp nécessitait d'étendre le checkout, puis cinq étapes afin de terminer.

`build-mnn-source.sh` lance un seul job, budget /dev/shm surveillé 512 Mio (jusqu'à 1 Gio autorisé au besoin) ; aucune dépendance système installée. Le build Image final a rendu 0, scratch 122 167 296 octets (~116,5 Mio), et **GNU_STACK RW** pour MNNConvert, libMNN.so et libMNNConvertDeps.so. Les SHA de ces objets sont dans `logs/mnn-source-image-build-attestation.log`; copies attestées préservées dans le scratch `attested-image/`. `mnn_cpu.cpp` a compilé, lié, et exécuté CPU explicitement (`BACKENDS=0`) sans initialiser Vulkan. Le backend Vulkan Image est compilé, pas exécuté.

**Diagnostic numérique réellement testé sur les .mnn issus du FP32 relevé** (pas ONNX FP16 direct). MNNConvert a importé les quatre graphes y compris le synthétique, sans changer les témoins ; synthétique vert avec défaut, mais les trois graphes réels donnent des écarts avec le moteur CPU par défaut (precision High, hint Winograd défaut 3). Réexporter avec `--optimizeLevel 0` donne exactement les mêmes métriques, et ne résout pas l'écart. Garder les mêmes .mnn optimisés et ne changer que `Interpreter::setSessionHint(WINOGRAD_MEMORY_LEVEL, 0)` avant session fait passer les trois : [ConvolutionFloatFactory.cpp 3.6.2](https://github.com/alibaba/MNN/blob/3.6.2/source/backend/cpu/compute/ConvolutionFloatFactory.cpp) sélectionne explicitement DenseConvolutionTiledExecutor dans ce cas.

| Cas | FP32 défaut (opt1 ou opt0) max abs / RMSE / hors garde | FP32 dense hint0 même .mnn opt1 max abs / RMSE / hors garde |
|---|---:|---:|
| TemporalFix B2 | 0,001309 / 3,362e-5 / 831 | 4,679e-6 / 4,877e-7 / 0 |
| SPAN B4 | 0,002130 / 4,328e-5 / 897 794 | 2,801e-6 / 1,277e-7 / 0 |
| RIFE 4.25 B4 | 0,008470 / 1,457e-4 / 103 743 | 2,003e-5 / 9,086e-7 / 0 |

Le hint Winograd est le facteur discriminant expérimental ; pas de prétention de temps ni de généralité sur toutes architectures. Garde identique à NCNN FP32, aucune baisse de seuil. Les trois modèles .mnn et leur opt0 sont dans `artifacts/mnn-image-source/` et `artifacts/mnn-image-opt0/` privés. Reçus `logs/*.mnn-source.cpu.json`, `*.mnn-opt0.cpu.json`, `*.mnn-dense.cpu.json`.

Préparation source reproductible, uniquement si un scratch dédié est autorisé :

```bash
scratch=$(mktemp -d /dev/shm/kirari-mnn-source.XXXXXX)
git -c protocol.version=2 clone --filter=blob:none --sparse --depth=1 --branch=3.6.2 \
  --single-branch https://github.com/alibaba/MNN.git "$scratch/src"
git -C "$scratch/src" sparse-checkout set cmake include express schema 3rd_party \
  tools/converter tools/audio tools/cpp source/core source/cv source/math source/geometry source/shape \
  source/utils source/backend/cpu source/backend/vulkan
bash "$p/build-mnn-source.sh" "$scratch" 512
# Après édition de liens et contrôle NX seulement, sur un modèle de sortie inédit :
bash "$p/replay.sh" source-mnn tfix "$scratch" "$p/artifacts/tfix.mnn" 0
# Même .mnn, convolution CPU dense pour la garde FP32 :
"$py" -B "$p/probe.py" mnn-cpp --runner "$scratch/mnn_cpu-hint" --winograd-level 0 \
  "$p/artifacts/tfix.f32.onnx" "$p/artifacts/mnn-image-source/tfix.mnn" --fixture temporalfix-b2
```

Le backend MNN Vulkan sélectionné par défaut est Image ; les sources upstream incluent aussi le backend Buffer via `-DMNN_VULKAN_IMAGE=OFF`. Ce second build a réellement abouti en 60 étapes incrémentales, code 0, tous binaires PT_GNU_STACK RW, scratch 137 220 096 octets (~131 Mio). Le nouveau convertisseur Buffer et les trois modèles relevés FP32 avec hint dense0 ont été réellement rejoués sur CPU : mêmes max abs/RMSE que le build Image, zéro dépassement. Les versions, options et SHA sont dans `logs/mnn-source-buffer-build-attestation.log` et les sorties dans `logs/*.mnn-buffer-dense.cpu.json`. Les binaires upstream Image et Buffer attestés sont sauvegardés respectivement dans `attested-image/` et `attested-buffer/` du scratch ; le build Buffer actuel est la version instrumentée décrite ci-dessous.

Le contrat public `MNNVulkanContext` autorise les handles Vulkan existants via BackendConfig::sharedContext et `Tensor::getDeviceInfo(..., MNN_FORWARD_VULKAN)` expose dans le backend Buffer une structure `MNNVulkanTensorContent` avec VkBuffer/size/offset/realType. La sonde `mnn_vulkan_abi_probe.cpp` compile C++23 avec les en-têtes Vulkan vendored (pas d'installation) ; le symbole `MNN::Tensor::getDeviceInfo(void*, int) const` est exporté de la libMNN Buffer. Source versionnée : `include/MNN/MNNSharedContext.h`, `source/backend/vulkan/runtime/VulkanRuntime.cpp`, `source/backend/vulkan/buffer/backend/VulkanBackend.cpp`. À qualifier ensuite sur le même VkDevice, queue, packing et liveness du tampon, pas une promesse de zéro-copie.

```bash
# Après le build Image terminé, dans le même scratch :
cmake -S "$scratch/src" -B "$scratch/build" -DMNN_VULKAN_IMAGE:BOOL=OFF
bash "$p/build-mnn-source.sh" "$scratch" 512
/usr/bin/c++ -std=c++23 -Wall -Wextra -Werror -isystem "$scratch/src/include" \
  -isystem "$scratch/src/source/backend/vulkan" -fsyntax-only "$p/mnn_vulkan_abi_probe.cpp"
```

Important : le [Session.cpp MNN 3.6.2](https://github.com/alibaba/MNN/blob/3.6.2/source/core/Session.cpp) retourne uniquement les backends des pipelines principaux et crée un second backend CPU même pour Vulkan. Le [Pipeline.cpp](https://github.com/alibaba/MNN/blob/3.6.2/source/core/Pipeline.cpp) peut créer l'Execution de secours et appeler certaines commandes sans callback public. Le [WrapExecution.cpp](https://github.com/alibaba/MNN/blob/3.6.2/source/core/WrapExecution.cpp) peut même faire une copie inter-backends par un tampon intermédiaire CPU alors que le backend annoncé par l'Execution de copie est Vulkan. Le nom du backend global ne suffit donc pas.

### Qualification GPU MNN Buffer instrumenté (2026-11-30)

Le patch local `mnn-vulkan-dispatch-audit.patch` (SHA-256 `aef8a47e383bd9cf5881ea1fb10c0049bc64c5ac2d2f0d89dc21ac11a47fea46`) ajoute 69 lignes à deux fichiers du checkout MNN privé, sans toucher au lecteur ni aux modèles :

- Pipeline : avant chaque `Execution::onExecute` d'une session Vulkan, vérifier que le backend de cette commande vaut MNN_FORWARD_VULKAN=7, refuser toute copie bridge OpType_Copy, entrée non-constante ou sortie hors backend Vulkan, et copie implicite du cache d'entrée. La route callback non auditée est refusée. Les calculs CPU de préparation/constantes hors passage explicite ne sont pas attestés par cette instrumentation.
- Buffer : le champ public MNNVulkanTensorContent::realType n'est pas renseigné upstream 3.6.2 ; le patch l'atteste à partir du type et du choix interne mUseFP16, sans modifier les calculs. Le lanceur exige en plus le nombre d'octets aligné de getTensorSize et le backend réel des deux tenseurs.

Rebuild local de seulement 2 unités et 1 édition de liens. `libMNN.so` instrumenté SHA-256 `49c4a7d56ecdabf69c61c9a5156d8a5e752580dab15e917e23a3d4eba07f659a`; lanceur C++ `mnn_vulkan_audit` SHA-256 `0095cdf8d48d3d42090270b664f8e5955574665d62b31bb1801a830f5c43fd7d`; les deux PT_GNU_STACK RW. Le témoin CPU TFix dense reste vert et n'émet aucune trace Vulkan. Cinq tests unitaires, dont les faux reçus CPU/copies/audit incomplet, passent.

Qualifié réellement sous les deux verrous, RTX 4070 Ti (device 10114, vendor 0x10de, pilote Vulkan brut 2601615744). Le lanceur crée explicitement VkInstance/VkDevice/queue compute du dispositif attendu, transmet le MNNVulkanContext (owner conservé jusqu'après destruction session), demande Precision_High, pas de features FP16, tuning NONE et RECORD_BATCH. Un upload FP32 et un download FP32 externes, un passage, **aucun chrono**.

| Bloc | Commandes effectives backend Vulkan | Max abs vs ORT FP32 | RMSE | Hors garde | Taille VkBuffer entrée / sortie |
|---|---:|---:|---:|---:|---:|
| TemporalFix B2 | 31 | 4,470e-6 | 4,850e-7 | 0 | 13 478 400 / 359 040 |
| SPAN B4 | 10 | 2,742e-6 | 1,241e-7 | 0 | 132 710 400 / 132 710 400 |
| RIFE 4.25 B4 | 47 | 2,193e-5 | 9,362e-7 | 0 | 27 525 120 / 12 779 520 |

Les trois passages ont zéro commande CPU, zéro commande bridge, zéro entrée constante hôte au dispatch, zéro copie implicite d'entrée. Les six tenseurs endpoints exposent des VkBuffer FP32 en NCHW (CAFFE), offsets attestés (TFix sortie offset 391 680, les autres 0) et les SHA d'entrées/oracles sont égaux au manifeste commun. Les logs bruts `logs/*.mnn-vulkan.audit.stderr` contiennent chaque commande et la clôture de pipeline ; les résultats sont dans `logs/*.mnn-vulkan.audit.json`. La preuve porte sur le dispatch MNN instrumenté et les buffers observés, pas sur une trace matérielle indépendante SPIR-V/DRAM ; les transferts de poids et copies internes purement GPU ne sont pas comptés.

Rejouer uniquement après réservation GPU :

```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json \
  bash "$p/replay.sh" qualify-mnn-vulkan tfix "$scratch" 0 0x10de 'NVIDIA GeForce RTX 4070 Ti'
# autres cas : rife, span. SHA de lib auditée vérifié ; deux verrous pris par le wrapper.
```

Pour reproduire la construction du lanceur sur le build Buffer propre :

```bash
git -C "$scratch/src" apply --check "$(realpath "$p/mnn-vulkan-dispatch-audit.patch")"
git -C "$scratch/src" apply "$(realpath "$p/mnn-vulkan-dispatch-audit.patch")"
cmake --build "$scratch/build" --target MNN --parallel 1
/usr/bin/c++ -std=c++23 -O2 -Wall -Wextra -Werror -isystem "$scratch/src/include" \
  -isystem "$scratch/src/source/backend/vulkan" "$p/mnn_vulkan.cpp" \
  -L"$scratch/build" -Wl,-rpath,"$scratch/build" -Wl,--warn-execstack,--error-execstack \
  -lMNN -ldl -o "$scratch/mnn_vulkan_audit"
```

Le GPU a été rendu libre après les trois cas. Le partage d'un tampon Kirari réel, les sémaphores, la chaîne vidéo entière, les variantes FP16/MNN, les GPU non NVIDIA et les performances restent à qualifier ; aucun classement ni recommandation de production à ce stade.

État disque final : ~37 Mio persistants dans ce dossier (artefacts/roue privée NCNN ignorés), ~30 Mio dans le scratch /tmp NCNN, ~143 Mio dans le tmpfs séparé MNN. Aucune installation système.

Références et limites détaillées : `research_notes/Outils de portage CUDA/graphes_ncnn_mnn.md` ; outillage de migration source dans `migration.md`.
