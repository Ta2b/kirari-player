# Qualification matérielle de la release `b4549681`

> État constaté à 21:46 le 29/11 : CI courante `46304914429` terminée verte, y compris Windows CUDA/TensorRT. Son fichier `build/chantier-nvidia/qualification-b4549681-linux-sm89/ci-46304914429/ci-verdict.json` indique `complete=false`, `toutes_parties=true`, `allow_arch_red=false`, ref main et SHA exact. Cette campagne ne remplit donc pas la porte complète finale. Le CTest matériel local de ce SHA a terminé avec 16 cas, 13 réussis, 2 sauts et 1 échec SPAN FP8 de dérivation (`hardware-report-linux-failed.json`, contrôle exit1). Correctif de séparation corpus test-only préparé et revu dans `reports/span-fp8-qualification-corpora-20261129/`, non encore qualifié matériellement. La porte qualité produit n'a pas été relâchée ; SPAN FP8 n'est pas promu en lecture stable. Les autres instructions ci-dessous restent le protocole à exécuter sur la révision finale exacte ; ne pas réutiliser ce rapport d'échec ni le témoin CI courant comme preuve de sa qualification.

## Décision de release, état des portes au 29/11

| Porte | Évidence actuelle | Reste à prouver |
|---|---|---|
| Surface stable | Source b454 : deux moteurs, quatre modèles, NVOF débranché ; branches de recherche présentes à distance. | Ne pas réintroduire les voies expérimentales dans la release par défaut. |
| Témoin et performance | Mesures Ada/Release et oracles de chaque famille dans le bilan ; garde GMFSS b454 publiée. | Arbitrer les candidats isolés RIFE et GridNet selon leur bénéfice mesuré avec consommateur ; aucun gain hypothétique n'est déjà acquis. |
| Cache et orchestration | Imports signés de fixtures, refus et repli prouvés sur des commits antérieurs ; parcours SDR/HDR, seek, export et feedback Wayland locaux. | Attester binaire/module/configuration identiques lorsque les preuves sont reprises, et rejouer le parcours final, les recettes de cache et les contrôles matériels manquants. |
| Tests Linux | 2 644 ordinaires réussis/7 sauts ; 13 matériels réussis/2 sauts/1 échec sur b454 exact. | Correction de corpus FP8 en tests stricts puis nouveau rapport matériel complet sur le SHA final. |
| CI | Courante verte sur main exact, Windows CUDA compris. | `complete=true`, toutes parties, sans dérogation, sur la révision effectivement retenue. |
| Portabilité | RTX 4070 Ti Linux CUDA 13.5.37 qualifiée partiellement ; compilation Windows seulement. | CUDA épinglée 13.4.3, Windows réel et RTX 30/50 ; rapports matériels, installation, cache, qualité et présentation. |
| Distribution | Scripts et contrats signés de fixture attestés historiquement ; archive b454 locale fonctionnelle. | Paquets exacts installés sur les postes ciblés, inventaire des fichiers/runtime et droits de redistribution vérifiés. Bundle préconstruit facultatif : uniquement s'il est effectivement qualifié/signé pour ce SHA et autorisé à la publication. |

La revue additionnelle `reports/nvidia-trtexec-distribution-20261129.md` a identifié une incertitude concrète : le constructeur binaire vendor actuellement incorporé n'est pas explicitement listé dans les droits de distribution consultés. Un paquet Debian NVIDIA officiel de 805 470 octets contient `trtexec` avec notice Apache-2.0, mais son SHA/BuildID diffèrent du constructeur actuel. Ne pas considérer ce constat comme une autorisation de distribution des archives actuelles ; décision propriétaire et qualification d'une acquisition directe ou d'un constructeur OSS nécessaires si aucun droit spécifique n'est établi. Aucune publication réalisée.

L'objectif complet demeure ouvert. Le correctif de test ne change ni les seuils ni les binaires de production ; si un nouveau SHA est retenu, vérifier explicitement leurs empreintes avant d'attribuer les mesures du même binaire à ce SHA. La qualification externe n'est pas déduite d'un rapport local.

Branches vérifiées sur le dépôt distant (`git ls-remote --heads`, et non les références locales potentiellement anciennes) : `main` b4549681, `codex/dev-coreml` et `codex/dev-cuda-direct` 17b30e45, `codex/dev-gmfss-rife-hybrid` 4b7e15a6, `codex/dev-hip` 4e5d4ede, `codex/dev-nvof` 23552049, `codex/dev-slang` a9e2f4c2, `codex/dev-triton` 7abb8263, `codex/dev-zml` 204915a3. Le chantier Slang reste en pause dans ce fil ; aucune de ces branches n'est modifiée ici.

Plan de reprise du 29 novembre 2026, **aucun nouveau test exécuté**. Candidat exact `b45496813fe46acb601be7328447351bfed639d0`, branche/worktree propre au moment de l'audit. Les mesures existantes Ada/Linux sont des preuves locales, pas une certification Windows ou multi-SM. Ne pas lancer de nouvelle CI, publier de paquet ni créer de tag dans cette qualification.

## 1. Portes et versions

- **P0 :** la CI 46304914429 doit livrer un verdict vert sur ce SHA ; pour une version finale, le témoin `ci-verdict` doit en outre indiquer `complete=true`, `toutes_parties=true`, `allow_arch_red=false`, `ref=refs/heads/main`. Un succès sur branche n'est pas ce témoin. Le job Windows CUDA compile le backend livré sans CUTLASS, puis le projet avec CUTLASS ; un timeout de la deuxième étape ne qualifie pas celle-ci. Aucun de ces runners n'exécute les tests NVIDIA réels.
- **P0 :** rapports matériels Linux et Windows au SHA exact, zéro échec, plafond actuel de 20 sauts par OS (`tools/release/hardware-skip-ceiling.txt`). Un saut n'est jamais une preuve de la route concernée. Référence : `docs/signature-des-releases.md:13–31`, `.github/workflows/release-guard.yml:89–133`.
- **P1 :** parité Linux/Windows sur le même PC et qualification des autres classes CUDA annoncées. Ne pas assimiler SM89 Linux à SM86/SM120 ou au pilote Windows. GMFSS seul reste non temps réel à 1080p×2 sur Ada ; le nouveau garde d'anticipation réduit les pertes, pas une promesse de 47,952 i/s.
- Versions exactes de `tools/release/versions.env` au candidat : redist **CUDA 13.4.3**, série 13.4 ; **TensorRT Enterprise 11.3.0.99** (Linux roue et en-têtes au commit `98adec82349b3ae22aa3f753d733b9a1a84d497d`, Windows archive CUDA 13.4, sommes épinglées). Les scripts `tools/deps/linux-tensorrt.sh --trtexec <nouveau-dossier>` et `tools/deps/windows-tensorrt.ps1 <nouveau-dossier>` vérifient les empreintes ; ils exigent une acceptation des licences et peuvent télécharger/extracter plusieurs Gio, donc à exécuter séparément, uniquement sur un poste disposant du stockage et des autorisations.

## 2. Commandes de qualification (à exécuter par poste)

Préparer un checkout **propre** du SHA ci-dessus, le préfixe de dépendances, les modèles livrés (`tools/release/fetch-models.sh` selon ses conditions), les SPAN AnimeJaNai et un corpus identique. Utiliser un dossier de preuves hors du checkout, par exemple `preuves/b4549681/<os>-<sm>-<gpu>/`. Les chemins ci-dessous sont des paramètres à remplacer par les chemins existants. Conserver les codes de sortie ; si la configuration, la construction ou CTest échoue, arrêter et archiver le diagnostic, sans fabriquer un rapport vert.

Linux Bash (Ada de référence ; pour les autres classes ajuster `SM` à 86 ou 120) :

```sh
set -euo pipefail
sha=b45496813fe46acb601be7328447351bfed639d0
test "$(git rev-parse HEAD)" = "$sha"
test -z "$(git status --porcelain)"
out=/chemin/preuves/b4549681/linux-sm89
mkdir -p "$out"
export KIRARI_DEPS_PREFIX=/chemin/deps
export CUDACXX=/chemin/sdk134/cuda/bin/nvcc
export CUDAToolkit_ROOT=/chemin/sdk134/cuda
export KIRARI_TENSORRT_ROOT=/chemin/sdk134/tensorrt
SM=89
"$CUDACXX" --version | tee "$out/nvcc.txt"
nvidia-smi -q > "$out/gpu.txt"
"$KIRARI_TENSORRT_ROOT/bin/trtexec" --help > "$out/trtexec.txt" 2>&1
cmake --preset linux-prefix-cuda -DCMAKE_BUILD_TYPE=Release \
  -DKIRARI_CUDA_ARCHITECTURES="${SM}-real" -DKIRARI_HARDWARE_TESTS=ON \
  -DKIRARI_DEV_BACKEND_PATHS=OFF -DKIRARI_TENSORRT_ROOT="$KIRARI_TENSORRT_ROOT" \
  -DCUDAToolkit_ROOT="$CUDAToolkit_ROOT" \
  -DKIRARI_MODELS_DIR=/chemin/models/rife \
  -DKIRARI_ANIMEJANAI_ONNX_DIR=/chemin/animejanai/onnx \
  -DKIRARI_TFIX_MODEL_DIR=/chemin/models/temporalfix \
  2>&1 | tee "$out/configure.log"
cmake --build --preset linux-prefix-cuda 2>&1 | tee "$out/build.log"
ctest --preset linux-prefix-cuda-hardware --output-junit "$out/hw.xml" \
  2>&1 | tee "$out/ctest.log"
python3 tools/release/hardware_report.py write --platform linux \
  --junit "$out/hw.xml" --out "$out/hardware-report-linux.json"
python3 tools/release/hardware_report.py check --sha "$sha" --platform linux \
  "$out/hardware-report-linux.json"
cp build/linux-prefix-cuda/CMakeCache.txt "$out/"
```

Le preset `linux-prefix-cuda` est Debug par défaut ; le paramètre explicite Release ci-dessus permet la qualification sur ce preset CTest. Pour Ampere/Blackwell relever les sauts spécifiques, ne pas masquer ceux dus à un modèle manquant. Pour la cadence et les mesures de distribution du paquet officiel, utiliser le binaire Release et le module réellement livré, en plus du rapport matériel.

Windows PowerShell développeur Visual Studio (vcpkg préinstallé ; exemple Ada, ajuster le SM) :

```powershell
$ErrorActionPreference = 'Stop'
$sha = 'b45496813fe46acb601be7328447351bfed639d0'
if ((git rev-parse HEAD) -ne $sha -or (git status --porcelain)) { throw 'Checkout différent ou sale' }
$out = 'C:/preuves/b4549681/windows-sm89'
New-Item -ItemType Directory -Force -Path $out | Out-Null
$env:VCPKG_ROOT = 'C:/vcpkg'
$env:CUDA_PATH = 'C:/chemin/sdk134/cuda'
$env:CUDACXX = 'C:/chemin/sdk134/cuda/bin/nvcc.exe'
$env:KIRARI_TENSORRT_ROOT = 'C:/chemin/sdk134/tensorrt/TensorRT-11.3.0.99'
$env:Path = "$env:CUDA_PATH/bin;$env:CUDA_PATH/bin/x64;$env:KIRARI_TENSORRT_ROOT/lib;$env:KIRARI_TENSORRT_ROOT/bin;$env:Path"
$sm = 89
& $env:CUDACXX --version | Tee-Object "$out/nvcc.txt"
if ($LASTEXITCODE) { throw 'nvcc' }
nvidia-smi -q | Out-File "$out/gpu.txt"
if ($LASTEXITCODE) { throw 'nvidia-smi' }
& "$env:KIRARI_TENSORRT_ROOT/bin/trtexec.exe" --help *> "$out/trtexec.txt"
if ($LASTEXITCODE) { throw 'trtexec' }
cmake --preset windows-rtx "-DKIRARI_CUDA_ARCHITECTURES=$sm-real" `
  -DKIRARI_DEV_BACKEND_PATHS=OFF -DKIRARI_WITH_SPAN_FP8=OFF `
  "-DKIRARI_TENSORRT_ROOT=$env:KIRARI_TENSORRT_ROOT" `
  -DKIRARI_MODELS_DIR=C:/chemin/models/rife `
  -DKIRARI_ANIMEJANAI_ONNX_DIR=C:/chemin/animejanai/onnx `
  -DKIRARI_TFIX_MODEL_DIR=C:/chemin/models/temporalfix 2>&1 | Tee-Object "$out/configure.log"
if ($LASTEXITCODE) { throw 'configuration' }
cmake --build --preset windows-rtx 2>&1 | Tee-Object "$out/build.log"
if ($LASTEXITCODE) { throw 'construction' }
ctest --preset windows-rtx --output-junit "$out/hw.xml" 2>&1 | Tee-Object "$out/ctest.log"
if ($LASTEXITCODE) { throw 'CTest, conserver le JUnit' }
python tools/release/hardware_report.py write --platform windows --junit "$out/hw.xml" --out "$out/hardware-report-windows.json"
if ($LASTEXITCODE) { throw 'rapport' }
python tools/release/hardware_report.py check --sha $sha --platform windows "$out/hardware-report-windows.json"
if ($LASTEXITCODE) { throw 'garde' }
Copy-Item build/windows-rtx/CMakeCache.txt "$out/"
```

Windows référence : `windows-rtx` enregistre **tous** les tests et refuse les sauts matériels (`KIRARI_HARDWARE_TESTS_STRICT=ON`) ; `windows-rtx-hardware` seul ne remplit pas la porte. `KIRARI_WITH_SPAN_FP8=OFF` reproduit le backend Windows livré ; si des tests matériels dédiés exigent le chemin CUTLASS, conserver le refus et exécuter une seconde configuration ON séparée, sans appeler cette variante le paquet livré ni confondre les preuves. Ne pas écraser les artefacts OFF.

## 3. Matrice matérielle et tests produit

| Classe | Voie à attester |
|---|---|
| RTX 40 Ada SM89, Linux et Windows | Témoin actuel : SPAN TensorRT et natif si construit, CUDA hybride, NVDEC/ring, TemporalFix, 4 modèles d'interpolation, Vulkan secours. FP8 CUTLASS uniquement si réellement disponible et non rejeté ; pas de promotion d'anciens poids refusés. |
| RTX 30 Ampere SM86 | TensorRT SPAN FP16, interpolation/TFix sur routes réellement supportées, Vulkan. Aucun forçage du SPAN natif/CUTLASS absent. |
| RTX 50 Blackwell SM120 | Voies réellement annoncées, SPAN natif si construit, parité avec TRT ; pas d'activation FP8 Ada (la garde du chemin actuel est SM89). |

Sur chaque cas, tracer runtime effectivement chargé (`cudaRuntimeGetVersion`, `cudaDriverGetVersion`, `getInferLibVersion`/`getInferLibBuildVersion`, `NV_TENSORRT_BUILD`), chemins et hashes, SM, pilote, UUID, plan Inspector, compile/link et ptxas. Un SDK installé ou `nvidia-smi` ne prouve pas le runtime utilisé. Aucune classe non mesurée n'est déclarée qualifiée.

1. **Cache/plan/installation** : matrice détaillée `reports/nvidia-lot5-portabilite-20261128.md:73–114`. Cas à froid construits, import signé de fixture sur cache vierge puis reprise cache chaud (constructeur absent/interdit), plan altéré, mauvaise signature, révocation, absence et vrai plan d'une autre classe/OS. Pour chaque cas isoler les répertoires ; vérifier refus spécifique, pas de plan nouveau non autorisé, repli réellement lancé. Linux : préparer et lancer le banc ci-dessous avec binaire et modèle de la campagne ; Windows reproduire ses cas (l'étape `prepare` du script n'est pas portée Windows).

   ```sh
   work=$(mktemp -d /chemin/preuves/b4549681/prebuilt-XXXXXX)
   python3 tools/bench/nvidia_prebuilt_e2e.py prepare --build build/linux-prefix-cuda --work "$work"
   python3 tools/bench/nvidia_prebuilt_e2e.py run --work "$work" \
     --video /chemin/clip.mkv --model /chemin/SPAN-fp16.onnx \
     --height 720 --seconds 3 --present wayland --require-feedback
   ```

2. **Reprise/qualité** : lecture et secours réelle Vulkan, NVDEC, ring/saturation, profil, seek dans les deux sens, coupe, entrée/fin et reprise après erreur ; exports FFV1 et PTS/couleur FFprobe à mêmes entrées, oracle FP32 indépendant ; contrôle NaN/Inf, aplats sombres, contours/scintillement, occlusions et dessins tenus, HDR/SDR, dimensions impaires. Garder les refus et seuils de `docs/banc-qualite.md`, `reports/nvidia-lot5-portabilite-20261128.md:116–146` et rapports propres aux modèles ; ne réduire aucun seuil. Tester GMFSS fixe et Instantané séparément, ne pas assimiler les gains du premier au second.
3. **Présentation/parité** : sur le PC double démarrage, même écran/Hz et corpus 1080p/1440p/4K (23,976 et 29,97 i/s), même configuration, trois tours de 120 s sur chaque OS (`tools/bench/banc.sh --a="" --b="" --extraits=extraits.tsv --sortie=parite-<os>-rtx --tours=3 --secondes=120`, puis `python3 -I tools/bench/parite.py parite-linux-rtx parite-windows-rtx`). Seuils `docs/parite-windows-linux.md` : p99 Windows ≤ Linux+5 %, aucune perte supplémentaire, médiane/rendu/acquisition ≤+10 %. Endurance 8 h sur chaque OS ; sur Windows HDR, changement d'écran, veille/reprise, TDR (`dxcap -forcetdr`) sur poste prévu pour cela, avec reprise autonome. Ne pas déclarer un TDR réel sur une machine de production non autorisée. Joindre PTS frais à retours Wayland ou Vulkan timing par identifiant de présentation (couverture ≥90 %, dates et fréquence réelles). `wait` confirme sans dater précisément, `open` ne confirme rien : cadence visible inconnue en l'absence d'autre preuve.

Archiver dans `preuves/b4549681/<os>-<sm>-<gpu>/` : SHA et état Git, commandes et codes retour, `hw.xml`, rapport `hardware_report`, cache/configuration et compile/link, modèle et binaires SHA256, logs et TSV, retours écran, Inspector, télémétrie, refus cache et qualité. Reporter une synthèse par classe et par OS ; ne pas inventer les champs manquants. Aucun upload/tag dans cette étape.

## 4. Ce qui est possible dès maintenant sur Ada, sans réinstallation

Constats de lecture seule : `/opt/cuda/bin/nvcc --version` donne **13.5.37**, pas 13.4 ; aucun autre dossier CUDA visible dans `/opt`, `/usr/local`, les racines usuelles du compte et le SDK local inspecté. SDK TensorRT 11.3 présent sous `/home/ta2b/ajp-sdk/tensorrt` ; téléchargement CUDA épinglé non constaté. Le preset `linux-prefix-cuda` et son preset CTest matériel existent dans `CMakePresets.json`. Il reste environ 1,5 Gio sur le disque et 558 Mio dans `/tmp` au relevé : pas de nouveau kit ou build massif supposé possible.

Un build Release réutilisable existe dans `/tmp/kirari-rife-verdict-v3.9Xrwaa/build`, SM89 CUDA 13.5, tests matériels enregistrés (`STRICT=OFF`). Lecture seule : tous les fichiers réguliers suivis sous `src`, `tests`, `cmake`, `CMakeLists.txt` de sa source instantanée ont été comparés au worktree exact sans divergence signalée ; les binaires `kirari` et backend TensorRT de `build/src/app` sont bit-identiques à ceux archivés sous `build/chantier-nvidia/release-stable-b4549681`. La source instantanée n'est pas un checkout Git et le statut de compilation de chaque cible doit être vérifié avant attestation. Aucun résultat CTest nouveau n'est connu.

Si le propriétaire autorise un vrai banc Ada, sans réinstaller CUDA ni recompiler et avec de l'espace pour les logs, exécuter le filtre matériel depuis ce build existant, puis produire un rapport dans le checkout Git exact (le script prend le SHA du checkout qui le contient) :

```sh
set -euo pipefail
cd /home/ta2b/.codex/worktrees/release-engine-cleanup/Ultimate-Anime-VideoPlayer
sha=b45496813fe46acb601be7328447351bfed639d0
test "$(git rev-parse HEAD)" = "$sha"
test -z "$(git status --porcelain)"
build=/tmp/kirari-rife-verdict-v3.9Xrwaa/build
out=/home/ta2b/Documents/Ultimate-Anime-VideoPlayer/build/chantier-nvidia/qualification-b4549681-linux-sm89
mkdir -p "$out"
ctest --test-dir "$build" -L 'nvidia|gpu|models' --output-on-failure \
  --output-junit "$out/hw.xml" 2>&1 | tee "$out/ctest.log"
python3 tools/release/hardware_report.py write --platform linux --junit "$out/hw.xml" --out "$out/hardware-report-linux.json"
python3 tools/release/hardware_report.py check --sha "$sha" --platform linux "$out/hardware-report-linux.json"
```

Cela peut combler **la partie mécanique Linux** de la garde si les tests et le rapport sont valides, avec la limite SDK 13.5 explicitement inscrite dans les preuves ; ne qualifie pas le paquet épinglé CUDA 13.4. Ne pas présenter ce rapport comme le résultat de Windows ou d'un autre SM. Si un test échoue ou est sauté, ou si un binaire est périmé, examiner le cas sans assouplir la garde ni signer une preuve non attribuable. Prochaine action pour le paquet exact : obtenir le kit 13.4 sur un support ayant assez d'espace et refaire la qualification, puis la parité réelle sur les autres postes. Aucun GPU, build, publication ou nouvelle CI déclenché pour cette note.
