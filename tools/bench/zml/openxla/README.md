# Convolution SPAN c1 en accumulation FP16 sur Ada

Cette expérience porte sur la première convolution du bloc 1 de SPAN Balanced, avec l'entrée NHWC 1 × 540 × 960 × 64 et les poids réels 64 × 3 × 3 × 64. La sonde indépendante cuDNN 9.28.1 a mesuré 0,372 ms avec une accumulation FP16 et un calcul du biais/ReLU en FP32. Le temps et la qualité du greffon expérimental restent à mesurer.

## Portée du patch

Le frontal Zig SDK de ZML émet `stablehlo.convolution`, une diffusion du biais, une addition et un maximum. Le script `comparer.py` vérifie le SHA-256 de la source originale, qui inclut les poids, et ajoute l'attribut informatif `mhlo.frontend_attributes = {kirari_span_c1_accumulator = "fp16_ada_v1"}` à cette convolution unique. Il transmet les mêmes octets aux deux compilateurs. OpenXLA transporte les attributs des instructions lors de leur clonage dans les fusions, et son empreinte de calcul inclut les attributs de frontal. [Clonage OpenXLA](https://github.com/openxla/xla/blob/fc31477d352ed8edc223648524382f9b10a7699b/xla/hlo/ir/hlo_instruction.cc#L3093-L3097) · [Formation de la fusion de convolution](https://github.com/openxla/xla/blob/fc31477d352ed8edc223648524382f9b10a7699b/xla/backends/gpu/transforms/conv_fusion_rewriter.cc#L247-L261)

Le candidat requiert ce marqueur et le define de compilation `KIRARI_SPAN_C1_HALF_ACCUMULATOR`. Le sélecteur vérifie également SM 8.9, la géométrie des tenseurs, la continuité des canaux en mémoire, la précision par défaut, le groupe unique, le filtre 3 × 3, les bords, le pas et la dilatation. Il vérifie que la fusion résultante applique une addition d'un vecteur de 64 biais puis un maximum avec zéro. Si une transformation fait disparaître le marqueur ou l'un des motifs vérifiés, le compilateur suit son chemin standard. Le banc exige le dump HALF du candidat et signale tout repli.

Le patch change le type de calcul du seul nœud `CONV_FPROP` admis. OpenXLA continue à produire les additions et ReLU en FLOAT et les valeurs virtuelles du HLO en HALF. Le graphe admis demande les heuristiques B puis A à cuDNN. Tous les autres graphes conservent A. Le rang de plan est choisi par OpenXLA/cuDNN. Le banc fixe `xla_gpu_cudnn_gemm_max_plans=32` pour les deux greffons, car le plafond par défaut est cinq dans cette révision. La source et le patch ne contiennent ni appel explicite à un noyau de Kirari ni identifiant de moteur cuDNN imposé. [Transformation cuDNN](https://github.com/openxla/xla/blob/fc31477d352ed8edc223648524382f9b10a7699b/xla/backends/gpu/transforms/cudnn_fusion_compiler.cc#L1275-L1341) · [Énumération des plans](https://github.com/openxla/xla/blob/fc31477d352ed8edc223648524382f9b10a7699b/xla/stream_executor/cuda/cuda_dnn.cc#L7018-L7043)

## Construire les deux compilateurs

Utiliser un checkout propre et dédié de `openxla/xla` au commit `fc31477d352ed8edc223648524382f9b10a7699b`. Il correspond au code public référencé par le SDK ZML `f430c3530fbc6d99f734b641eb8f3fd699868843`. Le greffon livré par ZML est l'archive `202611201220.397.1.2b5a0ee63c3b`, SHA-256 `6e9bba8bb5cc654001eb57755801393d17c0ae26b8ed9463b51f989bb88e02e6`, publiée depuis la filière `xla-private`. La recette historique publique de ZML épingle CUDA à `7694682485c8a7b6415788ac7a1a072f8fffe47c`. Les binaires construits ici constituent un comparatif OpenXLA public. [Révision source du SDK](https://github.com/zml/zml/blob/f430c3530fbc6d99f734b641eb8f3fd699868843/third_party/xla/repo.bzl#L6-L9) · [Archive CUDA](https://github.com/zml/zml/blob/f430c3530fbc6d99f734b641eb8f3fd699868843/platforms/cuda/cuda.bzl#L230-L237) · [Révisions de la recette publique](https://github.com/zml/pjrt-artifacts/blob/master/openxla/commits.env)

La cible Linux x86-64 `//xla/pjrt/c:pjrt_c_api_gpu_plugin.so` exporte `GetPjrtApi` avec PJRT C 0.118. Le checkout demande Bazel 8.8.2 et épingle ses dépendances LLVM, MLIR, StableHLO, Triton, StreamExecutor et cuDNN Frontend 1.26.0. Son profil CUDA 13 sélectionne CUDA 13.4.1, cuDNN 9.12.0, NCCL 2.30.7 et NVSHMEM 3.3.20 par défaut. Pour reproduire la sonde, préparer sur l'hôte de compilation un SDK CUDA 13.5.0 et un SDK cuDNN 9.28.1 complets (en-têtes et bibliothèques, liens de développement), puis fournir `LOCAL_CUDA_PATH` et `LOCAL_CUDNN_PATH`. La table de versions de `rules_ml_toolchain` à `9ff8598c6dfa182f4fd49f9af761c67bc2e50abd` ne publie pas les deux manifestes correspondants. Conserver les mêmes versions et les mêmes dépendances d'exécution résolues dans les deux bras. Le lot runtime ZML, qui utilise NVSHMEM 3.8.0, est destiné à l'exécution. [Profil officiel de construction](https://github.com/openxla/xla/blob/fc31477d352ed8edc223648524382f9b10a7699b/tensorflow.bazelrc#L739-L760) · [SDK CUDA et cuDNN locaux](https://github.com/google-ml-infra/rules_ml_toolchain/blob/9ff8598c6dfa182f4fd49f9af761c67bc2e50abd/gpu/cuda/cuda_redist_init_repositories.bzl#L59-L96)

Le poste de mesure disposait de 64 Gio libres sur le SSD de travail, de 3,3 Gio sur la racine et de 144 Mio dans /tmp lors de l'audit. Le cache de 4,9 Gio sert au frontal. Les objets PJRT CUDA, LLVM complets et cuDNN nécessaires à l'édition de liens y sont absents. Une construction distante sur Linux x86-64 peut cibler SM 8.9 sans carte NVIDIA et réutiliser le même cache entre les compilations. Le précédent de CI ZML alloue 350 Gio au cache disque. Le pic nécessaire sur une cible Ada seule reste inconnu. [Construction sans GPU](https://openxla.org/xla/build_from_source#gpu_support) · [Disque provisionné en CI](https://github.com/zml/pjrt-artifacts/blob/master/.github/workflows/_build.yaml#L154-L164)

Depuis le checkout Kirari, définir `XLA_SRC` (checkout OpenXLA dédié), `BAZEL` (chemin absolu vers Bazel 8.8.2), `BUILD_ROOT` (cache Bazel), `ARTIFACTS` (répertoire de destination neuf) et les deux chemins de SDK. Exécuter sur l'hôte de construction. Le répertoire partagé de dépendances du SDK ZML doit rester en lecture seule.

```bash
set -eu
PATCH="$PWD/tools/bench/zml/openxla/span-c1-ada.patch"
cd "$XLA_SRC"
test "$(git rev-parse HEAD)" = fc31477d352ed8edc223648524382f9b10a7699b
git apply --check --verbose "$PATCH"
git apply "$PATCH"
mkdir "$ARTIFACTS"
export LOCAL_CUDA_PATH LOCAL_CUDNN_PATH
options=(build --config=pjrt_x86_cuda13_release
  --repo_env=HERMETIC_CUDA_COMPUTE_CAPABILITIES=sm_89
  --repo_env=HERMETIC_CUDA_VERSION=13.5.0 --repo_env=LOCAL_CUDA_PATH
  --repo_env=HERMETIC_CUDNN_VERSION=9.28.1 --repo_env=LOCAL_CUDNN_PATH)
target=//xla/pjrt/c:pjrt_c_api_gpu_plugin.so
"$BAZEL" --output_user_root="$BUILD_ROOT" "${options[@]}" "$target"
cp -L bazel-bin/xla/pjrt/c/pjrt_c_api_gpu_plugin.so "$ARTIFACTS/temoin.so"
"$BAZEL" --output_user_root="$BUILD_ROOT" "${options[@]}" \
  '--per_file_copt=.*cudnn_fusion_compiler[.]cc@-DKIRARI_SPAN_C1_HALF_ACCUMULATOR=1' "$target"
cp -L bazel-bin/xla/pjrt/c/pjrt_c_api_gpu_plugin.so "$ARTIFACTS/candidat.so"
sha256sum "$ARTIFACTS/temoin.so" "$ARTIFACTS/candidat.so" "$PATCH"
```

Le témoin utilise la même révision patchée avec le define absent. Archiver les versions des outils et des SDK, la ligne Bazel effective, les deux SHA et les dépendances résolues des deux `.so`. Les deux bibliothèques se transfèrent seules sur l'hôte du banc si toutes leurs dépendances y sont déjà disponibles. La compatibilité ABI et le transport GPU du lecteur demandent une qualification séparée.

## Mesurer sur Ada

Utiliser `span_layer` avec ses runfiles et le mode `measure --direct`. Renseigner `RUNTIME_CUDA` avec le répertoire disposant des sous-dossiers `lib`, `bin` (ptxas) et `nvvm` du lot CUDA 13.5.0, dont cuDNN 9.28.1. Depuis le checkout Kirari, le banc accepte la source de l'expérience `couche-span-carre4` (SHA-256 `c87b1bef85b45a1cad727166aea09bfa765aa007d590129fe265def762e4e194`). On peut la régénérer avec le même frontal et les poids Balanced du banc via `span_layer emit POIDS DOSSIER --direct`.

```bash
python tools/bench/zml/openxla/comparer.py \
  --source build/zml/mesures/couche-span-carre4/direct.mlir \
  --banc "$SPAN_LAYER" --runtime "$RUNTIME_CUDA" \
  --temoin "$ARTIFACTS/temoin.so" --candidat "$ARTIFACTS/candidat.so" \
  --sortie "$DOSSIER_NEUF" --passes 80 --chauffe 15
```

Le programme utilise la file centrale du banc, une entrée déterministe (graine 0x5350414e), quatre processus dans l'ordre témoin, candidat, candidat, témoin et des répertoires frais. Le rapport enregistre les empreintes des programmes et des greffons, les séries de médianes et p95 et les erreurs sur les sorties. Il exige une seule fusion cuDNN dans l'exécutable PJRT et vérifie dans les graphes JSON la chaîne `CONV_FPROP → ADD → RELU_FWD`, ses calculs FLOAT ou HALF selon le bras et les tenseurs HALF. Une compilation ou un contrôle en échec laisse son diagnostic, son journal et ses dumps.

Ces contrôles établissent les types demandés au compilateur. Pour établir les instructions du noyau retenu, profiler un lancement distinct du mode `measure --direct` avec les mêmes arguments et variables de son passage, puis inspecter dans Nsight Compute le SASS du noyau de convolution lancé après le préchauffage (`HMMA.16816.F16` ou `HMMA.16816.F32`). La mesure du lecteur complet, les erreurs par image et la portabilité des autres réseaux restent des étapes ultérieures. Aucun résultat de ce patch n'est disponible.
