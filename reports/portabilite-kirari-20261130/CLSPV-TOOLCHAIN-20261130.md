# clspv Vulkan pour AdaptiveCpp — dépendances épinglées, prévol CPU

**Mise à jour après le débrief :** le blocage de l'outillage a été contourné sans reconstruire LLVM grâce au compilateur clspv Linux public de Compiler Explorer (24 novembre, LLVM24). AdaptiveCpp a été réellement construit et installé dans le chantier privé ; le noyau original traduit par SYCLomatic s'exécute sous Vulkan et passe les trois oracles bit à bit. Le rapport suivant documente la provenance, la correction du contrôle de capacités, le shader extrait et l'ABBA : [SYCLomatic → AdaptiveCpp → Vulkan](../../research_notes/Automatisation%20du%20portage%20Kirari/translation-probe/README-adaptive-vulkan.md). Le prévol ci-dessous reste la preuve de l'échec du binôme exact clspv/SDK23, pas du nouveau binôme fonctionnel.

## Résultat

**libclc Vulkan 32 et 64 bits construits ; clspv exact non construit.** Le SDK privé LLVM/Clang 23.1.6 existant convient au premier sous-projet, mais n'implémente pas une API de bibliothèque LLVM exigée par le commit exact de clspv. Aucune exécution GPU, aucun changement système, aucun LLVM intégral compilé, aucune modification de sources amont.

Le [workflow AdaptiveCpp Vulkan épinglé](https://github.com/AdaptiveCpp/AdaptiveCpp/blob/3ea7c6d3166a9a7bc6fd622e048fddfe1d82fa44/.github/workflows/macos-vulkan.yml) fixe clspv à `7d2f6f83443583d3572e2508e523b66a02816259` dans le checkout local. Les clones superficiels ont été vérifiés avec Git, selon le [deps.json exact clspv](https://github.com/google/clspv/blob/7d2f6f83443583d3572e2508e523b66a02816259/deps.json) :

| Source | Commit exact |
|---|---|
| clspv | `7d2f6f83443583d3572e2508e523b66a02816259` |
| llvm/libclc | `f016606b2b3d3146c526f874fa144a0de6152f61` |
| SPIRV-Headers | `b824a462d4256d720bebb40e78b9eb8f78bbb305` |
| SPIRV-Tools | `fb7471844504abb16b732dc4fc0837119a32ec24` |

## libclc : preuve de construction réelle

Racine `build/chantier-nvidia/portable-toolchains-v1/`. Source LLVM sparse exacte, SDK `llvm23`, compilation standalone supportée par `libclc/CMakeLists.txt` ; deux configurations séparées. Le [cache libclc Vulkan d'origine](https://github.com/llvm/llvm-project/blob/f016606b2b3d3146c526f874fa144a0de6152f61/libclc/cmake/caches/spirv-vulkan.cmake) désigne les deux triples. `clang`, `llvm-link` et `opt` privés sont utilisés, pas le `libclc` système OpenCL SPV.

Commande déterminante pour chacun des deux triples `spirv32-unknown-vulkan`, `spirv64-unknown-vulkan` (`P` racine absolue ci-dessus, `B` dossier privé du triple) :

```bash
cmake -S "$P/llvm-libclc-f016606-v1/libclc" -B "$B" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER="$P/llvm23/bin/clang" \
  -DCMAKE_CXX_COMPILER="$P/llvm23/bin/clang++" -DCMAKE_CLC_COMPILER="$P/llvm23/bin/clang" \
  -DLLVM_DIR="$P/llvm23/lib/cmake/llvm" -DLLVM_DEFAULT_TARGET_TRIPLE="$TRIPLE" \
  -DLIBCLC_USE_SPIRV_BACKEND=ON -DLLVM_INCLUDE_TESTS=OFF
ninja -C "$B" -j2 libclc
```

Les deux constructions ont terminé **291/291**. `llvm-dis` a lu chaque `.bc` et confirmé le triple Vulkan exact, layout 32/64 distinct, source_filename `llvm-link`. Les entrées attendues par `CLSPV_EXTERNAL_LIBCLC_DIR` sont exposées dans `libclc-vulkan-f016606-v1/baked/` (liens vers ces sorties).

| Fichier | SHA-256 |
|---|---|
| `spirv32-unknown-vulkan/libclc.bc` | `5dd8d8abf2aebcdfdc2043de7443e1cbfb1c8029543cca7eee3de6c2712ae9e3` |
| `spirv64-unknown-vulkan/libclc.bc` | `4277c81f05c58b2c742b0535cac34904d90a547a1e9058d4410a2ef0f37aeb67` |

Les journaux `build32.log` / `build64.log` restent dans `libclc-vulkan-f016606-v1`.

## clspv exact : frontière de compatibilité

Le [CMake clspv épinglé](https://github.com/google/clspv/blob/7d2f6f83443583d3572e2508e523b66a02816259/CMakeLists.txt) offre `EXTERNAL_LLVM`. Le projet a été configuré avec `EXTERNAL_LLVM=ON`, `CLSPV_LLVM_{SOURCE,BINARY}_DIR=llvm23`, `CLSPV_CLANG_SOURCE_DIR` comme vue privée des en-têtes SDK installés, `CLSPV_EXTERNAL_LIBCLC_DIR` ci-dessus, et les deux sources SPIR-V exactes, tests/spirv-dis/install désactivés pour ne construire que cible `clspv` (89 étapes). La configuration brute refuse `intrinsics_gen` demandé inconditionnellement par clspv-opt : un adaptateur CMake privé ne définit cette cible déjà satisfaite que si `Intrinsics.h`, `IntrinsicEnums.inc`, `IntrinsicImpl.inc` existent réellement dans le SDK. Aucune source C++ modifiée, clspv-opt n'est pas construit. Configuration verte après cet adaptateur. L'incident initial ccache lecture seule a été corrigé par `CCACHE_DISABLE=1`, sans changer le code ni les flags de compilateur.

Puis Ninja Release, deux jobs, nice10, CPU uniquement, s'arrête sur le premier **vrai** défaut :

```text
lib/Compiler.cpp:38:10: fatal error: 'llvm/Support/LibraryOptionsContext.h' file not found
```

Ce header est réellement absent de `llvm23/include/llvm/Support/`, tandis que `git ls-tree` confirme son existence au commit LLVM f016606b (`ab6507ebdae5c08c7351c0ccfa4d974fd54ce851`). Le [Compiler.cpp clspv exact](https://github.com/google/clspv/blob/7d2f6f83443583d3572e2508e523b66a02816259/lib/Compiler.cpp) utilise la classe `llvm::cl::LibraryOptionsContext` aux lignes 160 et 938 ; ce n'est pas une simple recherche de chemin ni un header optionnel. Pas de symbole dynamique correspondant trouvé dans le SDK libLLVM. Le numéro majeur « 23 » ne garantit donc pas l'équivalence de snapshot API. Copier un header ou neutraliser la fonctionnalité ne fournirait pas une construction attestée ; pas de reroll, pas de fausse binaire.

Reçus : `clspv-external-llvm23-v1/config.log` (refus initial), `config-sdk-adapter.log` (configuration verte, SHA `89a6dd49ca28420633d33c157bb33421739c59e666aab71fe96f053ce362b854`), `build-sdk.log` (ccache), `build-sdk-no-ccache.log` (API rouge, SHA `f250cdff4d19697475e6cb06f9e85cd94964ba697b1eb8386e983deb18fd7cb9`). Scratch : libclc 58 Mio, clspv+SPIRV source 58 Mio, build externe 63 Mio ; total ~179 Mio, réserve disque >2 Gio.

## Suite honnête

La voie AdaptiveCpp Vulkan exacte exige encore soit un SDK binaire issu du commit LLVM attendu (ou autre commit attesté qui possède et définit cette API), soit un build complet LLVM/Clang privé de ce commit, non autorisé ici vu le budget. Un clspv plus ancien compatible SDK23 pourrait fonctionner mais changerait le commit épinglé par AdaptiveCpp, et devrait subir une qualification de version indépendante. Les deux bibliothèques libclc Vulkan ont été réellement construites et restent réutilisables comme preuve de la frontière, mais aucun kernel n'a été traduit ni exécuté par clspv. Ne pas annoncer le runtime Vulkan AdaptiveCpp installé à ce stade.
