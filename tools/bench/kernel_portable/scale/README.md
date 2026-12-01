# Compilation croisée du fragment matriciel de Kirari sur AMD

Le paquet officiel Ubuntu Noble `scale-1.7.2-amd64.deb` contient un pilote `targets/gfx1152/bin/nvcc` et `libredscale_gfx1152.bc`. La liste publique de modèles testés du site cite la cible voisine gfx1151. On a pu générer du code pour la cible exacte gfx1152 sur Linux x86_64. Le poste de compilation possède une RTX 4070 Ti. L’exécution et le débit sur le Ryzen AI 7 350 restent à mesurer. [Cartes publiées par Spectral Compute](https://docs.scale-lang.com/stable/) · [Directives de compilation](https://docs.scale-lang.com/1.7.2/manual/tutorials/how-to-use/)

| Source du calcul de matrice | Instructions statiques de calcul sur gfx1152 dans notre sonde | Instructions matricielles |
| --- | --- | ---: |
| `Frag<Acc::kF16>::mma` du `span_native16_kernels.cuh` de Kirari, même assembleur en ligne `m16n8k16` et mêmes contraintes de registres | 32 `v_pk_mul_f16`, 42 `v_pk_add_f16`, 20 `ds_swizzle_b32` | 0 `v_wmma` et 0 `v_mfma` |
| `nvcuda::wmma` m16n16k16, chargement row/col, D et C en demi-précision | 8 `v_pk_mul_f16`, 56 `v_pk_fma_f16`, 3 `v_pk_add_f16` et 10 `v_add_f16_e32` | 0 `v_wmma` et 0 `v_mfma` |

Ces chiffres sont tirés des `.s` produits à `-O3` par SCALE Clang 20.1.8 `26d58b221a4971e686da1fb259c4e39f748f8b90`. Le bloc d’assembleur d’origine se lit dans le worktree CUDA, `src/gpu/cuda/backend/span_native16_kernels.cuh:155`. Le SHA-256 du texte `asm` extrait est `e2ad9adcccdb74911d97a54fbbb9f396681a1797a6b435d28a15955e29a7c3e6`. La solution SCALE accepte cette instruction PTX et l’abaisse en opérations vectorielles empaquetées avec réarrangements. La sémantique des arrondis FP16 et le temps du filtre complet nécessitent une vérification sur le véritable GPU. Le calendrier du réseau fait aussi appel à `ldmatrix` et `cp.async`. SCALE documente `mma` et `ldmatrix`, sa liste de cette famille n’énumère pas `cp.async`. [Instructions PTX prises en charge](https://docs.scale-lang.com/stable/manual/compiler/inline-ptx/)

## Reproduction du code appareil

Les fichiers `.s`, journaux d’avertissements, détail du paquet et sources de l’extrait généré sont dans `build/zml/mesures/portabilite-c64/scale`. Le paquet utilisé fait 120 580 760 octets, SHA-256 `c48dd261501fd5bf8f1b85f67eb7b3954884a20350ef849ba13a445a1f2b1f73`. Extraction locale du compilateur et de ses en-têtes, 253 Mio. L’index consulté annonce pour SCALE 1.7.5 un `.deb` de 931 858 962 octets, 36 970 866 Kio une fois installé, avec une dépendance ROCm distribuée séparément de 2 826 586 276 octets compressés. L’essai qui suit utilise la 1.7.2. Les fonctions de l’API de la 1.7.5 restent à vérifier. [Dépôt public des paquets](https://pkgs.scale-lang.com/deb/dists/noble/main/binary-amd64/Packages.gz)

```sh
ulimit -c 0
p=build/zml/mesures/portabilite-c64/scale
src=tools/bench/kernel_portable/scale
W=/home/ta2b/.codex/worktrees/kirari-165hz/Ultimate-Anime-VideoPlayer
python3 "$src/extrait.py" "$W/src/gpu/cuda/backend/span_native16_kernels.cuh" "$p/frag16.cu"
compiler="$p/opt/scale/targets/gfx1152/bin/nvcc"
flags=(-arch=gfx1152 -O3 --gcc-install-dir=/usr/lib/gcc/x86_64-pc-linux-gnu/14.3.1
       -D__CUDACC_RTC__ -I"$p/opt/scale/include" -include redscale_impl/device.h
       -Xclang -mlink-builtin-bitcode -Xclang "$p/opt/scale/lib/libredscale_gfx1152.bc"
       --cuda-device-only -S)
python3 tools/bench/zml/serie.py "$compiler" "${flags[@]}" "$p/frag16.cu" -o "$p/frag16-gfx1152.s"
python3 tools/bench/zml/serie.py "$compiler" "${flags[@]}" "$src/wmma16.cu" -o "$p/wmma16-gfx1152.s"
```

La compilation appareil utilise le préambule et les définitions RTC fournis par SCALE. Cela évite d’importer des entêtes mathématiques de la distribution hôte Arch dans ce build partiel pour Ubuntu. Les deux sondes produisent des avertissements de redéclaration host/device dans leurs en-têtes communs. Les deux modules ont `.amdgcn_target "amdgcn-amd-amdhsa-scale-gfx1152"`. Les chiffres comptent les instructions du fragment et du petit noyau qui le charge. Ils n’établissent aucun débit du lecteur.

## ZLUDA et Apple

Dans la distribution ZLUDA Linux v6 officielle (SHA-256 `d9fd9893abaf3206c56d3eb25f0475c6327aa8de8e77f21be8a24f275556c3e1`), `ptxas` copie le fichier d’entrée dans le fichier de sortie. L’outil `zluda_precompile` initialise le pilote fourni par ZLUDA, crée un contexte de périphérique et soumet le fatbin à `cuModuleLoadData`. Sur ce poste NVIDIA, cette distribution n’offre donc aucune preuve indépendante de génération WMMA gfx1152. [Code `ptxas` v6](https://github.com/vosen/ZLUDA/blob/v6/ptxas/src/main.rs#L42) · [Code du précompilateur v6](https://github.com/vosen/ZLUDA/blob/v6/zluda_precompile/src/main.rs#L27)

Pour le Mac M4, mvcc documente la conversion de `mma.sync`, `ldmatrix` et `cp.async` en opérations `simdgroup_matrix` et demande Apple Silicon avec macOS 26. C’est une piste déclarée par son auteur, en attente d’un test de ce fragment sur le Mac. La chaîne CuMetal peut également consommer du CUDA/PTX et appelle les outils Apple pour produire la bibliothèque Metal. Le convertisseur Apple consomme du DXIL et `cuda-oxide` de NVIDIA émet du PTX depuis Rust. Le banc SCALE et le banc SYCL ci-dessus n’ont exécuté aucune de ces voies Apple. [mvcc](https://github.com/AlexPavAi/mvcc-cuda-to-mlx#tensor-cores) · [CuMetal](https://github.com/Lulzx/cuda-metal) · [Metal Shader Converter](https://developer.apple.com/metal/shader-converter/) · [cuda-oxide](https://developer.nvidia.com/cuda/rust)
