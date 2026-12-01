# CoopMat FP16 — comparaison à HALO GLSL réel

30/11/2026, RTX 4070 Ti, pilote 620.70.06 ; bureau actif. Ce banc isolé ne change pas Kirari et ne réouvre pas le chantier Slang NVIDIA historique. Le témoin est le shader GLSL réel `net_conv_coopmat`, modules de la construction RC115, spécialisations gelées et SHA contrôlés dans [`shader-plan.json`](shader-plan.json). Les bras optimisés utilisent HWC16/48/64, poids K-major, pavage halo ; pas de scalar FP32 opposé à un Tensor Core FP16.

## Résultats Slang et GLSL réellement mesurés

- [`gpu-quality-20261130/summary.json`](gpu-quality-20261130/summary.json) : 20/20 sorties bit-exactes, cinq modes (RIFE C16 acc32, SPAN C48 et C64 acc32/16) × quatre bras (ancienne sonde Slang, Slang HALO, GLSL default, GLSL HALO), sur 17×13. Qualité synthétique, bords compris.
- [`gpu-rife-real-20261130/summary.json`](gpu-rife-real-20261130/summary.json) : même RIFE C16 acc32 960×540, fixture périodique dyadique, séquence A/B/C/C/B/A fixes ; quatre contrôles tiny préalables et six bras valides, vérifications pré/post. Même SHA FP16 de sortie `ae50d70154c03f415b35f6005b9e695a563d494b6820527962ca7617b71f0017`.

| Bras | p50 (µs) | p95 (µs) | n |
|---|---:|---:|---:|
| Slang HALO | 64,512 | 64,512 | 32 |
| GLSL HALO | 54,272 | 54,733 | 32 |
| GLSL default | 76,800 | 77,824 | 32 |

Les deux passages ont mêmes médianes par bras. Le HALO GLSL est ~19 % plus rapide en débit inverse de latence que Slang HALO dans ce diagnostic, et ~29 % de latence sous le GLSL default. Le fond pré-bras a varié entre 5 et 14 %. Ce résultat local justifie de **conserver le HALO GLSL optimisé** ; il ne prouve ni la limite absolue de Slang ni la supériorité du lecteur toutes cartes confondues. La vraie forme n'est pas une capture des activations/poids RIFE ; l'oracle entier dyadique neutralise l'ordre des sommes et ne discrimine pas toutes les divergences d'arrondi du moteur réel, notamment saturation hors plage, valeurs non dyadiques et activation RIFE pré/post arrondi. Pas de comparatif de bloc avec consommateur, de transfert, de froid/JIT, ni de qualité vidéo.

## CubeCL 0.11.4 — voie directe CMMA, aucune nouvelle pile

La bibliothèque CubeK publique n'est pas indispensable pour cette tuile. Le code source exact de CubeCL 0.11.4 (`cubecl-core/src/frontend/cmma.rs`) expose `Matrix<C, S=Plane>` et les opérations `from_slice`, `from_value`, `execute`, `store` avec layout et stride. `Shared::new_aligned_slice`, `sync_cube`, `PLANE_POS` et `UNIT_POS_PLANE` sont disponibles. La vérification de capacité est fournie par `MmaConfig{a_type,b_type,cd_type,m,k,n}` et le runtime WGPU/Vulkan enregistre les matrices coopératives de portée subgroup (`cubecl-wgpu/src/backend/vulkan.rs::register_cmma`), en excluant saturation et résultat d'un type différent de l'accumulateur. Voir [CubeCL 0.11.4](https://crates.io/crates/cubecl-core/0.11.4), [CubeCL WGPU 0.11.4](https://crates.io/crates/cubecl-wgpu/0.11.4).

Nouvelle implémentation autonome [`cubecl/src/main.rs`](cubecl/src/main.rs) : même pavage logique M16N16K16, 4 sous-groupes matériels de 32, 16×8 pixels par workgroup, deux accumulations M16N16 par sous-groupe, même ordre de neuf taps, A/B f16, C f32, halo partagé 18×10×16, biais ajouté après la somme et double arrondi LeakyReLU de RIFE. Sortie HWC f16 directe (pas de matérialisation FP32 globale). L'implémentation est toutefois un halo partagé scalaire/single-buffer, pas un clone de la vectorisation et du double-buffer GLSL ; c'est un challenger de même pavage et contrat, pas la preuve du meilleur kernel CubeCL possible. Guard exact GPU RTX 4070 Ti et Vulkan, identité physique présente, taille minimale/maximale de plane 32/32, capacité déclarée F16×F16→F32 16³ ; le refus runtime est conservé, aucun repli scalar.

Compilation CPU offline réellement réussie en 2,19 s (`cubecl/build.log`) via le cache Cargo isolé RAM existant : `cubecl-core`, `cubecl-runtime`, `cubecl-wgpu` 0.11.4, `half` 2.7.1 déjà résolu. Une première compilation a été interrompue avant rebuild de dépendances en raison d'une différence de features de `half` (`cubecl/build-feature-mismatch-stopped.log`), corrigée par `default-features=false`, réutilisation des dépendances existantes. Ni téléchargement ni CubeK supplémentaire. Le binaire éphémère `/dev/shm/kirari-cubecl.m5uCuD/target/release/cubecl_cmma_rife` a SHA `3d96c728c7bd7ea283ffc74ca0bf5695d97252472114d0248ab3b795b07fc7ae`; `--help` passe sans initialisation GPU. Rebuild (si cache toujours présent) :

```bash
job="$PWD/reports/portabilite-kirari-20261130/slang-cubecl/fp16/compare"
scratch=/dev/shm/kirari-cubecl.m5uCuD
CARGO_HOME="$scratch/home" CARGO_TARGET_DIR="$scratch/target" \
  CARGO_PROFILE_RELEASE_OPT_LEVEL=1 CARGO_INCREMENTAL=0 \
  cargo build --locked --offline --release --features runtime --jobs 1 \
  --manifest-path "$job/cubecl/Cargo.toml"
python "$job/run_cubecl.py"  # CPU dry-run uniquement
```

Le JIT SPIR-V/driver ne se produit qu'au lancement du kernel. Le générateur exact `cubecl-spirv 0.11.4/src/ops/matrix.rs` appelle les opérations KHR `CooperativeMatrixLoadOp`, `CooperativeMatrixMulAddOp` et `CooperativeMatrixStoreOp` ; `types.rs` construit `CooperativeMatrixType`. La campagne [`run_cubecl.py`](run_cubecl.py) insiste sur les fixtures exactes 17×13 et 960×540, mêmes données et oracle que les bras Vulkan. Elle garde les deux locks de Kirari, contrôle l'identité du driver/device, la SHA du binaire et des modules, et refuse toute mesure avant quatre contrôles exacts. En option ordre ABBA préfixé CubeCL/GLSL HALO/GLSL HALO/CubeCL, 16 timestamps par run (deux warmups/passes de huit). Buffers résidents, timestamp device, sortie de nouveau contrôlée. Attention au périmètre du timestamp CubeCL/WGPU comparé au timestamp Vulkan direct ; aucune mesure de service ou de pipeline ne peut en être déduite.

**Qualification GPU effectuée sur réservation, terminal exit0 :** [`gpu-cubecl-rife-20261130/summary.json`](gpu-cubecl-rife-20261130/summary.json). Le runtime WGPU SPIR-V annonce `CMMA 16³ F16,F16,F32`, plane32 et identité `spirv_4318_10114`. Contrôles de qualité 4/4, ABBA 4/4, toutes sorties FP16 bit-exactes (3 536 codes tiny et 8 294 400 codes réel chacun), même SHA de sortie réelle que la précédente campagne. Aucun fallback scalaire ni second kernel d'épilogue.

| Bras ABBA RIFE C16 960×540 | p50 (µs) | p95 (µs) | Médianes par passage (µs) | n |
|---|---:|---:|---|---:|
| CubeCL CMMA HALO | 65,024 | 66,419 | 65,024 ; 65,024 | 32 |
| GLSL HALO | 54,272 | 54,272 | 54,272 ; 54,272 | 32 |

Le bureau actif varie de 6 à 21 % dans les instantanés de fond précédant les bras, température 37,50–37,96 °C, fréquence SM 2730 MHz ; les mesures relatives restent diagnostiques. GLSL HALO offre ~19,8 % de débit inverse du temps en plus (ou ~16,5 % de latence en moins) que ce CubeCL, dont la médiane est proche du précédent Slang HALO 64,512 µs. GLSL HALO a exactement répété sa médiane de la première campagne. Les deux alternatives CMMA sont donc **fonctionnelles** sur la RTX, mais ce HALO GLSL reste le meilleur bras constaté et doit être conservé. Aucun résultat CubeCL optimisé SPAN, AMD/Intel/Apple, captures consommateur ou qualité vidéo n'en découle.

### Suite discriminante

Conserver le GLSL HALO éprouvé jusqu'à ce qu'un bloc réellement maintenable, performant à précision égale et testé sur plusieurs fabricants le surpasse. L'amélioration éventuelle de CubeCL devrait d'abord caractériser le code JIT, le trafic mémoire, la vectorisation/double buffering, puis le consommateur et les captures de poids/activations réels. Le résultat local ne justifie pas de relancer une longue optimisation NVIDIA. Slang demeure une voie plausible pour les nouveaux noyaux portés, CubeCL direct une piste fonctionnelle de portabilité, pas une raison de remplacer un HALO fonctionnel.
