# Banc portable Slang / CubeCL — préparation hors GPU

30 novembre 2026, Kirari HEAD `198ac94c`, travail isolé dans ce dossier ; aucune modification de production ni du chantier NVIDIA Slang historique. Toutes les sources de calcul sont neuves et identiques mathématiquement. Pas de classement sans mesures de parité et débit sur les deux backends et les GPU cibles.

Deuxième axe : [forme HWC16 960×540, témoin Vulkan actuel, qualification 14/14 et protocole ABBA](PERFORMANCE.md). Aucun débit mesuré.

## Contrat de calcul préfixé

- N=1, entrée et sortie HWC FP32 contiguës, C identique en entrée et sortie ; poids OIHW `[C,C,3,3]`, biais `[C]`, flots HWC2 `[dx,dy]` en pixels (centres aux entiers), porte HW `[0,1]`.
- Convolution = corrélation croisée 3×3, stride 1, `same` avec padding à zéro (aucun accès hors limites), accumulation FP32. Warp = clamp des coordonnées continues aux limites avant interpolation bilinéaire, pas de padding zéro, pas de normalisation du flot.
- Fusion = `gate * warp(image) + (1-gate) * LeakyReLU(conv(image, weights)+bias)` ; pente négative `1/8`. Un seul lancement, pas de sortie intermédiaire. Ceci ne représente pas tout RIFE/SPAN.
- Layout binaire little endian : `input.f32` concatène image, flow, weights, bias, gate ; `shape.u32` contient `W,H,C,offset_flow,offset_weights,offset_bias,offset_gate` en éléments (pas en octets). Dispatch 1D `ceil(W*H*C/64)` ; le shader contrôle la dernière tranche. Fixer le groupe à 64 également pour CubeCL.
- Oracle `fixture.py` calcule en double Python (somme compensée `math.fsum`, 4 contributions bilinéaires indépendantes, écriture FP32 finale). Les entrées sont quantifiées FP32 à la génération. Limites annoncées avant tout essai : NaN/Inf interdit, chaque élément `|a-r| <= 1e-5 + 2e-5*|r|`, tailles exactement égales. Aucun seuil relâché. Quatre tests vérifient padding, mixage canaux, déplacement hors image et fractionnaire, porte extrême et rejet NaN.

Les fixtures générées comprennent `single` (1×1 C3), `line` (1×7 C2), `odd` (17×13 C3, groupe incomplet), `medium` (127×97 C8), `c32` (63×47 C32), et `stress` (23×19 C5, image/flow/gate à dénominateurs non puissances de 2 pour éprouver les arrondis). Le champ `manifest.json` fixe SHA256 de l'entrée, forme et oracles pour chaque fixture. Ce sont des données synthétiques bornées CPU ; elles ne représentent pas un benchmark 1080p intégral.

## Vérifications CPU reproductibles

Depuis la racine du dépôt :

```bash
d="$PWD/reports/portabilite-kirari-20261130/slang-cubecl"
(cd "$d" && PYTHONDONTWRITEBYTECODE=1 python3 -m unittest test_fixture -v)
rustc --edition 2024 -O -D warnings "$d/cpu_probe.rs" -o /tmp/kirari-portable-cpu
for case in single line odd medium c32 stress; do
  /tmp/kirari-portable-cpu "$d/fixtures/$case" "/tmp/kirari-portable-$case"
  python3 "$d/fixture.py" check "$d/fixtures/$case" "/tmp/kirari-portable-$case"
done
```

Résultats : 4 tests unitaires OK, contrôle des 5 fixtures initiales avec le code des opérateurs Rust FP32 partagé par la macro CubeCL : 15 sorties correctes, max absolu `1.1920928955078125e-7`, aucun NaN/Inf. `stress` additionnel : conv `3.5762786865234375e-7`, warp `3.337860107421875e-6`, fused `2.7418136596679688e-6`, trois sorties correctes. Ce **n'est pas** une exécution du compilateur CubeCL ; les macros sont désactivées pour `rustc` direct.

Slang : compilateur existant `v2026.18.2`, SPIRV-Tools `v2026.4`. Compilation statique réussie pour les trois entrées `conv`, `warp`, `fused` ; `spirv-val --target-env vulkan1.2` exit 0 pour chaque module. Les bindings 0 / 1 / 2 et LocalSize 64,1,1 sont inspectés dans les modules. Les modules ont `OpEntryPoint ... "main"`, comme attendu par le banc réseau Kirari.

```bash
for op in conv warp fused; do
  LD_LIBRARY_PATH="$PWD/build/rd-slang/usr/lib" \
    build/rd-slang/usr/bin/slangc "$d/portable.slang" -entry "$op" \
      -target spirv -profile spirv_1_5 -o "$d/$op.spv"
  spirv-val --target-env vulkan1.2 "$d/$op.spv"
done
g++ -std=c++23 -O2 -Wall -Wextra -Werror -Wno-missing-field-initializers \
  -I "$HOME/ajp-deps/include" "$d/vulkan_probe.cpp" -lvulkan -o "$d/vulkan_probe"
```

Le lanceur est compilé et lié ; `--help` contrôlé, sans GPU. Il réutilise `src/gpu/slang/network.h` en mode générique scalaire (aucune matrice coopérative ni partage FD) : toutes les ressources sont device-local lors du calcul, seules les copies d'entrée/sortie se font via staging cohérent et ne sont pas dans les timestamps. Un plan distinct par opérateur. Le contrôle C++ intégral des sorties précède chaque séquence chronométrée et est répété après. Un échec arrête le banc. Vérifier aussi l'intégrité des fichiers côté Python avant interprétation. La dépendance à ce banc est en lecture seule.

## Qualification matérielle réservée au coordinateur, sous verrou GPU

Contrôle RTX réalisé par le coordinateur, 30 novembre 2026 : `gpu-{single,line,odd,medium,c32,stress}-check-20261130`. Le contrôle indépendant `fixture.py check` a été rejoué sur les dix-huit fichiers reçus : tous passent, zéro élément hors tolérance. `odd`: convolution max `1.7881393432617188e-7`, warp bit-identique, fusion max `1.1920928955078125e-7`; `single`: convolution/warp bit-identiques, fusion max `1.4901161193847656e-8`; `line`, `medium` et `c32`: tous les opérateurs bit-identiques à l'oracle. `stress`: conv max `3.5762786865234375e-7`, warp `3.337860107421875e-6`, fused `2.7418136596679688e-6`. Pas de chrono Slang dans ces contrôles.

```bash
# Parité d'abord. VK_INSTANCE_LAYERS requiert la couche installée.
for case in single line odd medium c32 stress; do
  VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
    "$d/vulkan_probe" "$d" "$d/fixtures/$case" "$d/gpu-$case" check
  python3 "$d/fixture.py" check "$d/fixtures/$case" "$d/gpu-$case"
done
# Chrono après la qualification, couche de validation désactivée.
"$d/vulkan_probe" "$d" "$d/fixtures/medium" "$d/timed-medium" 30
python3 "$d/fixture.py" check "$d/fixtures/medium" "$d/timed-medium"
```

Le lanceur existant fournit deux passages de 30 mesures (`gpu_us_1`, `gpu_us_2`), 4 préchauffages par passage, compte les timestamps compute y compris la barrière de fin de dispatch, et imprime nom, version du pilote, mémoire résidente et mémoire staging. Pour un comparatif, répéter ABBA avec CubeCL lorsque son exécutable aura été qualifié, mêmes données et géométrie, et rapporter médianes et p95/p99 à partir des valeurs brutes. Ce premier prototype scalaire ne compare pas encore une version optimisée, ni la fusion contre une décomposition multi-lancements de même périmètre (il faudrait un noyau de mixage distinct).

## CubeCL

`cubecl/src/lib.rs` fournit les trois kernels candidats sous `#[cube(launch)]` et la même arithmétique utilisée par `cpu_probe.rs`. Version strictement épinglée `cubecl-core =0.11.4`. Provenance : [crate cubecl-core 0.11.4](https://crates.io/crates/cubecl-core/0.11.4), archive publique SHA256 `5ae7fef8923f1362f3d211b93144097744f2e46232d9a63f99858480c492a2ed` vérifiée. Le test `cargo check --offline` initial échoue car le cache ne contient pas CubeCL ; après autorisation, récupération des dépendances publiques et `cargo check --jobs 2` dans les répertoires dédiés `/dev/shm/kirari-cubecl.m5uCuD/{home,target}` : **exit 0**, 1m12, macros `#[cube]` et `#[cube(launch)]` actives, Rust 1.99.0, espace observé 825 Mio. Le lockfile initial fixait 383 dépendances résolues. Ce premier contrôle n'a pas produit de SPIR-V ni lancé de runtime : type-check du frontend seulement.

Rejouer sans toucher au cache Rust du poste (le répertoire temporaire doit être autorisé et suffisamment grand) :

```bash
scratch=$(mktemp -d /dev/shm/kirari-cubecl.XXXXXX)
(cd "$d/cubecl" && CARGO_HOME="$scratch/home" CARGO_TARGET_DIR="$scratch/target" \
  CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 timeout 240s cargo check --locked --jobs 2)
```

### Runtime Vulkan réel

Le runner `cubecl/src/main.rs`, feature `runtime`, utilise [`WgpuRuntime<SpirvCompiler>`](https://docs.rs/cubecl-wgpu/0.11.4/cubecl_wgpu/struct.WgpuRuntime.html) explicitement, le périphérique `DiscreteGpu(index)` et `WgpuBackend::Vulkan`. Pas de fallback WGSL/CPU ; il refuse un périphérique sans identité de carte physique. Versions : `cubecl-runtime`, `cubecl-wgpu`, `cubecl-spirv` tous 0.11.4, wgpu 30.0.2 ; archive source publique `cubecl-wgpu` SHA256 `413caaf7eaf52cb5922f1e9e766fea404fd1dd549d10f3500e22b61c70b63a10` vérifiée. Les fonctionnalités de persistance (base Turso) sont désactivées pour ce petit banc ; le lockfile allégé fixe 274 packages. Aucun changement au runtime global de la machine.

`cargo check --features runtime --offline --jobs 2` passe avec cette configuration, 51.52 s sur le cache transitoire. Les erreurs de type initiales de la récupération de sortie (`Bytes` sans `AsRef<[u8]>`) ont été résolues via deref sur la vue d'octets. Le mode `check` vérifie tous les éléments avant toute mesure, le mode entier vérifie avant/après chaque op ; les buffers d'entrée, dimensions et résultat restent résidents pour les mesures. Un chronométrage système/CPU est refusé. Le runner collecte des `ProfileDuration` de méthode `Device` (timestamps matériels), puis synchronise et résout les fenêtres ; le protocole de délimitation de la couche wgpu n'est pas identique au timestamp Vulkan direct de Slang. Considérer ces différences avant d'interpréter la latence sub-microseconde.

Le build final utilise le preset Release Cargo avec opt-level hôte 1 pour contenir les ressources (la génération des kernels GPU est JIT et distincte). **Compilation et édition des liens réussies** : `cargo build --release --features runtime --locked --offline --jobs 1`, 6m19, espace temporaire observé 1.6 Gio. Le binaire `cubecl_probe` de 60 Mio est conservé dans ce dossier. Après ajout du garde-fou de nom de GPU, recompilation/re-liaison réussie (1.60 s), SHA256 utilisé pour la campagne `90751d4d56172c93a7b81f7cbbc16fa7362ccf632d1fbd611fe4696965fb5b4f`. `--help` et `--self-test-device-guard` (6/6 cas CPU) réussis sans initialiser de GPU. Sans nom attendu, le runner refuse tout périphérique non NVIDIA RTX avant allocation/lancement ; avec nom attendu, comparaison exacte, utilisable également sur d'autres GPU explicitement autorisés.

```bash
(cd "$d/cubecl" && CARGO_HOME="$scratch/home" CARGO_TARGET_DIR="$scratch/target" \
  CARGO_PROFILE_RELEASE_OPT_LEVEL=1 CARGO_INCREMENTAL=0 cargo build --release --features runtime --locked --jobs 1)
# Après compilation, lancer seulement sous verrou GPU :
"$d/cubecl_probe" "$d/fixtures/odd" "$d/gpu-cubecl-odd" check 0 'NVIDIA GeForce RTX 4070 Ti'
python3 "$d/fixture.py" check "$d/fixtures/odd" "$d/gpu-cubecl-odd"
```

Le lancement CubeCL utilise ici la variante `#[cube(launch)]` contrôlée (et un garde-fou manuel de borne). Pour une comparaison optimisée, évaluer aussi une variante sans contrôles redondants après qualification du candidat actuel ; aucun classement à partir du seul prototype scalaire.

### Campagne CubeCL RTX réellement exécutée le 30 novembre

**6/6 fixtures, 18/18 sorties conformes** ; zéro défaut, aucun NaN/Inf ni chronométrage. Tous les processus exit 0 et stderr vides. Nom GPU exact `NVIDIA GeForce RTX 4070 Ti`, identifiant runtime `wgpu<spirv>`, fingerprint `spirv_4318_10114`, PCI `0000:01:00.0`, index discret 0. Le GPU a été libéré à 05:01:16 UTC après le dernier résultat. Le champ `timing=device` décrit une capacité du runtime, aucun timestamp de mesure n'a été produit.

| Fixture | Conv max abs | Warp max abs | Fusion max abs |
|---|---:|---:|---:|
| single | 0 | 0 | 2.980232e-8 |
| line | 0 | 0 | 0 |
| odd | 1.788139e-7 | 0 | 1.192093e-7 |
| medium | 0 | 0 | 0 |
| c32 | 0 | 0 | 0 |
| stress | 3.576279e-7 | 3.337860e-6 | 2.741814e-6 |

Comparaison des fichiers Slang et CubeCL à même fixture : 15/18 sorties bit-identiques (toutes les convolutions et les warps). Les seules différences concernent les fusions `single` (2 éléments, max `2.980232e-8`), `odd` (130, max `1.192093e-7`), et `stress` (633, max `1.192093e-7`). Toutes les sorties des deux backends restent conformes à l'oracle indépendant. Il s'agit de résultats numériques sur une RTX, pas d'une qualification des autres GPU ni des graphes complets.

Preuves : [`cubecl-quality-20261130/summary.json`](cubecl-quality-20261130/summary.json), plan avec SHA256 des entrées/refs, un `receipt.json`, stdout/stderr et les trois fichiers de sortie par fixture. Le wrapper sans `--execute` ne fait que vérifier les SHA256 et imprimer le plan. Commande du créneau qualité avec les deux verrous existants ; ne pas relancer le résultat archivé : choisir un nouveau `--out` dans ce dossier :

```bash
python3 "$d/quality_campaign.py" --device-name 'NVIDIA GeForce RTX 4070 Ti'
flock -n /run/user/1000/kirari-banc-zml-1000.lock \
  flock -n "$PWD/build/chantier-nvidia/rtx.lock" timeout 300s \
  env VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json PYTHONDONTWRITEBYTECODE=1 \
  python3 "$d/quality_campaign.py" --device-name 'NVIDIA GeForce RTX 4070 Ti' --execute
```

## Portage CUDA → Slang automatisé

Voir [`crosstl-probe/`](crosstl-probe/) et [notes détaillées](../../../research_notes/Outils%20de%20portage%20CUDA/slang.md) : CrossTL public 3.9.0 vérifié, trois petites sources CUDA traduites puis compilées/validées SPIR-V, deux refus explicites. Aucun lancement GPU de ces sondes, aucun port de noyau Kirari existant engagé.
