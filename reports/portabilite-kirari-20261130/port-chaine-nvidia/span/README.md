# Port SPAN CUDA vers Vulkan

L’inventaire porte sur le checkout privé RC11 `fb6b1b58` et les quatre poids SPAN AnimeJaNai V3.1 du stage certifié. Aucun appareil GPU ouvert ni code du lecteur modifié pendant cette étape. Les modèles et binaires existants ont été lus en place. [Inventaire par convolution](span-convolutions.json)

## Convolutions et voies de conversion

Les quatre modèles comptent **116 convolutions, 116 empreintes de poids distinctes et neuf signatures**. Les deux Balanced C64 ont 35 convolutions chacun. Les deux Performance C48 en ont 23 chacun. Chaque ligne de l’inventaire relie le nœud ONNX, ses entrées et consommateurs, ses poids et son biais, le noyau CUDA et la voie par technologie. Les épilogues y sont renseignés, y compris la porte C3, l’ordre des quatre sources de `conv_cat`, le `DepthToSpace` et l’anneau RGBA16.

| Voie | Travail vérifié | Reste à qualifier |
|---|---|---|
| Recette neutre | 116 convolutions directes calculées sur les activations d’une capture. Erreur maximale `7,42e−7` face aux sorties de l’ONNX Runtime FP32 | Ordonnancement, fusions et anneau dans le lecteur Vulkan |
| GLSL | Nouveau port vertical coopmat et quatre SPIR-V valides. Oracle CPU par nœud pour les 52 C1/C2 | Parité matérielle, coût par bloc, fusions C3/gate/cat et arène/bandes |
| Slang | Neuf signatures directes FP16→FP32 et biais, chacune compilée et validée SPIR-V Vulkan 1.3. Les 116 nœuds référencent une signature avec leurs poids propres | Exécution GPU, épilogues, disposition du moteur et pavage optimisé |
| MLIR | Neuf signatures directes NHWC/HWCF, Linalg vérifié puis abaissé en boucles sur memrefs. Un second abaissement NCHW GPU→SPIR-V couvre les 116 nœuds SPAN et tout le corpus fixe | Exécution matérielle et abaissement des fusions |
| SYCLomatic/AdaptiveCpp | Migration de la vraie unité CUDA, 13 fichiers émis. Le contrôle AdaptiveCpp échoue sur `sycl/info/aspects.def`. La sortie laisse aussi `cp.async` PTX et `surf2Dwrite` | Réécriture explicite des opérations restantes, reprise des en-têtes et contrôle Vulkan |
| CubeCL | Corps Rust destiné à CubeCL compilé en mode CPU. 116 nœuds comparés à la convolution indépendante sur opérandes FP16 promus. Erreur maximale `2,61e−6` | Compilation des macros CubeCL et génération et exécution Vulkan. Aucune reconstruction des dépendances effectuée |

[Contrôles Slang et MLIR](conversion-preflight-cpu.json) · [Source Slang](conv_direct.slang) · [Corps Rust](conv_cubecl.rs) · [Générateur de l’inventaire](conv_inventory.py)

SYCLomatic a été relancé avec les en-têtes CUDA 12.9 existants et les seuls en-têtes cuRAND/nv de l’installation 13.5 nécessaires au préprocesseur. `dpct` termine à 0, `acpp -fsyntax-only` à 1. Les journaux, les codes de retour et les sources émises sont dans `build/chantier-nvidia/upgrade-11.5-20261130/span-vertical-port/syclomatic/` (`migration-headers.log`, `acpp-syntax.log`, `translated-headers/`). Le diagnostic s’applique à cette traduction de l’unité partagée. Les 116 instances ne sont pas autant de migrations indépendantes.

## Abaissement MLIR du corpus fixe

La génération GPU MLIR repart des 19 constantes de lancement et des empreintes de poids du reçu parent. Elle vérifie les profils, les 624 fichiers ONNX à forme fixe, les trois ou quatre bindings de chaque signature et les groupes. La sortie est en NCHW, avec accumulation FP32 et arrondi final si le modèle demande du FP16. Le shader scalaire traite une valeur de sortie par fil et couvre la ConvTranspose en lecture inverse du noyau, avec tests de divisibilité et de bornes.

**593 `Conv` et 31 `ConvTranspose`** sont reliées à **134 modules SPIR-V distincts**. Tous passent `spirv-val --target-env vulkan1.3` et l’audit de l’ABI 16 × 8, des bindings et de la précision. Il s’agit d’un contrôle compilateur de la recette directe. L’arrondi des fusions CUDA, l’exécution GPU et les performances de la chaîne restent à vérifier. [Reçu du corpus](mlir-corpus-cpu.json) · [Générateur MLIR](mlir_conv_corpus.py)

```bash
d=reports/portabilite-kirari-20261130/port-chaine-nvidia
s=build/chantier-nvidia/upgrade-11.5-20261130/span-vertical-port/mlir-corpus
python3 -B "$d/span/mlir_conv_corpus.py" "$d/shaders-convolution-v2/receipt.json" \
  build/chantier-nvidia/port-convolutions-fixed-v1/jobs.json "$s"
```

## Port GLSL vertical

Le shader reprend le F(2,3) vertical de `span_native_wino_vertical.cuh` pour C1 et C2. Une tuile 32 × 4 charge son halo NHWC avec des zéros hors image, puis quatre produits coopmat par prise horizontale remplacent six produits directs pour une paire de lignes. Les poids sont transformés en FP64 et arrondis une fois en FP16 au format `[prise_x][plan][canal_entrée][canal_sortie]`. L’inverse en FP32 précède le biais et ReLU. La voie `a16` conserve en plus l’arrondi FP16 de l’inverse avant biais du CUDA vertical. L’ordre interne et les arrondis d’une instruction matricielle restent à vérifier sur la carte cible. Le halo statique et les tuiles d’épilogue déclarent 30 208 octets partagés en C64 et 22 656 en C48.

L’oracle direct FP64 utilise les poids OIHW d’origine, les mêmes activations FP16 et un padding zéro. Le C64 et le C48 utilisent chacun une vraie capture de forme de travail 67 × 9, un pixel et une tuile 32 × 4. Le test par nœud couvre les 52 C1/C2 sur la vraie capture, y compris les variantes Sharp1. L’écart maximal CPU de la transformée vaut `8,68e−4` en `a32` et `2,23e−3` en `a16` sur ces captures. Une référence arrondie passe le comparateur et une sortie tout-zéro est rejetée. Les bornes de la sonde sont réservées au diagnostic de couche. Le seuil produit de fidélité du réseau est distinct.

Les quatre shaders ont compilé avec glslang 16.6 et passé `spirv-val --target-env vulkan1.3`. Le désassemblage confirme les quatre opérations matricielles en boucle, la mémoire partagée et les barrières de sous-groupe. La sonde C++23 a compilé en `-Werror` et ses 16 prévols CPU ont réussi. Sur GPU, elle vérifiera l’UUID, les capacités et la tuile 16³ avant lancement, puis exigera deux buffers de sortie identiques empoisonnés avec des motifs distincts et des entrées intactes. [Shader](span_vertical_relu.comp) · [Sonde](vertical_probe.cpp) · [Oracle](vertical_parity.py) · [Reçu de parité CPU](vertical-parity-cpu.json) · [Empreintes](sha256sums.txt)

## Essai qui peut départager les candidats

En Auto Instantané 4K HDR, le SPAN CUDA a pris **8,39 ms** en médiane et le Vulkan optimisé **28,57 ms** dans le même passage. Le 4×8 Vulkan a franchi la garde de fidélité au bit près. Dans son ABBA séparé sans HDR, il a porté le SPAN lecteur de 41,19 à 29,19 ms alors que le service résident est passé de 22,64 à 26,04 ms. Les anciens Winograd Vulkan C64 acc32 N2 et N4 ont déjà perdu 6,78–7,19 % et 3,30 % p50 face à la meilleure convolution directe sur le vrai C1 540 × 960. La fusion C3+porte a gagné environ 4 % p50 mais augmenté le p95 de 6,8 %. Le 32 × 4 à halo statique constitue l’hypothèse spécifique restante. [Auto HDR](../../portable-full-export-v1/RESULTATS-LECTURE-HDR-AUTO.md) · [Retune 4×8](../../rife-fused-diagnostic/wide-private/motion-b2-private/span-private/retune4x8-private/README.md) · [Banc vertical et porte](../../slang-cubecl/span-qualification/README.md)

1. Sous réservation GPU, exécuter les deux lectures de la sonde pour les huit cas dans chaque précision et appliquer le comparateur indépendant. Arrêter au premier échec. La sonde qualifie les sorties et ne mesure aucune latence.
2. Étendre le harnais résident existant au même C1 C64 à 540 × 960, même entrée et poids, pour comparer le 32 × 4 `a32` au direct HALO 4×8 et à l’ancien vertical N4 `a32`. Répéter ABBA et BAAB. Il faut au moins 5 % de gain médian dans les deux cycles et un p95 au plus +2 %. Comparer `a16` seulement dans une famille d’accumulation et de fidélité distincte. Les bords de tuiles et la dernière ligne impaire ont déjà des fixtures dédiées.
3. En cas de succès, comparer le couple C1/C2 puis le réseau entier avec garde stricte, poids, shapes et caches authentifiés. La décision de bascule vient du lecteur Auto Instantané, avec le même RIFE, même grade, même cadence, même source et températures comparables. Sur un échec du pavage, tester l’arène par bandes avec fronts et halos comme axe suivant. La réutilisation de S0 et les sorties partielles devront avoir leurs propres tests de phase, de seek et d’anneau.

Sur la RTX 4070 Ti, les huit cas ont passé le contrôle en `a32` et `a16`, soit 16 sorties GPU vérifiées. L'écart maximal à l'oracle direct est de `0.0034781` en `a32` et `0.0167914` en `a16` sur l'ensemble des cas. Le vrai C1 C64 à 67 × 9 donne `0.0003885` en `a32`. Le scratch `gpu-parity-v2` contient les comparateurs, sorties et télémétries. La commande ci-dessous rejoue ce dernier cas. `UUID` doit être l’identifiant Vulkan vérifié de l’appareil prévu. Ce contrôle de couche ne qualifie ni la cadence ni le rendu du réseau entier.

Le shader `SPAN_ROW_RANGE` accepte désormais les bornes de ligne du rejeu. Sur GPU, une même couche a été exécutée avec deux découpages différents, dont des bords impairs qui coupent une tuile. Les **16 sorties** des huit cas aux deux précisions égalent au bit près le dispatch pleine hauteur. Les logs et SHA sont dans `banded-replay-v1` sous le même scratch. Cette vérification couvre la tuile verticale et son halo pour une convolution. Les dépendances et la fidélité des opérations fusionnées restent à qualifier dans le graphe complet.

```bash
d=reports/portabilite-kirari-20261130/port-chaine-nvidia/span
s=build/chantier-nvidia/upgrade-11.5-20261130/span-vertical-port
py=/home/ta2b/.local/share/kirari-modelopt/venv/bin/python

timeout 30s "$s/vertical_probe" run "$UUID" 67 9 64 a32 \
  "$s/c64-a32.spv" "$s/c64-layer1-capture" "$s/gpu-c64-layer1-capture-a32.f16"
"$py" -B "$d/vertical_parity.py" "$s" compare c64-layer1-capture a32 \
  "$s/gpu-c64-layer1-capture-a32.f16"
```

### Rejouer les contrôles CPU

```bash
set -eu
d=reports/portabilite-kirari-20261130/port-chaine-nvidia/span
s=build/chantier-nvidia/upgrade-11.5-20261130/span-vertical-port
py=/home/ta2b/.local/share/kirari-modelopt/venv/bin/python
mkdir -p "$s"
rustc --edition 2024 -D warnings -O "$d/conv_cubecl.rs" -o "$s/conv_cubecl_cpu"
OPENBLAS_NUM_THREADS=1 "$py" -B "$d/conv_inventory.py" "$s/span-convolutions.json" --cubecl-cpu "$s/conv_cubecl_cpu"
"$py" -B "$d/compile_controls.py" "$s/span-convolutions.json" "$s/controls"
OPENBLAS_NUM_THREADS=1 "$py" -B "$d/vertical_parity.py" "$s" prepare
c++ -std=c++23 -O2 -Wall -Wextra -Wpedantic -Werror -I/home/ta2b/ajp-deps/include \
  "$d/vertical_probe.cpp" -Wl,-l:libvulkan.so.1 -o "$s/vertical_probe"
for c in 48 64; do
  for a in 16 32; do
    flags=()
    if [[ $a == 16 ]]; then flags+=(-DSPAN_CUDA_ACC16=1); fi
    glslangValidator -V --target-env vulkan1.3 -Os -DSPAN_CHANNELS=$c "${flags[@]}" \
      -o "$s/c$c-a$a.spv" "$d/span_vertical_relu.comp"
    spirv-val --target-env vulkan1.3 "$s/c$c-a$a.spv"
  done
done
while read -r name h w c; do
  for a in 16 32; do
    "$s/vertical_probe" check "$w" "$h" "$c" "a$a" "$s/c$c-a$a.spv" "$s/$name"
  done
done < <(jq -r '.cases[] | [.case,.shape_hwc[]] | @tsv' "$s/parity.json")
```
