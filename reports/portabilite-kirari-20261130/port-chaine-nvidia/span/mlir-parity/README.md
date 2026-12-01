# Parité des convolutions MLIR sur Vulkan

La sonde utilise les **134 SPIR-V déjà compilés**, les fichiers ONNX à forme fixe et les poids et biais d’origine. Elle contrôle leurs SHA-256 et la correspondance avec le reçu avant de lancer chaque cas. `smoke` choisit six cas courts du corpus avec bords impairs, batch multiple, groupes, stride 2, transposition et variantes sans biais. `all` couvre une instance réelle par module compilé. `--case` sélectionne un nœud parmi les 624 occurrences.

L’ABI est NCHW sur SSBO, point d’entrée `conv`, taille de groupe `16 × 8 × 1`. Le jeu 0 lie l’activation au binding 0, les poids OIHW ou IOHW au binding 1 et le biais au binding 2 s’il existe. La sortie occupe le binding 3 avec biais ou 2 sans biais. Les formes sont compilées dans le shader. La coordonnée de groupe Z désigne `batch × Cout + canal`. L’activation est générée sur place à partir d’une graine déterministe et d’indices NCHW, sans fichier de pleine image ni transfert d’oracle vers le GPU.

Le lanceur sonde jusqu’à cinq tuiles non chevauchantes avec `vkCmdDispatchBase`. Il vérifie les valeurs finies, les bornes de la convolution directe calculées sur CPU et les sentinelles hors des tuiles. Les deux lectures des tuiles doivent produire les mêmes bits malgré un préremplissage A5 puis 5A. Les sentinelles vérifient des positions autour des bords et réparties sur l’ensemble de la sortie. L’oracle traite `ConvTranspose` par dispersion des contributions d’entrée. L’enveloppe tient compte de l’accumulation FP32 et de l’arrondi FP16 final. Aucun chronométrage GPU.

**Contrôles CPU terminés.** L’exécutable a compilé en C++23 Release avec `-Werror`. Les 134 prévols valident les fixtures, avec 73 318 échantillons et 15 491 sentinelles préparés. Le besoin maximal des buffers est de 530 878 592 octets pour le corpus et 33 177 612 octets pour le test court. Sur les six cas courts, les 2 766 valeurs ONNX Runtime CPU FP32 sont toutes dans l’enveloppe. Écart maximal à leur référence quantifiée de `9,54e−7`. Les buffers sont alloués pour un cas à la fois et l’espace temporaire est libéré après chaque essai. [Prévol court](preflight-smoke.json) · [Prévol des 134](preflight-all.json) · [Oracle indépendant ONNX Runtime](oracle-ort-cpu.json)

Le coordinateur a exécuté les deux campagnes RTX. Les six cas courts et les 134 modules passent, pour un maximum absolu de `5,96e−8` et `9,77e−4` contre la référence respective. La validation porte sur les tuiles NCHW isolées. L’injection réelle du stem SPAN dans le recorder utilise son alias de sortie Nhwc16 et dispose d’une paire dédiée. [Port joueur](player/README.md)

## Construire et vérifier sans GPU

```bash
set -eu
d=reports/portabilite-kirari-20261130/port-chaine-nvidia/span/mlir-parity
s=build/chantier-nvidia/upgrade-11.5-20261130/span-vertical-port/mlir-parity
py=/home/ta2b/.local/share/kirari-modelopt/venv/bin/python
mkdir -p "$s"
c++ -std=c++23 -O2 -Wall -Wextra -Wpedantic -Werror -Wno-missing-field-initializers \
  -Isrc -I/home/ta2b/ajp-deps/include "$d/probe.cpp" src/kernels/ref/half.cpp \
  -Wl,-l:libvulkan.so.1 -o "$s/probe"
OPENBLAS_NUM_THREADS=1 "$py" -B "$d/parity.py" check --selection all
OPENBLAS_NUM_THREADS=1 "$py" -B "$d/verify_cpu_oracles.py" "$s/ort-cpu.json"
```

## Parité GPU sous réservation

Le coordinateur fournit l’UUID Vulkan de la carte. Chaque cas est borné à 30 s côté hôte et s’arrête à la première divergence. Le test exige Vulkan 1.3, des SSBO visibles et cohérents, la prise en charge FP16 pour les modules concernés et une plage de SSBO suffisante pour les formes compilées. Le prévol CPU ne vérifie pas ces capacités matérielles.

```bash
OPENBLAS_NUM_THREADS=1 "$py" -B "$d/parity.py" run --selection smoke \
  --uuid "$UUID" --out "$s/gpu-smoke.json"
OPENBLAS_NUM_THREADS=1 "$py" -B "$d/parity.py" run --selection all \
  --uuid "$UUID" --out "$s/gpu-all.json"
```
