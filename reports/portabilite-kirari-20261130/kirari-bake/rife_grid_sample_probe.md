# Parité ciblée du GridSample RIFE

La sonde lie trois `VkMat` FP32 pack1 de NCNN et spécialise le shader avec les `cstep` réels des plans. La grille transmise au shader est `[2,H,W]`. L’oracle indépendant reçoit la même grille en `[1,H,W,2]` et applique `GridSample` ONNX opset 17, bilinéaire, `border`, `align_corners=1`, dans ONNX Runtime CPU. Les cinq cas couvrent des coordonnées fractionnaires, les quatre coins, les coordonnées hors image, une sortie impaire de 35×11 sur plusieurs groupes, les axes source de taille 1 et une sortie 1×1.

Sur les 1 390 valeurs logiques, la sonde exige un résultat fini et un écart absolu de 2×10⁻⁶ au maximum. Cette tolérance FP32, fixée avant l’exécution Vulkan, garde une marge sur les arrondis d’interpolation avec des valeurs source entre −1 et 1. Le bourrage des entrées contient des NaN. La sortie entière commence en NaN et ses cellules de bourrage doivent devenir exactement `+0.0`.

```bash
kit=reports/portabilite-kirari-20261130/kirari-bake
out=/tmp/kirari-bake-tools.70cB0H
sdk="$out/ncnn-20261020-ubuntu-2404-shared"
py=/home/ta2b/.animejanai-tools/venv-gpu/bin/python
build/rd-slang/usr/bin/slangc "$kit/rife_grid_sample.slang" -target spirv -profile spirv_1_0 \
  -entry main -o "$out/rife_grid_sample_probe.spv"
spirv-val --target-env vulkan1.0 "$out/rife_grid_sample_probe.spv"
c++ -std=c++23 -O2 -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Werror \
  -isystem "$sdk/include" "$kit/rife_grid_sample_probe.cpp" -L"$sdk/lib" \
  -Wl,-rpath,"$sdk/lib" -lncnn -o "$out/rife_grid_sample_probe"
"$out/rife_grid_sample_probe" "$out/rife_grid_sample_probe.spv" --verify-spv
"$py" -B "$kit/rife_grid_sample_probe.py" --cpu-only
```

Les commandes CPU passent avec NCNN 20261020 et ONNX Runtime 1.31.0. Slang signale l’ancien profil SPIR-V 1.0, employé pour la reconnaissance des `BufferBlock` par le SDK. Le désassemblage confirme trois liaisons de tampon au set 0, huit constantes de spécialisation et des groupes `32×8×1`.

Sur un créneau GPU autorisé, lancer la commande suivante avec l’indice NCNN de l’appareil cible. Chaque cas est limité à 15 s et le lot à 90 s.

```bash
timeout -k 5s 90s "$py" -B "$kit/rife_grid_sample_probe.py" --gpu 0 \
  --runner "$out/rife_grid_sample_probe" --shader "$out/rife_grid_sample_probe.spv"
```

La commande Vulkan reste à exécuter. Son résultat portera sur le shader FP32 isolé et le périphérique créé par NCNN. La parité du réseau RIFE et le contexte emprunté du lecteur sont des vérifications distinctes.
