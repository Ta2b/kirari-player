# SPAN Balanced Triton en lecture composée

Ce banc Linux NVIDIA charge dans Kirari les sept CUBIN du réseau Triton 1920×1080 → 3840×2160. La chaîne de lecture conserve l’ingestion, les opérations avant/après SPAN et la présentation Vulkan. Les rôles X et Y du programme désignent directement les deux allocations Vulkan importées dans le contexte CUDA du même GPU. Un flux CUDA attend puis signale le sémaphore de timeline partagé avec Vulkan pour chaque inférence.

`construire.py` reprend la commande de compilation et le lien de la cible Release `kirari_backend_zml`, place le module d’essai dans un nouveau dossier et fige les poids et les exécutables avec leurs SHA-256. Le sous-répertoire `paquet` contient ce que le runtime doit réellement charger. Le journal de lecture identifie le runtime `triton`, les 36 lancements par image et la signature du paquet. Le modèle autorisé est le fichier ONNX Balanced FP16 de SHA-256 `b308e93c3dda3c4f9f968295b2b7b8d1c0583a711bca53a08d51134d9d1cbd5c`. La sélection habituelle de module `zml` dans le clone ouvre ce runtime de banc.

```bash
ulimit -c 0
r=$PWD/build/zml/mesures/portabilite-c64/triton-span
python3 -B tools/bench/kernel_portable/lecteur/construire.py \
    build/lecteur-zml "$r/paquet" "$r/lecteur"
PATH="/home/ta2b/ajp-tools/venv/bin:/opt/cuda/bin:$PATH" \
LD_LIBRARY_PATH=/home/ta2b/ajp-sdk/tensorrt/lib \
python3 -B tools/bench/kernel_portable/lecteur/qualifier.py \
    --stock build/lecteur-zml/src/app/kirari --clone "$r/lecteur/kirari" \
    --source build/zml/mesures/source-120.mkv \
    --modele /home/ta2b/ajp/models/onnx/2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx \
    --out "$r/lecture" --temp /dev/shm
```

Le dossier destiné au clone doit être neuf. Le comparatif contrôle le GPU, le modèle, les dimensions du lecteur, les passages effectivement partagés et le nombre prévu de lancements du paquet signé (36 en direct, 28 quand les huit portes Triton sont fusionnées). Après une chauffe par moteur, l’ordre est Vulkan, ZML, Triton, Triton, ZML, Vulkan, avec deux passages de 15 s par moteur par défaut. Le chronométrage utilise les étapes GPU du lecteur et les images neuves soumises. La qualification FFV1 contrôle séparément le format, la totalité des PTS et le PSNR de chaque image sur les trois paires d’exports. `--conserver DOSSIER` conserve les vidéos de contrôle. Les mesures sur fenêtre Wayland exigent une session graphique et le verrou de test de la machine.

## Mesure de Slang, Triton et ZML

Sur Linux, le clone Slang charge les sept SPIR-V de SPAN Balanced sur un second appareil logique Vulkan du même UUID. La première étape lit le VkBuffer d’entrée importé par FD opaque. La dernière écrit directement le VkBuffer de sortie importé. Le paquet fournit le plan des 36 dispatchs et les poids chargés une fois sur la carte. Pour chaque inférence, une soumission attend la valeur de libération du lecteur, acquiert les deux tampons, exécute le réseau résident, libère les tampons et signale la valeur de fin. Les étapes suivantes du lecteur reprennent ces tampons pour la composition ou l’export. Le rapport du lecteur compte chaque inférence ayant utilisé l’interopérabilité GPU. La ligne supplémentaire `Slang SPAN direct` identifie le paquet chargé.

Le programme exige le sous-groupe de 32 lanes et les matrices coopératives KHR FP16 16×16×16 de ce paquet. La qualification s’effectue avec la source 120 i/s, en 1080p → 4K. `--slang` ajoute le clone Slang au protocole et conserve les deux références ZML et Triton. Après les chauffes, l’ordre est ZML, Triton, Slang, Slang, Triton, ZML. Les 180 images de chaque export FFV1 10 bits ont leurs PTS comparés avant le calcul des PSNR par image.

```bash
ulimit -c 0
b="$PWD/build/zml/mesures/portabilite-c64"
python3 -B tools/bench/kernel_portable/lecteur/construire.py --moteur slang \
  build/lecteur-zml "$b/slang-span/paquet" "$b/slang-span/lecteur-essai"
PATH="/home/ta2b/ajp-tools/venv/bin:/opt/cuda/bin:$PATH" \
LD_LIBRARY_PATH=/home/ta2b/ajp-sdk/tensorrt/lib \
python3 -B tools/bench/kernel_portable/lecteur/qualifier.py \
  --stock build/lecteur-zml/src/app/kirari --clone "$b/triton-span/lecteur/kirari" \
  --slang "$b/slang-span/lecteur-essai/kirari" --source build/zml/mesures/source-120.mkv \
  --modele /home/ta2b/ajp/models/onnx/2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx \
  --out "$b/slang-span/lecture-essai" --temp /dev/shm
```
