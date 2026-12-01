# SPAN Balanced entier, témoin Vulkan générique RC11 — CPU 30/11

Même graphe et image réelle que l'import NCNN complet : Balanced SPANF3 b8f64 unshuffle FP16, entrée NCHW `(1,3,1080,1920)`, sortie x2 `(1,3,2160,3840)`. Source `b308e93c…`, image FP16 `8c8b5564…`, oracle ORT FP32 des mêmes poids relevés `197807bc…`. Aucune approximation du modèle ni copie de la sortie de référence vers disque persistant.

`prepare.py` dérive mécaniquement la source du témoin `slang-cubecl/graph-vulkan/vkgraph.cpp`, sans l'altérer ni remplacer ses reçus existants. Ajout de la shape entière, contrat NCHW explicite et copies avec barrières. Le double readback est prérempli A5/5A en deux allocations distinctes et exige l'égalité bit à bit ; mémoire HOST_VISIBLE|HOST_COHERENT, donc pas d'invalidation noncohérente. Le témoin garde sa guard RTX UUID et l'absence de runtime CPU. Les transferts/contrôles restent hors service chronométré.

## Réalisé sans GPU

- SHA source/image/oracle vérifiés contre le témoin NCNN entier ; oracle existant lu sans le recalculer.
- Compilation et lien d'un seul TU C++23 Release (`-Werror`) avec les archives existantes, en RAM.
- CPU `plan` synthétique Ada, exit 0 : le graphe original 120 nœuds devient **37** nœuds optimisés et **38** dispatches (35 `net_conv_coopmat_f16`, 2 `net_copy_f16`, 1 `net_depth_space_f16`). `scratch_bytes=0` n'est ni une mesure VRAM ni la taille de l'arène. Les shaders et groupes complets sont dans `plan-v1.json`.
- Binaire `/dev/shm/kirari-portable-span-vulkan-v1/vkgraph-full`, SHA `421fff8b05b9e7b23e579c2efb50cff38790e0f7288cde3821c8682615714a26` ; dérivation source `c1b47329…`.

Ce plan synthétique prouve l'abaissement CPU, pas les choix effectifs du pilote ni le résultat GPU. Il s'agit du graphe générique Vulkan, pas automatiquement du chemin le mieux autotuné, spécialisé ou de l'intégration RIFE+SPAN du lecteur.

Reproduction CPU uniquement (scratch neuf et oracle NCNN déjà préparé) :

```sh
/home/ta2b/.local/share/kirari-modelopt/venv/bin/python -B \
  reports/portabilite-kirari-20261130/span-full-vulkan/prepare.py \
  --scratch /dev/shm/kirari-portable-span-vulkan-v2 \
  --oracle-scratch /dev/shm/kirari-portable-span-ncnn-v1 \
  --receipt reports/portabilite-kirari-20261130/span-full-vulkan/plan-v2.json
```

## Future qualification — non lancée

La commande `run … fixed 0` dans `plan-v1.json` est préparée, **jamais exécutée**. Elle nécessite autorisation propriétaire spécifique et les deux verrous GPU. Le runner exige deux sorties froid/rejeu identiques, finies, entrée intacte et un seul enregistrement. Le double readback est hors mesure. En cas d'échec, conserver et arrêter ; pas de chronométrage sans qualité admissible. Pour un résultat FP16, `analyze.py` compare à l'oracle et au témoin stock NVIDIA historique (`cc34d3da…`) par les **mêmes** métriques et garde exploratoire que `span_full_ncnn_gpu.py` (max et p99 ≤1,1× stock ; PSNR par canal ≥max(55,stock−0,25 dB)). Aucune modification de cette garde ; elle ne certifie pas une vidéo temporelle entière.

Après une exécution GPU autorisée déposant `quality.f16` dans le scratch attesté, analyse CPU seule :

```sh
/home/ta2b/.local/share/kirari-modelopt/venv/bin/python -B \
  reports/portabilite-kirari-20261130/span-full-vulkan/analyze.py \
  --scratch /dev/shm/kirari-portable-span-vulkan-v1 \
  --oracle-scratch /dev/shm/kirari-portable-span-ncnn-v1 \
  --out reports/portabilite-kirari-20261130/span-full-vulkan/quality-v1.json
```

Seulement après garde verte : nouveau `run … fixed 10 <quality.f16>` avec sortie `service.f16`, même cache et même entrée. Réanalyse CPU dans un nouveau reçu ; elle exige sortie service identique à quality et 10 temps finis positifs, warmup 3, p50/p95/p99 host `enqueue+flush+wait` GPU complet. Un échec d'identité ou de garde n'accepte aucun chrono. Aucune de ces commandes GPU ne fait partie du travail réalisé.
