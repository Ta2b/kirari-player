# Moteurs des réseaux

Le lecteur fait tourner SPAN (agrandissement), TemporalFix (stabilisation) et l'interpolation (RIFE, DistilDRBA,
GMFSS) sur l'un de deux moteurs. Le choix se fait au premier lancement ou dans Vidéo > Général, et s'enregistre
dans `settings.toml`.

| Moteur | Cartes | Livraison | Code |
|---|---|---|---|
| **TensorRT hybride CUDA** | NVIDIA RTX | module téléchargé depuis la release, bibliothèques NVIDIA depuis pypi.nvidia.com | `src/gpu/nvidia` |
| **Vulkan** | toutes ; le seul pour AMD et Intel | livré avec le lecteur | `src/gpu/vulkan` |

Une NVIDIA RTX prend TensorRT, toute autre carte Vulkan ; Vulkan est aussi le repli quand le module NVIDIA ne
s'ouvre pas. TemporalFix et GMFSS ne tournent que sous TensorRT.

## Noyaux natifs (NVIDIA)

Dans le module NVIDIA, nos noyaux CUDA remplacent TensorRT là où ils sont plus rapides, toujours à côté d'une
référence : SPAN natif (FP16, Winograd vertical, ~8,3 ms en 1080p → 4K sur RTX 4070 Ti), RIFE natif (colle et
fin fondues dans les convolutions), DistilDRBA, GMFSS (GridNet et paire), TemporalFix. Les convolutions partagent
`kernels/conv` (`conv_native`) : une forme par couche choisie au chargement par un banc qui exige les mêmes bits
que la forme de référence. Il n'y a pas de choix « CUDA natif » séparé : c'est la voie par défaut du module.

## Vulkan

Le graphe ONNX est abaissé en shaders GLSL (`src/lower`) : convolutions directes, Winograd et matrices
coopératives (FP16 ; FP8 et INT8 sur RDNA 4), choisies par un autotuner avec un cache par carte et pilote.
Mesuré sur RTX 4070 Ti (novembre 2026) : SPAN à ~30 % de TensorRT, RIFE et DistilDRBA fusionnés 4 à 8 fois plus
lents que nos noyaux CUDA. Jamais essayé sur une vraie carte AMD ou Intel. Le chantier « Vulkan au niveau du
natif » vient après la fin du plan (`decisions.md`).

## Module NVIDIA : comment il arrive

- Chaque release a un paquet TensorRT Linux et Windows, dans une release fixe `trt-<empreinte>` ; l'empreinte
  (`tools/release/trt-fingerprint.sh`) change avec `src/core`, `src/gpu`, `src/kernels`, `src/prepare`.
- Aucun fichier NVIDIA dans nos archives : `engines.lock` décrit chaque bibliothèque (plage HTTP dans la roue
  NVIDIA, SHA-256) ; le lecteur la télécharge après l'accord de licence.
- L'index `engines-nvidia.lock` n'est cru que signé (`signature-des-releases.md`). Un module d'une autre version
  se réinstalle seul au lancement.

## Retirés

MIGraphX, OpenVINO et Windows ML (0.10.0) : aucune mesure ne les montrait devant Vulkan. Core ML, HIP, Slang,
Triton et ZML restent sur les branches `dev/*`. Un ancien `settings.toml` qui les avait choisis passe à Vulkan
sans bruit. N'en rebrancher un qu'après une mesure face à Vulkan sur la carte visée.
