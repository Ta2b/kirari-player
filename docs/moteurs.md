# Moteurs des réseaux

Le lecteur fait tourner SPAN (agrandissement), TemporalFix (stabilisation) et l'interpolation (RIFE, DistilDRBA,
GMFSS) sur l'un de deux moteurs. Le choix se fait au premier lancement ou dans Vidéo > Général, et s'enregistre
dans `settings.toml`.

| Moteur | Cartes | Livraison | Code |
|---|---|---|---|
| **TensorRT hybride CUDA** | NVIDIA RTX | module téléchargé depuis la release, bibliothèques NVIDIA depuis pypi.nvidia.com | `src/gpu/nvidia` |
| **Vulkan** | toutes ; le seul pour AMD et Intel | livré avec le lecteur | `src/gpu/vulkan` |

Une NVIDIA RTX prend TensorRT, toute autre carte Vulkan ; Vulkan est aussi le repli quand le module NVIDIA ne
s'ouvre pas. GMFSS tourne aussi sous Vulkan, ses deux graphes entiers (les noyaux natifs restent à TensorRT) et
ses splats par nos shaders, lourd, pour les cartes fortes ; TemporalFix tourne aussi sous Vulkan, en graphe non
fusionné.

## Noyaux natifs (NVIDIA)

Dans le module NVIDIA, nos noyaux CUDA remplacent TensorRT là où ils sont plus rapides, toujours à côté d'une
référence : SPAN natif (FP16, Winograd vertical, ~8,3 ms en 1080p → 4K sur RTX 4070 Ti), RIFE natif (colle et
fin fondues dans les convolutions), DistilDRBA, GMFSS (GridNet et paire), TemporalFix. Les convolutions partagent
`kernels/conv` (`conv_native`) : une forme par couche choisie au chargement par un banc qui exige les mêmes bits
que la forme de référence. Il n'y a pas de choix « CUDA natif » séparé : c'est la voie par défaut du module.

ArtCNN natif (`nets/artcnn`, non mesuré) : les sept convolutions par `conv_native` en une forme fixe (activations
FP16, sommes f32, la luma repliée dans la première), puis un noyau pour la fin de l'enveloppe RGB (DepthToSpace,
couleur bilinéaire, bornes). Le lecteur passe une copie « .artcnn » de l'ONNX (variante FP16 native de SPAN) ; le
chargement juge un coin de 64 pixels contre `prepare::artcnn_forward` (50 dB), et tout refus rend ArtCNN à
TensorRT FP16.

Le partage entre natif et TensorRT ne se chronomètre plus au chargement (ADR 0017 §10.4) : il est fixé par
architecture, mesuré sur Ada (RTX 4070 Ti) et déduit ailleurs. Au chargement restent la parité contre la
référence, le refus des NaN et la capture des graphes ; un réseau qui échoue à l'un d'eux reste sous TensorRT.

### Réservé à la RTX 4070 Ti

Deux chemins ne tournent que sur la RTX 4070 Ti, la carte du poste de mesure, allumés d'office et sans option
(`src/chain/plan/reference_card.h`). Ils n'ont été réglés et mesurés que sur elle ; les autres cartes, RTX 40
comprises, ne les reçoivent pas.

- **Warp RIFE 4K compact** (`kTrialPackedWarp`) : les deux sources du warp cubique rangées en RVB par pixel, en
  ×3 et plus ; environ 1 % plus rapide, 127 Mo de mémoire vidéo en plus.
- **Splats GMFSS directs** (`kTrialGmfssDirectSplats`) : les splats écrits directement dans l'entrée du GridNet
  natif, à 960 × 576, au lieu d'un passage par des plans intermédiaires.

Le backend les garde en plus à sm 8.9 et à leurs tailles mesurées. Les étendre à une autre carte demande sa
mesure ABBA et une image identique au bit près.

## Vulkan

Le graphe ONNX est abaissé en shaders GLSL (`src/lower`) : convolutions directes, Winograd et matrices
coopératives (FP16 ; INT8 par tuiles ou produits dot4 pour un graphe Q/DQ INT8), choisies sans mesure au
chargement par les tables pré-réglées de la famille de la carte (`tune/presets.h`, tirées par
`tools/vk/presets_from_cache.py` des caches de `tools/vk/presets/`), vérifiées contre le noyau direct puis par la
porte de bout en bout ; une famille sans table mesure les trois rangs de la voisine, ou chaque couche sans
voisine (aucune table n'est encore livrée). L'autotuner ne mesure que sur demande,
`kirari --vk-autotune` (une lecture qui reconstruit les réseaux et remplit `autotune.tsv`, la source des tables) ;
le journal dit au démarrage quelle table sert, avec le pilote et la carte du relevé. Le FP8 est retiré partout (décembre 2026) : un ONNX à Q/DQ FP8 est refusé à la lecture.
Mesuré sur RTX 4070 Ti en 1080p (décembre 2026), avec la référence CUDA entre parenthèses : SPAN b8f64 15,8 ms
(natif 8,3 ms) ; RIFE 4.25 10,9 ms la paire (natif 3,8 ms), en FP16 aux sommes en float comme le natif, sous la
porte stricte de l'autotuner ; fenêtre TemporalFix pleine taille 15,8 ms (TensorRT 7,1 ms). Jamais essayé sur une vraie carte AMD ou Intel. Le chantier « Vulkan au niveau du
natif » est le troisième chantier du plan (`a-faire-1-0.md`) : en GLSL, les recettes du natif portées, Slang par un
essai borné seulement (`decisions.md`).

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
