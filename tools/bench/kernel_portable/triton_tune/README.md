# Tuilage et disposition des poids pour C64

Le banc prend la même activation 960×540×64, les mêmes filtres de SPAN Balanced et le même oracle que les mesures HIPIFY. Le CUDA direct est le noyau natif exposé par `hipify/direct.cu`, avec ses poids préparés et son découpage en bandes. Chaque temps GPU est calculé sur un graphe CUDA de huit inférences résidentes. Les finalistes sont comparés au CUDA direct en alternance ABBA, avec 24 événements par passage. La qualification compare chaque code FP16 au témoin, y compris les bords et un recadrage 31×17. Le chemin à halo réutilisé requiert une largeur multiple du bloc et reprend le chemin générique pour le petit recadrage.

| Changement évalué | Résultat à 960×540 |
|---|---|
| 128 pixels, quatre warps et deux étapes, poids rangés en `[tap,K,N]` | 370 / 372 µs, CUDA direct apparié 398 / 405 µs. Deuxième campagne 381 / 380 µs, CUDA direct 398 / 401 µs. Sortie exacte. |
| Même tuile avec la politique de cache `.cg` | 376 / 372 µs, p95 496 / 494 µs. Médiane proche, queue de distribution plus haute que le réglage transféré au réseau. |
| Tuiles de bord et intérieures séparées dans le noyau | 64 pixels et deux warps ne dépassent pas le meilleur réglage de 128 pixels. |
| Halo chargé une fois par position verticale et décalé par `tl.gather` | 458 / 467 µs au meilleur réglage confirmé. |
| Winograd vertical avec transformées dans le noyau | 435–447 µs, arrondi différent du direct. [Banc Winograd](../triton_wino/README.md) |

Les campagnes varient aussi le nombre de warps, les étages, le déroulage et l'ordre des axes K et N des poids prépréparés. Les sorties de sélection aident à choisir les candidats. Les séries alternées déterminent le score. Pour le réglage de 128 pixels, le SASS contient 64 `HMMA.16816.F16`, des transferts asynchrones `LDGSTS` et aucun spill. Chaque bloc utilise 24 Kio partagés et 168 registres par fil.

Dans le réseau Triton complet, le chemin `--body-tuned 128 4 2` applique ce réglage aux 24 convolutions C64 du corps. Les filtres sont transposés une fois pendant la génération du paquet. Les extrémités, les portes et la projection conservent leurs noyaux. L'option `--exact` vérifie tous les codes de la sortie 4K face à une exécution du paquet standard sur la même image. La même source permet la génération des sept noyaux pour `gfx1152` avec `compile_amd.py --body-tuned 128 4 2`. GPU AMD qualifié en compilation hors ligne seulement.

## Rejouer la couche

Depuis la racine. Le troisième argument est le module CUDA direct compilé par le banc HIPIFY. `--focused` explore séparément la politique de cache et l'ordre des poids. `--trace` limite l'exécution à trois courts groupes de lancements et délimite la capture via l'API CUDA Profiler.

```sh
ulimit -c 0
python tools/bench/kernel_portable/triton_tune/bench.py \
  "$fixture" "$oracles" "$cuda_module" "$resultats" /dev/shm
```

[Confirmation](../../../../build/zml/mesures/portabilite-c64/triton-tune-confirmation/rapport.json) · [Cache](../../../../build/zml/mesures/portabilite-c64/triton-tune-cache/rapport.json) · [Réseau complet](../../../../build/zml/mesures/portabilite-c64/triton-span-tuned/candidat/rapport.json)

Pour isoler le coût du découpage, reconstruire le module CUDA depuis
[`hipify/direct.cu`](../hipify/direct.cu) et ajouter `--compare-bands` à la commande.
Le banc compare d'abord le même noyau CUDA par bandes de 128 lignes et en un
seul lancement, puis le confronte au Triton à 128 pixels, quatre warps et deux
étapes. Chaque voie passe le même contrôle FP16, et les séries sont alternées.

## Fusion des huit portes

Ajouter `--fuse-gates` au lancement du réseau réglé. La troisième convolution de chaque bloc conserve son résultat FP16 dans la tuile Triton. Elle l'utilise directement comme opérande de la projection d'attention 1×1. Cette opération épargne l'écriture et la relecture du résidu et ramène le plan de 36 à 28 lancements. La sortie FP16 reste exacte face au réseau réglé. Les médianes à 12,27 / 12,28 ms incluent toutes les étapes du SPAN. Les p95 sont de 13,75 / 13,88 ms. Le module de banc accepte les deux plans et vérifie l'empreinte du paquet complet avant de le charger. [Séries GPU](../../../../build/zml/mesures/portabilite-c64/triton-span-tuned/portes/rapport.json)

## Rejouer le réseau

L'image est la capture NCHW FP16 de taille 1×3×1080×1920. Le banc natif existant lit ce même fichier après conversion exacte en FP32. `--exact` contrôle la sortie FP16 face à une exécution du réseau Triton réglé sauvegardée avec `--ecrire`.

```sh
python tools/bench/kernel_portable/triton_span/network.py \
  --onnx "$modele" --weights "$poids_span8" --image "$activation_nchw" \
  --sortie "$resultats/direct" --body-tuned 128 4 2 --ecrire "$temp/direct.f16"
python tools/bench/kernel_portable/triton_span/network.py \
  --onnx "$modele" --weights "$poids_span8" --image "$activation_nchw" \
  --sortie "$resultats/fusion" --body-tuned 128 4 2 --fuse-gates --exact "$temp/direct.f16"
python tools/bench/zml/serie.py "$kirari_span_fp8_run" \
  "$poids_span8" 1080 1920 "$temp/entree.f32" "$temp/cuda.f32" \
  --fp16 --acc16 --no-winograd --bench 48
```

Pour la lecture, utiliser le paquet Triton fusionné dans la commande de construction du [module de banc](../lecteur/README.md). Le paquet Slang Winograd peut remplacer le paquet Slang direct dans la même procédure.

La compilation hors ligne du graphe fusionné produit six HSACO pour la Radeon 860M. Le noyau de convolution et porte utilise les WMMA FP32 sur opérandes FP16. [Code généré gfx1152](../../../../build/zml/mesures/portabilite-c64/triton-span-tuned/gfx1152-fusion/rapport.json)
