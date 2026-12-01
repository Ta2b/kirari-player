# Lecture 4K HDR, RIFE Auto Instantané, TemporalFix désactivé

Même épisode, passage 220–226 s, RTX 4070 Ti Linux, Wayland 165 Hz, SPAN C64 Balanced ×2, grade HDR10 actif. Chaque profil utilise RIFE 4.25 Auto en mode Instantané (`auto_mode = 'libre'`) au plafond de l’écran. Aucun multiplicateur CLI. Les six journaux confirment `RIFE Auto`, l’activité du planificateur Instantané et le grade sur cible PQ. Les traces ne contiennent aucun travail TemporalFix. Les [résultats ×2 précédents](RESULTATS-LECTURE-HDR.md) gardent leur portée.

| Chaîne | i/s confirmées | Intervalle p95 (ms) | Pertes GPU / affichage | Passes SPAN / RIFE | GPU instrumenté, grade inclus (ms, approx.) |
|---|---:|---:|---:|---:|---:|
| NVIDIA TensorRT/CUDA | **134,89** | **12,13** | 0 / 61 | 144 / 132 | **2 667** |
| Vulkan témoin | 13,63 | 181,82 | 196 / 0 | 87 / 61 | 6 193 |
| Vulkan optimisé | 21,86 | 118,47 | 133 / 0 | 135 / 107 | 6 183 |
| Vulkan optimisé, profil Slang | 22,39 | 120,00 | 117 / 0 | 137 / 105 | 6 194 |
| Vulkan optimisé, profil SYCLomatic | 22,05 | 139,39 | 135 / 0 | 135 / 106 | 6 191 |
| Vulkan optimisé, profil MLIR | 21,71 | 124,85 | 117 / 0 | 131 / 104 | 6 173 |

La planification Auto Instantané est commune. Le moteur NVIDIA renvoie un flot et un masque réutilisés pour plusieurs instants par le warp. Les chemins Vulkan de ce banc produisent une image par passe RIFE, même dans le graphe fusionné. Les journaux NVIDIA confirment 804 images neuves sur 806, avec 132 passes RIFE. Côté Vulkan optimisé, 107 passes RIFE donnent 131 confirmations sur 132 images neuves, source et synthèse comprises. La médiane d’une passe RIFE mouvement est de 2,66 ms pour NVIDIA et celle d’une passe RIFE image de 18,84 ms pour Vulkan optimisé. Les deux passes produisent des données différentes. Sur les mêmes lectures, SPAN médian vaut 8,39 et 28,57 ms respectivement.

La branche RC11 force actuellement l’image sur Vulkan dans `rife_fused_choice.cpp`. Le premier prototype portable de sortie mouvement, E/B0/B1 FP32, atteint 54,589 dB sur le stress 4.25 1080p ×2, sous le seuil 55 dB. L’ajout de B2 en FP32 a ensuite passé la même garde sur la mire à 67,147 dB et sur Nia à 86,407 dB au warp 2×. La qualification de deux cas de fidélité est acquise, la lecture en temps réel reste à démontrer. [Preuves de qualification du prototype corrigé](../rife-fused-diagnostic/wide-private/motion-b2-private/README.md).

Les quatre compteurs de réutilisation d’encodage attestent le nombre de passes réellement lancées en mode image. Le compteur « paires interpolées » est incrémenté à la planification et diffère des passes GPU en Auto. NVIDIA dispose d’un compteur de passes mouvement explicite. Les résultats d’origine et la revalidation sont conservés. Le passage de six secondes ne couvre pas la coupure de protection à charge soutenue, qui peut intervenir après environ dix secondes. Les trois profils qui remplaçaient le pool TemporalFix exécutent le même chemin Vulkan utile avec cet étage désactivé. Les totaux excluent les agrégats `rôle …` et `source jusqu’à son SPAN`. [Mesures vérifiées](reader-gpu-hdr-auto-v1/summary-verified.json).

## Prototype Vulkan à sortie mouvement, même passage

Un passage supplémentaire utilise le prototype privé B2 FP32, le plan SPAN 4×8 vérifié bit à bit et un cache chaud cloné dont aucune empreinte ne change. Les logs attestent la sortie flot et masque, la chaîne 4K HDR10, le grade à 766 nits annoncés, le mode Instantané et l’absence de TemporalFix. Source, fenêtre de lecture, paramètres Auto et écran sont identiques au comparatif. Le prototype a son propre binaire, ses plans et un autre chemin de grade. La comparaison porte sur les chaînes telles qu’elles ont tourné.

| Chaîne Vulkan | i/s confirmées | Médiane SPAN | Médiane RIFE | Passes RIFE | GPU instrumenté, grade inclus | Pertes GPU / affichage |
|---|---:|---:|---:|---:|---:|---:|
| Image optimisée | 21,86 | 28,57 ms | 18,84 ms | 107 | 6 183 ms | 133 / 0 |
| Mouvement B2 FP32 + SPAN 4×8 | 15,51 | 28,44 ms | 26,87 ms | 45 | 6 215 ms | 143 / 6 |

La lecture du prototype confirme 94 images sur 95, avec des intervalles p95/p99 de 127,30/195,14 ms. Les 45 passes mouvement sont attestées indépendamment dans le journal et dans les relevés GPU. Le grade avant warp traite 145 sources à 1,511 ms en moyenne, avec un coût de relecture du ring d’environ 295 ms cumulé. La mesure hôte des paires attend 27,52 ms en médiane sur ce passage, contre 1,26 ms pour la chaîne image optimisée. Ces chiffres identifient les opérations en jeu, sans établir isolément leur contribution au retard. Le passage valide l’exécution du prototype dans la recette demandée. Sa cadence demeure insuffisante malgré la fidélité déjà démontrée sur deux fixtures. [Journaux et compteurs](reader-gpu-hdr-auto-vulkan-motion/result.json).

## Placement du grade sur le prototype mouvement

Quatre lectures contiguës, dans l’ordre avant warp, écran, écran, avant warp. Même binaire diagnostic, même module Vulkan, mêmes plans chauds sans modification du cache, même passage 220–226 s et Auto Instantané, grade HDR10 actif à 766 nits. Une seule bascule choisit si le lecteur installe le grade des sources. Les quatre passages attestent la sortie RIFE flot et masque et des retours Wayland valides. Une injection à l’écran peut changer l’image, car le grade et le warp ne sont pas commutatifs. Ce test couvre la cadence et l’activation du grade, la validation visuelle à PTS alignés reste à faire.

| Placement | i/s confirmées, deux passages | Médiane des i/s | Intervalle p95 (médiane des 2) | Passes RIFE (médiane des 2) | Relecture GPU du ring (médiane des 2) |
|---|---:|---:|---:|---:|---:|
| Avant le warp | 14,68 / 16,01 | 15,34 | 134,31 ms | 47 | 297,2 ms |
| Écran final | 19,67 / 20,03 | 19,85 | 112,12 ms | 56 | 0 ms |

Le grade écran augmente la cadence confirmée de **29,4 %** sur ce protocole et élimine la relecture GPU du ring associée au grade des sources. Le total GPU instrumenté, grade inclus, est d’environ 6 020 ms à l’écran et 6 198 ms avant le warp. Les instants manquants médians passent de 139,5 à 113. L’attente hôte des mesures de paire varie fortement sur le témoin (30,43 puis 0,64 ms) et reste proche de 0,51 ms à l’écran. Le prototype mouvement avec grade final demeure sous les 21,86 i/s de la chaîne Vulkan image optimisée mesurée dans la campagne précédente. [Quatre passages et compteurs bruts](reader-gpu-hdr-auto-vulkan-motion-grade-abba/summary.json).

## Retrait d'un modèle à la fois

Même prototype mouvement, même source et segment de six secondes, grade HDR à l'écran et TemporalFix désactivé. Les bras avec RIFE utilisent Auto Instantané. Le bras sans SPAN traite et présente à partir d'une source 1080p sans reconstruction SPAN 4K. Les temps modèle GPU cumulés ci-dessous excluent le grade et la présentation.

| Lecture | i/s confirmées | Instants manquants | Images rejetées | Temps modèle GPU cumulé |
|---|---:|---:|---:|---:|
| SPAN + RIFE | 18,35 | 104 | 0 | 5 800 ms |
| SPAN seul | 24,08 | 0 | 0 | 4 236 ms |
| RIFE seul | 129,48 | 6 | 2 | 3 824 ms |
| SPAN + RIFE | 14,86 | 129 | 0 | 5 732 ms |

Sur les bras complets, SPAN prend 29,63 à 30,59 ms par passe en médiane et RIFE mouvement 27,56 à 27,67 ms. Une exécution en série des deux médianes dépasserait les 41,7 ms séparant deux images source. Les mesures de modèles comprennent leurs opérations auxiliaires et les dépendances GPU. La différence de résolution avec le bras RIFE seul empêche d'attribuer l'écart de cadence aux seules convolutions SPAN. [Quatre lectures, GPU et présentation](reader-gpu-hdr-auto-vulkan-motion-model-ablation/summary.json).
