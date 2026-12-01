# Lecture 4K HDR à RIFE ×2, TemporalFix désactivé

Même épisode, même passage 220–226 s, même RTX 4070 Ti Linux et même sortie Wayland 165 Hz que le [premier comparatif](RESULTATS-LECTURE.md). Les six profils privés gardent SPAN C64 Balanced ×2 en 4K et RIFE 4.25 ×2. TemporalFix est désactivé dans les préférences et absent des compteurs GPU. Les profils demandent HDR et activent le grade. Le moniteur active HDR et chaque lecture annonce un maximum HDR10 de 766 nits sur une cible PQ réelle, avec des passes de grade mesurées. Le banc garde SPAN en image entière comme lors du comparatif avec TemporalFix.

| Chaîne | i/s confirmées | Intervalle p95 (ms) | Instants manquants | Passes SPAN / RIFE | GPU modèles (ms) | GPU grade (ms, approx.) | Total GPU instrumenté (ms, approx.) |
|---|---:|---:|---:|---:|---:|---:|---:|
| NVIDIA TensorRT/CUDA | **44,68** | 42,42 | **2** | 140 / 126 | 1 510 | 223 | **2 037** |
| Vulkan témoin | 23,59 | 90,91 | 133 | 136 / 30 | 5 676 | 135 | 5 955 |
| Vulkan optimisé | **28,28** | 48,50 | 104 | 164 / 45 | 5 617 | 170 | 5 959 |
| Vulkan optimisé, profil Slang | 27,91 | 54,55 | 106 | 163 / 45 | 5 608 | 185 | 5 951 |
| Vulkan optimisé, profil SYCLomatic | 27,94 | 48,74 | 105 | 163 / 45 | 5 615 | 185 | 5 963 |
| Vulkan optimisé, profil MLIR | 28,14 | 54,55 | 103 | 164 / 43 | 5 604 | 165 | 5 939 |

NVIDIA applique le grade avant le warp à 137 images sources, à **1,574 ms en moyenne par source**. Les profils Vulkan appliquent le grade au rendu écran. La somme du grade utilise les moyennes et les compteurs relevés dans le journal. Le total ajoute les étapes nommées du backend, après exclusion des agrégats `rôle …` et `source jusqu’à son SPAN`. Il peut contenir des périodes qui se recouvrent. Les variantes Vulkan exécutent moins de passes RIFE et les totaux décrivent la charge réellement traitée sur six secondes.

Par rapport au premier passage, la modification combinée donne 24,46 → 28,28 i/s pour Vulkan optimisé et 45,19 → 44,68 i/s pour NVIDIA. Les médianes de SPAN et RIFE sont de 28,62 et 20,03 ms pour Vulkan optimisé, et de 8,38 et 2,30 ms pour NVIDIA. Slang, SYCLomatic et MLIR substituent le pool de TemporalFix. Avec cet étage désactivé, leurs passages mesurent la dispersion de la chaîne Vulkan optimisée.

La première tentative a été refusée avant la lecture par une option CLI erronée. La seconde a produit les six lectures. Son contrôle initial attendait une annonce de changement de mode HDR, alors que le mode PQ était déjà en vigueur. Les mesures ont été revalidées à partir des métadonnées positives du HDR10 effectif, des traces du grade, des PTS, des compteurs et du cache chaud. Le rapport brut et sa revalidation sont conservés. [Mesures vérifiées](reader-gpu-hdr-v1/summary-verified.json).
