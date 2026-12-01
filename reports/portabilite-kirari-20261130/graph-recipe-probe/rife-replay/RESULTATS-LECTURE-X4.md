# Rejeu RIFE 4.25 et lecture ×4 fixe

RTX 4070 Ti, pilote 620.70.06, écran Wayland à 165 Hz. Sortie 4K HDR10 avec grade avant le warp, SPAN ×2 Balanced, RIFE 4.25 mouvement en ×4 fixe, TemporalFix désactivé et « Afficher les FPS ». Même segment 220–226 s et mêmes SHA des poids d'origine. Une chauffe par bras précède l'ordre ABBA. La fenêtre fixe contient 576 instants de présentation attendus. Les taux ci-dessous divisent les instants confirmés dans cette fenêtre par six secondes, y compris les pertes vers les extrémités. Les médianes de temps calculent séparément les passes SPAN et RIFE réalisées. [Harnais](reader_x4.py)

## Parité du rejeu RIFE

La sonde GPU a passé 138 assertions sur `stress1080` et `nia1080`. Elle retrouve bit à bit les sorties flot et masque de référence, y compris après empoisonnement des sorties et rejeu. Les modes `Both`, `Second`, `None` et le départ à chaud au bloc 2 sont testés. Les réutilisations ont aussi été comparées à un encodage complet pour le nouvel instant et la paire suivante. Les deux cas enregistrent chacun quatre `Both`, un `Second`, deux `None`, un départ à chaud et zéro refus de capture. La couche Vulkan de validation était absente sur ce passage. [Journal GPU](../../../../build/chantier-nvidia/graph-recipe-probe/rife-replay-gpu-v1/parity.log)

## Vulkan B2 segmenté et Vulkan B2 regroupé

Les deux bras gardent le même SPAN Vulkan optimisé 4×8. La seule différence de module concerne le regroupement des dispatchs RIFE. Les quatre passages ont passé les contrôles de lecture, dont la correspondance des compteurs et la fenêtre de présentation appariée.

| Passage | Instants confirmés / 576 | Présentations par seconde sur la fenêtre | SPAN médian | RIFE médian |
|---|---:|---:|---:|---:|
| Vulkan segmenté A1 | 168 | 28,00 | 28,45 ms | 26,76 ms |
| Vulkan regroupé B1 | 179 | 29,83 | 28,47 ms | 25,86 ms |
| Vulkan regroupé B2 | 183 | 30,50 | 28,25 ms | 25,81 ms |
| Vulkan segmenté A2 | 148 | 24,67 | 32,66 ms | 30,61 ms |

Le regroupement confirme en moyenne **181 instants contre 158** sur cette fenêtre, soit 23 de plus. Il couvre **109 passes RIFE** sur les deux passages mesurés, avec zéro refus de capture. La dérive entre témoins touche aussi SPAN, ce qui empêche d'attribuer au seul regroupement tout l'écart de cadence. Le chemin SPAN par bandes FP32 validé séparément prend environ 925 ms par cadre et reste une référence de justesse. [Reçus ABBA](../../../../build/chantier-nvidia/graph-recipe-probe/rife-replay-x4-v1/summary.json) · [Rejeu SPAN](../README.md)

## NVIDIA et Vulkan B2 regroupé

Les quatre passages chronométrés et les deux chauffes sont valides. NVIDIA exécute SPAN natif et RIFE hybride. Vulkan exécute SPAN optimisé 4×8 et le nouveau rejeu RIFE B2. Le comparatif mesure ces chaînes réelles de lecture avec le même segment, les mêmes poids, la même cadence demandée et le même ordre de grade.

| Passage | Instants confirmés / 576 | Présentations par seconde sur la fenêtre | SPAN médian | RIFE médian |
|---|---:|---:|---:|---:|
| NVIDIA A1 | 519 | 86,50 | 8,80 ms | 2,32 ms |
| Vulkan regroupé B1 | 164 | 27,33 | 28,50 ms | 25,72 ms |
| Vulkan regroupé B2 | 183 | 30,50 | 28,29 ms | 26,10 ms |
| NVIDIA A2 | 518 | 86,33 | 8,39 ms | 2,27 ms |

La moyenne sur les deux passages est de **86,42 i/s** pour NVIDIA et **28,92 i/s** pour Vulkan, soit 2,99×. Les positions ×4 confirmées représentent 90,0 % de la grille pour NVIDIA et 30,1 % pour Vulkan. Vulkan a soumis **111 passes regroupées** sur les deux mesures, avec zéro refus de capture. NVIDIA a exécuté 130 passes RIFE par mesure. Les temps des noyaux et le volume de travail exécuté diffèrent, y compris les paires que le lecteur ne peut pas traiter avant leur échéance. Cette campagne ne couvre pas la fidélité visuelle comparative, la tenue prolongée ou une autre carte. [Reçus NVIDIA/Vulkan](../../../../build/chantier-nvidia/graph-recipe-probe/nvidia-vs-vulkan-rife-x4-v1/summary.json)
