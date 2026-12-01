# Chemin critique GMFSS HDR — candidat stable `64af5782`

Job `75587` exit0 : 20 s de lecture réelle 1080p GMFSS ×2, TFix Light + SPAN Balanced native + grade HDR interne actif, cache seul, RTX4070 Ti/Linux Wayland 165 Hz. Diagnostic Nsight Systems 2026.5.2, capture de 8 s depuis délai39 s après lancement ; l'initialisation a fini environ 34 s après départ, donc la fenêtre est en lecture. 694 images fraîches/218 échéances manquées sur l'ensemble profilé, à ne pas utiliser pour un verdict de vitesse. Le témoin non profilé comparable précédent donne 695/218. Trace `timeline.nsys-rep` SHA `743ad4f8197cfc0fd861cbdf12c165879bcc8d1de1c83aadc535acfbb3f290cf`, archive `build/chantier-nvidia/64af-gmfss-hdr-timeline-20261129`.

Commande de capture exacte dans `manifest.json.diagnostic_argv`. Exports : `nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,nvtx_gpu_proj_sum,cuda_api_sum --format csv --output stats timeline.nsys-rep` et `nsys analyze -r gpu_gaps,gpu_time_util --format csv --output analysis timeline.nsys-rep`. Le premier appel analyze avec `--report` avait été refusé par la CLI ; `-r` a réussi. L'export SQLite est généré par stats. `gmfss-timeline-union-20261129.py timeline.sqlite --out union.json` interroge les intervalles start/end en lecture seule, puis calcule leur union sans double comptage.

## Mesures de la trace

| Quantité observée | Valeur |
|---|---:|
| Fenêtre entre premier et dernier événement | 7,987 s |
| Union des kernels + copies + memset CUDA | 7,607 s (95,24 % de la fenêtre) |
| Union CUDA + workloads Vulkan tracés | 7,633 s (95,57 %) |
| Somme des intervalles CUDA / union CUDA | 1,00253 |
| Trous CUDA cumulés | 380,1 ms, dont 18 trous ≥1 ms totalisant 277,6 ms |
| Appels `cudaEventSynchronize` | 155 / 6,486 s cumulées côté API |
| Kernels CUDA | 131 361, 7,618 s cumulées |

Il s'agit de **couverture temporelle d'opérations tracées**, pas du taux d'occupation des SM ou du plafond de bande passante. Le rapport `gpu_time_util` renvoie une ligne 3,1 % sur ce contexte ; elle n'est pas cohérente avec l'union brute des intervalles CUDA et n'est pas retenue comme mesure de l'occupation globale. Les appels synchrones attendent un GPU occupé ; leurs durées cumulées ne prouvent pas une attente supprimable.

| Ranges NVTX projetés sur GPU | Instances | Médiane | Temps cumulé |
|---|---:|---:|---:|
| GMFlow paire | 120 | 15,638 ms | 1,867 s |
| GridNet fusion | 95 | 18,683 ms | 1,788 s |
| FeatureNet paire | 120 | 2,449 ms | 0,357 s |
| MetricNet paire | 120 | 1,611 ms | 0,209 s |
| IFNet CUDA | 95 | 1,477 ms | 0,158 s |
| Splats | 95 | 1,474 ms | 0,146 s |
| upscale.produce (périmètre plus large) | 275 | 9,001 ms | 2,485 s |

Les ranges sont imbriqués ; aucune somme de ces lignes n'est assimilée à un coût disjoint. La somme des kernels nommés `span_native` dans le CSV est 2,488 s (32,7 % de la somme CUDA) ; celle des kernels `rife_native` est 2,183 s (28,7 %, ce nom contient aussi les convolutions partagées du GridNet). Les transferts/memsets sont ~8,0 ms cumulés. Les noms de symboles seuls ne prouvent pas un goulet mémoire ; aucun profil NCU n'a été réalisé ici.

## Décision

Le chemin ne souffre pas principalement de bulles GPU : la couverture CUDA est déjà 95 %, avec peu de recouvrement (somme/union 1,0025). Retirer les seuls trous ne suffirait pas à passer de ~34,75 images/s à 47,952. Une nouvelle voie asynchrone est une hypothèse, non un gain garanti : elle devrait prouver un recouvrement réel avec concurrence des ressources, et respecter les slots/sémaphores. Le meilleur levier est de réduire le coût effectif de SPAN, GMFlow ou GridNet. GridNet CUDA a déjà gagné le duel strict à qualité commune (17,73 vs 27,01 ms), SPAN Sharp1 C48 a également un chemin natif qualifié ; les remplacer globalement par les moteurs TRT perdants n'est pas justifié. Les routes MHA 11.5 de GMFlow ont échoué à la garde exacte 36 rôles même en îlots FP32 ; pas de nouveau réglage global ou baisse de seuil. Le candidat stable reste intact. Une nouvelle recherche doit isoler un changement de calcul/codegen crédible et conserver toutes les portes de qualité ; aucune solution immédiate n'est démontrée pour atteindre le ×2 GMFSS 1080p avec tous les traitements.
