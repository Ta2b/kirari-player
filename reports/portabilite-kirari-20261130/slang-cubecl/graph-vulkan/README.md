# Témoin générique des graphes par le moteur Vulkan Kirari

Les trois ONNX de `../../fixtures.json` sont chargés par le **vrai** `VulkanBackend::create → build → load → alloc_tensor → enqueue` (bibliothèques RC115 déjà construites, source RC11 identique pour Vulkan), sans exporter de noyaux ni remplacer le loader. Les poids, buffers `VkBuffer`, `NetEngine`, alias, command buffer réutilisé et shaders sont ceux du moteur. Pas de runtime externe ni CPU fallback : le moteur chargé est vérifié `VulkanEngine` et toutes ses commandes et empreintes de SPIR-V sont journalisées. Les copies hôte utilisent exactement le mécanisme des tests `backend_rig.cpp` (staging et `vkCmdCopyBuffer`), hors service.

CPU réalisé : `kirari_onnx_info --vulkan --matrices` et le runner `plan`; les **3** importations, passes et abaissements complets `prepare_graph → default_choices → lower → shader_hashes` passent, cible Ada synthétique. Formes FP16 NCHW exactes. nœuds→dispatchs TFix B2 11→11, SPAN C64 4→4, RIFE B4 16→19 ; scratch 0. Ce n'était pas encore preuve matérielle. `build.py` compile un seul TU Release avec `-Werror`, lie aux archives CMake existantes sans réécriture ; binaire SHA `3be299c5dc99300b46a452934217bb5a6c117f949ff3caddc47edcbd0aea71a4`, logs de compilation et lien. Pas de nouvelle dépendance ni gros build (dossier runner 5,3 Mio avant résultats).

## Exécution réelle RTX — 3/3 contrôles exacts de stabilité

Reçus [`gpu-fixed-service-20261130`](gpu-fixed-service-20261130/) : RTX 4070 Ti UUID exact, pilote 620.70.06, matrices coopératives disponibles, **choix par défaut sans autotune**. Les trois cas reconstruisent l'entrée dyadique et l'oracle FP32 CPU de la matrice via `fixture_oracle.py`, avec **les mêmes SHA** ; tout non-fini/poison NaN non réécrit est bloquant. Deux passes indépendantes après empoisonnement de la sortie, résultat bit-identique au rejeu et entrée intacte. Pour service, nouvelle charge cache chaud, égalité exacte à la sortie qualité avant 3 warm-ups + 10 mesures et après, enregistrement unique réutilisé. Les écarts d'activation à la référence FP32 sont caractérisés mais aucune porte d'admission FP16 (fidélité vidéo) n'a été fixée dans la matrice.

| Sous-graphe | max abs / RMS / p99 abs | service p50 / p95 / p99 (ms) | Arène réelle octets |
|---|---:|---:|---:|
| TFix B2 N1 | 0,006269 / 0,000518 / 0,001539 | 0,321 / 0,382 / 0,419 | 2 856 960 |
| SPAN C64 B4 | 0,002144 / 0,00008155 / 0,0002792 | 9,104 / 10,816 / 11,599 | 132 710 400 |
| RIFE 4.25 B4 | 0,019178 / 0,0009070 / 0,004634 | 0,382 / 0,586 / 0,702 | 14 254 080 |

Service hôte `enqueue + flush + wait_on_host(last)` jusqu'à la fin GPU, **entrées/sorties/poids résidents** : même domaine que le service des autres runtimes de la matrice, pas uniquement un timestamp GPU, pas une image du lecteur. Chaque modèle ne fait ni transfert H2D/D2H ni oracle dans l'intervalle. 10 échantillons d'un run, pas des observations indépendantes d'un ABBA. Fond global 24→8 % au début/à la fin de la campagne ; pas de comparaison contrôlée carte au repos. Pas de classement sur ces données.

Dispatchs observés : TFix 6 `net_conv_coopmat_f16` +5 `net_conv_f16`; SPAN 3 coopmat +1 direct ; RIFE 13 coopmat +1 direct +4 copies +1 depth-to-space. La variante `net_conv_coopmat_f16` **accumule en FP32** (`net_conv_coopmat.glsl` : `ACC_T float` sans `KIRARI_COOPMAT_ACC16`), arrondit le stockage FP16. Pas de variante coopmat acc16 sélectionnée dans ce passage. `arena_bytes` n'est pas VRAM totale (hors poids, buffers extérieurs, Vulkan/PipelineCache).

TemporalFix entier reste actuellement **absent de la chaîne Vulkan produit**. Le générique exécute son sous-graphe B2 N1, ce qui n'intègre ni encodage/cache, ni flot, ni blend/demi-taille, ni présentation TFix. Aucun résultat de ce bloc ne transforme le support lecteur. Pour SPAN/RIFE, une vraie lecture Vulkan garde le meilleur témoin de production, les mêmes PTS/dimensions/précision/grade et modes effectivement supportés (TFix désactivé **dans tous les bras** si la route Vulkan ne le prend pas), puis compare à des candidats intégrés et qualifiés ; ne pas comparer les microbancs en ms aux échéances lecteur de chaînes différentes.

```bash
job="$PWD/reports/portabilite-kirari-20261130/slang-cubecl/graph-vulkan"
py=/home/ta2b/.local/share/kirari-nvidia-tools/venv/bin/python
"$py" -B "$job/build.py"     # CPU seul
"$py" -B "$job/qualify.py"   # CPU seul, SHA+abaissement des 3
# Seulement après créneau GPU explicite (les deux locks sont acquis par le script) :
"$py" -B "$job/qualify.py" --local-authorized --measure --out "$job/gpu-fixed-service-nouveau"
```

Autotuner production disponible via le vrai backend et réservé à un **futur créneau calme** séparé : ne qualifier sous bureau actif que les choix fixes comme ici. Le harnais a une option d'autotune explicite qui refuse prévol global >5 %, non utilisée. Ne pas publier un gain de langage contre une variante scalaire ou choisir une tactique selon les temps mesurés sous bureau actif.
