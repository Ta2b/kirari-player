# SPAN FP16 : parité fonctionnelle sur bureau partagé

**NO-GO sur le poste observé. Aucun calcul SPAN lancé.** Le protocole ci-dessous est distinct du `smoke` et de `qualify` exclusifs, qui restent inchangés. Le petit vérificateur CPU est exécutable ; aucun lanceur CUDA partagé n'a été activé.

## Pourquoi le prévol refuse

L'orchestrateur a comparé la liste compute de NVIDIA-SMI, trois passages `pmon` et, là où il avait accès, l'identité exécutable et le nombre de lignes de mappings correspondant à `libcuda`, `cudart`, `nvinfer`, `nvcuvid`, `nvidia-encode`. Aucune fermeture d'application ni modification de droits.

| Contexte | Type `pmon` | SM sur trois passages | Contrôle processus |
|---|---|---|---|
| KWin Wayland | C+G | 16 / 14 / 17 % | Exécutable non lisible ; accès aux maps refusé |
| Code | C+G | — / — / — | Electron 42 identifié ; 12 lignes correspondantes |
| Vesktop | C+G | — / — / — | Electron 44 identifié ; aucune ligne correspondante |
| Brave | C+G | 2 / 5 / 6 % | Brave identifié ; 12 lignes correspondantes |

Xwayland et Codex étaient classés `G`, sans ambiguïté dans cette observation. `C+G` et une bibliothèque mappée n'établissent ni la nature d'un noyau actif ni un calcul CUDA en cours ; ils rendent ici l'absence de celui-ci invérifiable. Les taux SM ne distinguent pas de manière suffisante la composition des calculs, et `-` peut indiquer une métrique indisponible ou une erreur. [Documentation NVIDIA de pmon](https://docs.nvidia.com/deploy/nvidia-smi/#process-monitoring). Pas de lecture vidéo/VRAM additionnelle nécessaire pour trancher ce prévol : le refus d'identité/mappings suffit.

Reproduire la décision hors GPU :

```bash
kit=/home/ta2b/Documents/Ultimate-Anime-VideoPlayer/reports/tfix-libaji033-20261130/span-activations
python3 -B "$kit/test_shared_desktop_preflight.py"
python3 -B "$kit/shared_desktop_preflight.py" "$kit/shared-desktop-observed-20261130.json"
```

Le vérificateur retourne 2 pour cet [instantané](shared-desktop-observed-20261130.json). Il ne collecte rien : un instantané admissible retournerait 0 avec `authorizes_gpu: false`. Les tests CPU couvrent les identités inconnues, le type compute seul, les mappings ambigus, la vidéo active/indéterminée et l'insuffisance de mémoire.

## Proposition de premier passage — seulement sur un nouveau créneau autorisé

1. **Avant toute paire :** prendre les deux verrous habituels sans attente. Exiger une RTX Ada SM89 unique, une session explicitement sans vidéo ni autre test, et trois échantillons frais au moins à une seconde d'intervalle : NVENC/NVDEC à 0 numérique, VRAM libre ≥1 024 Mio. Recouper tout PID compute avec le type `C+G`, son exécutable de bureau attendu vérifié dans `/proc` et des maps réellement lisibles sans marqueur CUDA/vidéo connu. Un PID nouveau/inconnu, un changement d'identité, un accès refusé, une métrique indisponible ou une erreur du pilote interdit de continuer. Ne pas modifier le bureau pour faire passer ce garde. Recontrôler pendant le lot et entre A et B ; invalider le couple en cas de changement.
2. **Trois paires eager, sans chrono :** modèle Balanced C64 déjà haché ; `2×2` direct `--band 0`, puis `34×62` direct et vertical `--band 3`. Verrouiller `KIRARI_AB_SPAN_GATE_CAT=0`, la forme et la route effective, et utiliser la même entrée NCHW pour A/B. Appeler l'exécutable Release stable avec `--fp16 --alias-workspace {separate|alias} --alias-output-f16 --alias-gate-trace …`, mais **jamais** `--bench` ni `--alias-times`. Ne pas utiliser tel quel le mode `parity` existant, qui lance des relectures chronométrées pour son contrôle de graphe. Réutiliser seulement ses comparateurs eager : plages des portes matérialisées complètes, mots FP16 des portes et de la sortie identiques, aucune valeur non finie. Poisons d'arène différents A/B comme dans le banc de référence. Arrêt au premier écart ou signal de contention ; 20 s max par processus.
3. **Une paire réelle au plus, facultative :** l'extrait positif déjà haché à 1920×1080, première image PTS 6,006 s, C64 direct sans fusion. Exiger ≥1 536 Mio de VRAM libre dans les trois échantillons et ≥2 Gio de RAM hôte disponible ; prévoir ~570 Mio pour les traces anonymes et les sorties. 45 s max par processus. Si l'un des seuils n'est pas rempli, garder uniquement le diagnostic des bords. Budget total 240 s, aucune nouvelle copie de poids, une seule entrée temporaire à la fois.
4. **Sortie autorisée du protocole :** formes, route effective, SHA entrée/poids, SHA portes et sorties A/B, code de retour et conformité des gardes. Pas de chrono, pas de delta VRAM A/B ; la mémoire libre est exclusivement une garde de lancement. Les lignes brutes d'allocation émises par l'exécutable ne sont pas un résultat de performance. Ni graphe, ni Compute Sanitizer, ni équivalence à un `smoke` exclusif, ni promotion.

Même si toutes les vérifications passent, l'observation échantillonnée et l'inspection des mappings ne prouvent pas une absence absolue d'activité GPU entre deux échantillons. La seule conclusion possible est une parité bit à bit sur les paires effectivement terminées sous les gardes. Pour ce poste et cet instantané, même ce périmètre réduit est refusé. Reprendre sur un bureau ou un créneau vérifiable, ou sur une autre RTX autorisée.
