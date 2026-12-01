# TemporalFix : départager N2 tête seule sans reconstruire N6

Réutiliser **N6 historique** (`…/tfix-partitions-gpu-N3-quality-20261130/plans/conf/N6/final.plan`,
`ee788dc186f6…`) et **N2 déjà bâti** (`…/tfix-partitions-head-n2-quality-20261130/plans/conf/N2/final.plan`,
`a0ecae79d60ba…`). Le N6 rebâti lors du passage rouge n'est ni chargé, ni remplacé. Le contrôle
CPU a revérifié les deux plans, leurs Inspector, le binaire/runtime TensorRT 11.5,
les entrées, oracles FP32 et les six paires de sorties brutes archivées identiques.

Depuis la racine du dépôt, vérification CPU reproductible (n'ouvre pas la RTX) :

```bash
job="$PWD/reports/tfix-libaji033-20261130/partitions-head-n2/n6-fixed"
py=/home/ta2b/.local/share/kirari-nvidia-tools/venv/bin/python
CUDA_VISIBLE_DEVICES='' "$py" -B "$job/compare.py" dry-run
```

Après autorisation et libération de la RTX, maximum trois minutes (coupure de secours cinq secondes plus tard) :

```bash
bash "$job/run-under-lock.sh" --local-authorized "$PWD/build/chantier-nvidia/tfix-partitions-head-n2-fixed-n6-20261130"
```

Le passage exige le pilote GPU historique et rejoue la mire et deux captures, en série et en parallèle.
Chaque nouvelle sortie doit satisfaire les gardes existantes contre l'oracle **et** reproduire tous les
mots FP16 du N6 historique. Aucune mesure tant que ces six voies ne sont pas vertes. La capture 013 sert
alors à deux séries indépendantes ABBA/BAAB (voies série/parallèle, préchauffage et 240 échantillons
par voie). La règle de décision reste celle du banc parent : p50 et p95 au moins 5 % meilleurs aux
deux passages, sans dégradation du p99, ni dans les fenêtres ni en regroupant les échantillons du passage.
Sorties brutes (~18 Mio), commandes, chronos, instantanés GPU et décision restent dans le nouveau dossier.
Une décision avec `complete: false` n'est pas exploitable pour trancher les performances.

Un gain ne justifie qu'un essai de la tête dans la fenêtre complète (y compris colle, vues directes,
allocations et VRAM). Si aucune voie n'atteint ces seuils, garder N6 et clore l'ablation à cette forme.
Ni B2 ni le lecteur ne sont exercés. Aucun nouveau résultat GPU n'est produit par le contrôle CPU.

30/11 : lorsque le bureau occupait la RTX, exécution fonctionnelle séparée `compare --quality-only` sous les deux verrous et les deux plans fixes. Les 3 cas × 2 voies sont exacts contre N6 et contre les empreintes archivées : `quality_green=true`, `complete=false`, `timing=[]`. Reçu `build/chantier-nvidia/tfix-partitions-head-n2-fixed-n6-quality-only-20261130/decision.json`. Le passage chronométré futur conserve intégralement la porte et répète la parité avant chrono.

**Bureau actif, explicitement autorisé** : `--desktop-diagnostic` dans `run-under-lock.sh`, mêmes plans et 6 parités exactes. Deux séries, chacune ABBA/BAAB. Tête N2 **série** p50 0,876→0,660 ms (24,71 %) et 0,870→0,659 ms (24,23 %), p95 −66,69 % et −28,97 %, p99 meilleurs dans les deux. Le bras **parallèle** perd ~46–50 % p50 : abandon de cette voie. Charge graphique globale 11 % avant et 8 % après, pics par processus 24/34 %, aucune vidéo. Signal positif robuste de la tête série, **pas** une promotion ni preuve de fenêtre ou lecteur (allocations séparées dans ce banc). Reçu `build/chantier-nvidia/tfix-partitions-head-n2-fixed-n6-desktop-20261130/decision.json` ; `desktop_timing_candidates=['serial']`, `local_timing_winners=[]`. Prochaine étape appropriée : vues directes N2 et consommateur blend dans la fenêtre complète, parité et validation du cache/capture, puis lecture si le gain subsiste.
