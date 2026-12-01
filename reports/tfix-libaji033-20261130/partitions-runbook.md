# TemporalFix S1 demi 540×960 — B2 et tête partitionnés

**État 03:32 : parité GPU N3 exécutée, lot combiné refusé.** La tête passe les trois cas, B2 échoue aux quatre gardes relatives. Aucun chrono. Le pilote est distinct de
`partition_supports.py` et `partition_bench.cpp` (fichiers parent inchangés). Pas de source produit,
pas de cache utilisateur, pas de code AnimeJaNai repris.

## Référence et données exactes

N6 est construit par le constructeur NVIDIA brut b63 exact de la roue Linux 11.5, à partir du **graphe
original non dérivé**, avec recette 5/3, FP16 kLINEAR entrée/sortie. Les anciens plans B2 11.3 et tête
CHW 11.5 tar ne prouvent pas la provenance de la roue exacte ; leurs sorties disponibles servent seulement
de témoin qualitatif supplémentaire (pas de chronométrage inter-runtime). Tous les plans N3, N2, N1 sont
préparés par la dérivation indépendante du parent, mêmes poids, graphes locaux à chaque appui. Le pilote
revalide leurs octets avant tout usage et journalise les deux Inspector détaillés (build et plan reload),
formats, profils statiques, tactiques et reformats. Les strides contigus sont revérifiés par le vrai
`partition-bench` au chargement de chaque contexte. Aucun cache de timing historique n'est copié.

L'oracle de garde est l'ONNX Runtime CPU FP32 **du N6 original**, `ORT_ENABLE_ALL` comme les anciens
bancs (deux fils). Deux mires B2 existantes, une mire tête existante régénérée au même SHA, captures
réelles PTS appariées first002 et first013 pour les deux rôles ; SHA des ONNX, vidéo, manifestes,
entrées et sept oracles archivés vérifiés. L'ORT 1.32.0 de ce poste a reproduit exactement ces sept SHA.
L'optimisation CPU change l'ordre de calcul, donc une seconde référence `ORT_DISABLE_ALL` originale
est utilisée uniquement pour étudier la partition mathématique : N6 dérivé, N3, N2, N1 concaténés.
Une éventuelle différence FP32 est rapportée sans changer la référence de garde ni le calcul GPU.

En CPU mesuré : les **28 comparaisons** de partition sur les sept cas sont bit-identiques contre le
N6 original ORT_DISABLE_ALL (17 948 160 mots FP32 comparés, zéro différent). Les deux stratégies ORT
ENABLE/DISABLE ne sont pas bit-identiques, mais la qualité contre la référence de garde reste au minimum
122,5 dB (pire rôle/appui). Exemples sur captures réelles : écart max ordre CPU B2 `3,43e-5`, tête
`1,35e-5` ; la mire tête synthétique a un écart max `4,88e-4` sur les logits. Cela distingue correctement
le calcul mathématique de lots indépendants du chemin numérique d'un runtime. Sept oracles réels et
mires préparés en 6,8 s, dossier 55 Mio, manifeste SHA
`fa03feb16532b61c3b14c95fa949f4904f8d31918898278783b0f3ebcde3cf7c`.

## Garde avant chrono

Même primitives et seuils que `tools/bench/span_native/tfix_conf_layout.py` et ancien B2 roles :

- tête : sortie entière et chacun des six appuis ; B2 : idem, avec rôles `[0:2]` flot XY, `[2:3]`
  masque, `[3:11]` attributs ; PSNR minimum 45 dB et aucun NaN/Inf ;
- relative contre N6 roue : `candidate_eligible`, perte PSNR ≤0,5 dB (aussi chaque rôle), max et p99
  dans les bornes historiques `+max(0,002;10%)` / `+max(0,0002;10%)` ; le N6 lui-même doit passer
  contre l'oracle et contre l'ancien témoin disponible (qualité seulement) ;
- les deux processus indépendants série/parallèle doivent donner **les mêmes mots binaires FP16**
  pour N6 et pour la partition, chaque mire/capture. Chaque contexte ne participe qu'à sa capture.
  Une sortie en échec, un contexte refusé, un Inspector/stride différent ou un SHA modifié donne
  `quality_green=false` ; aucun appel au mode `bench` n'est autorisé pour cette campagne.

En cas de vert global, chrono sur first013 réelle, même entrée et plans. Le vrai `partition-bench`
revérifie les octets de la parité après une nouvelle capture. Deux processus distincts, série et
parallèle, chacun mesure N6 contre partition en ABBA puis BAAB, 40 warmups par fenêtre, 30 échantillons
GPU par fenêtre. Les deux cycles exigent ≥5 % de gain p50 **et** p95 (médiane des fenêtres), p99 médian
et p99 des échantillons groupés non dégradés. Les 240 mesures par processus, fenêtres et décisions
restent archivées. Ce n'est qu'une présélection de bloc ; répliquer avec davantage de mesures si vert.

## Alignement/VRAM : borne, pas de promesse

Les buffers du banc C++ sont des allocations séparées `cudaMalloc` (alignement 256 B) ; il chronomètre
les graphs résidents et **exclut** les copies/gather/colles nécessaires au produit. Le pilote calcule
les offsets de vues contiguës et la copie minimale/conservative avant d'interpréter le chrono :

| Rôle | Bytes/appui entrée / sortie | N3 entrées/sorties directes 256B | N2 directes |
|---|---:|---|---|
| B2 | 6 739 200 / 179 520 | oui / non | oui / non |
| tête | 6 480 000 / 259 200 | non / non | oui / oui |

Pour N3/N1 tête, une copie complète entrée+sortie ferait circuler jusqu'à **80 870 400 octets** par
fenêtre (lecture + écriture, hors autres coûts). N2 est donc une ablation particulièrement intéressante
pour la tête même si N3 gagne isolément. B2 requiert une adaptation ou copie de sortie pour N1/2/3,
2 154 240 octets au plus en copie complète sortie. Aucune bande passante/gain n'est déduite de ce seul
décompte. Les occupations VRAM `cudaMemGetInfo` sont reprises aux quatre phases `before`, `baseline`,
`partition`, `captured`, avec delta contextes/engines et graphes ; la partition et N6 cohabitent dans ce
microbanc, donc ce sont des deltas incrémentaux, pas une VRAM autonome du produit.

## Exécution

Le dossier CPU `build/chantier-nvidia/tfix-partitions-cpu-20261130` est déjà prêt. Vérifications CPU :

```bash
root=/home/ta2b/Documents/Ultimate-Anime-VideoPlayer
scripts="$root/reports/tfix-libaji033-20261130"
cpu="$root/build/chantier-nvidia/tfix-partitions-cpu-20261130"
py=/home/ta2b/.local/share/kirari-nvidia-tools/venv/bin/python
"$py" -B "$scripts/test_partition_driver.py" -v
"$py" -B "$scripts/partition_driver.py" verify-cpu "$cpu"
# Pour refaire de vrais oracles, dans un autre dossier neuf (pas d'effacement du premier) :
# env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
#   "$py" -B "$scripts/partition_driver.py" prepare-cpu "$root/build/chantier-nvidia/tfix-partitions-cpu-second"
```

Six tests CPU verts : garde rôles/appuis, bit exact, alignement, mémoire, ordre ABBA/p99 (cas négatif),
refus chrono si rouge. `ldd` CPU confirme le parser pour trtexec (libnvinfer y est ouverte dynamiquement),
la roue pour le banc et CUDA 13.5.37. Les huit membres vendor du stage sont rehachés avant/après. Chaque
appel build et reload archive aussi `LD_DEBUG=libs` et exige l'initialisation effective des SO exactes ;
le banc chrono ne porte pas cette instrumentation. Les traces existantes ne prouvent pas encore les
appels futurs.

Sur créneau GPU explicitement autorisé uniquement, les deux verrous sont acquis par le script ; ne
pas l'exécuter en les tenant déjà et ne pas lancer en concurrence de la suite matérielle :

```bash
bash "$scripts/run-partitions-under-lock.sh" --local-authorized "$cpu" \
  "$root/build/chantier-nvidia/tfix-partitions-gpu-N3-20261130" 3
# Autre dossier neuf et budget distinct pour une ablation supplémentaire : 2,1 ou 3,2,1.
```

N3 est le premier lot borné par défaut. Le script vérifie le GPU exact (UUID 734b8f77…31e31),
1 Gio libre avant chaque commande, 256 Mio max par fichier, verrous hérités, absence d'autre lecture,
compilation ou trtexec. `decision.json`, `plans/*/plan.json`, logs, traces loader, parité et mémoire
sont complets même si une garde échoue. Aucun nvcc déclenché. Réintégration seulement après validation
de la vraie colle/alignement/VRAM, fenêtre complète, oracle vidéo FP32 et test historique ≥52 dB, mêmes
plans et cadence. Aucun résultat isolé ne promeut le produit.

## 03:32 — résultat du premier lot GPU (8086)

Quatre plans inspectés et sept comparaisons. Le témoin N6 passe sur les sept cas. Pour la **tête**, N3 et N6 donnent exactement les mêmes mots FP16 sur la mire et les deux captures (et série/parallèle identiques). Pour **B2**, N3 ne satisfait pas les quatre gardes relatives dans les deux ordonnancements ; série et parallèle sont également bit-identiques. Sur la première mire, le maximum flot XY passe de `0,0217064` à `0,0270624` (borne `0,0238770`) et le PSNR minimal vaut 64,67 dB. Le simple parallélisme ne cause pas le rejet, et un bon PSNR global ne suffit pas. Les moteurs B2 N6/N3 ont 14/13 couches Inspector ; tous deux gardent deux reformats. Aucun seuil neutralisé.

Preuve `build/chantier-nvidia/tfix-partitions-gpu-N3-quality-20261130/decision.json`, 3 cas verts tête, 4 rouges B2, `timing=[]`. Le mode `--quality-only` a séparé préparation/parité du chrono. La reprise `--time-verified` existe pour une campagne totalement verte et revérifie rapports, liste complète des cas, empreintes et octets du résultat de la parité ; elle doit refuser celle-ci. Sept tests CPU du pilote verts, dont les cas incomplet, dupliqué et rouge. B2 N3 écarté ; évaluer la tête séparément (notamment N2 pour son alignement direct) si son coût dans la chaîne le justifie, sans reclasser ce lot comme gagnant.
