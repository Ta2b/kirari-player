# Lot 2 — ablation des liaisons TensorRT directes

**État : outillage préparé statiquement, non compilé et non mesuré.** Tatoub regarde un anime ; aucun calcul ni test sur son PC avant son feu vert.

## Question et contrat

Dans `src/gpu/cuda/backend/trt_engine.cpp`, le chemin `enqueue_plain` vérifie les formes et pose toutes les adresses TensorRT à chaque appel, puis enfile le calcul. La capture CUDA élimine déjà une partie de ce coût hôte ; elle est un facteur distinct. Une éventuelle cache d'**adresses liées** ne doit ni modifier la cadence, ni conserver une vue dont la durée de vie est finie, ni contourner la validation des formes.

`tools/bench/span_native/trt_binding_bench.cpp` isole deux façons de lancer **le même plan** dans le même contexte et stream non bloquant :

- A : appeler `setTensorAddress` pour l'entrée et la sortie même si les adresses n'ont pas changé ;
- B : ne l'appeler que pour l'adresse effectivement changée, en maintenant les autres opérations identiques.

Deux régimes distincts : adresses fixes (meilleur cas d'un vrai réemploi) et deux jeux d'adresses alternés (slots actifs). Les streams auxiliaires, s'il y en a, sont fournis à chaque `enqueueV3` dans les deux voies. Ce prototype n'introduit aucun cache dans le lecteur et ne prétend pas mesurer la chaîne entière.

## Banc à exécuter après autorisation

Utiliser le plan RIFE 4.25 B1 TensorRT 11.5, 5/3, à I/O HWC8 déjà qualifié, et les deux entrées physiques de même paire archivées (t=.25/.75). Contrôler le SHA du plan, du binaire et de l'entrée ; conserver la provenance du CUDA, TensorRT, GPU et pilote. Pas de téléchargement ni de mise à jour de runtime pour cet essai.

```sh
ROOT=$PWD
TRT=$ROOT/build/chantier-nvidia/trt-11.5-candidat/TensorRT-11.5.0.63
OUT=$ROOT/build/chantier-nvidia/lot2-trt-binding-20261128
PLAN=$ROOT/build/chantier-nvidia/lot3-rife425-bloc1-trt115-builds-20261128/original/model.plan
INPUT=$ROOT/build/chantier-nvidia/lot3-rife425-bloc1-batch2-fusion-tuner-20261128/pair-1/input.f16

mkdir -p "$OUT/verify"
c++ -std=c++20 -O3 -Wall -Wextra -Werror \
  -isystem "$TRT/include" -isystem /opt/cuda/include \
  "$ROOT/tools/bench/span_native/trt_binding_bench.cpp" \
  -L"$TRT/lib" -L/opt/cuda/lib64 -lnvinfer -lcudart \
  -o "$OUT/trt_binding_bench" > "$OUT/compile.log" 2>&1
sha256sum "$PLAN" "$INPUT" "$OUT/trt_binding_bench" > "$OUT/sha256.txt"
```

Qualification numérique **avant** chrono : lancer sous le verrou physique `build/chantier-nvidia/rtx.lock`, `LD_LIBRARY_PATH="$TRT/lib:/opt/cuda/lib64"`, argument `$OUT/verify` et une itération. Les deux entrées doivent produire des sorties distinctes ; la séquence A→B→A→A→B→B est rejouée avec et sans cache. Chaque destination est empoisonnée avant son calcul, avec alternance de motifs : on ne peut pas faire passer le retour A en laissant simplement l'ancienne sortie A intacte. Comparer les six sorties logiques HWC8 FP16 bit à bit, hors padding, vérifier chaque retour au même slot et garder les deux paires finales brutes. La taille de chaque slot doit conserver l'alignement 256 octets exigé par TensorRT 11.5. Le même plan a déjà son oracle FP32 par rôle ; aucune dégradation de calcul n'est permise pour cette optimisation d'ordonnancement. En cas d'erreur : pas de chrono.

Ensuite `timing 1000`, deux ABBA par régime, sur le même stream, mêmes pointeurs, même contexte. Le CSV sépare la série de durées hôte (`bind_ns`, `enqueue_ns`) de celle des événements GPU (`gpu_ms`) ; ne pas les additionner comme des latences de chaîne. Le temps entre événements peut inclure un intervalle d'inactivité si la soumission ne précède pas le GPU ; il ne s'agit pas d'une somme de durées de noyaux. Le GPU réel peut aussi imposer de la contre-pression au thread hôte, donc noter les queues de distribution. Capturer température/puissance/fréquences et vérifier les verdicts en alternance ; aucun autre calcul simultané.

## Règle de décision préalable

Ne poursuivre vers le produit que si, dans le régime fixe, la baisse de service hôte médiane (liaison + soumission) atteint au moins 0,5 µs par appel, se répète dans les deux ABBA, sans dégradation des p95/p99 GPU. La voie alternée doit rester bit-identique et sans dégradation de service notable. C'est un seuil d'intérêt de **ce microbanc**, pas un critère de qualité ni une preuve de gain de lecture. Si seule l'horloge de liaison baisse et que les délais hôte/chaîne ne changent pas, ne pas introduire le cache.

Si le gain est significatif, le vrai prototype doit continuer de vérifier type, forme, taille et disponibilité de chaque vue. Le cache est propre au contexte, jamais global. Il est invalidé lorsqu'un contexte est recréé, qu'une adresse ou un offset change, qu'une zone d'activation évolue ou que le flux/les ressources associés sont réinitialisés. Avant une éventuelle promotion : ABBA de la chaîne combinée, profils cold/hot, seek, coupe, changement de forme, rotation des slots, test de repli et oracle bit-identique. La capture composite demeure une expérience distincte ; ne pas revendiquer sa validation avec ce banc.

## Résultat Ada/Linux, 28/11 après reprise

Compilation C++20 Release `-Werror` réussie, parité A/B/A/A/B/B exacte ; SHA des deux sorties physiques identique (padding compris sur ce témoin). Archives `build/chantier-nvidia/lot2-trt-binding-20261128/` : plan/input/binaire SHA, brut CSV 32 000 lignes, télémétrie, `summary.json`. Plan RIFE 4.25 B1 HWC8 TensorRT 11.5, deux ABBA de 1 000 mesures par état, RTX 4070 Ti ; SM 2 820–2 850 MHz en charge à la fin, température finale 63 °C.

Médiane des médianes par passage, temps hôte en µs, événements GPU en ms :

| Slot | Liaison A → B | Hôte A → B | GPU A → B |
|---|---:|---:|---:|
| Fixe | 0,203 → 0,013 | 109,7485 → 109,6493 | 0,110688 → 0,110608 |
| Alterné | 0,204 → 0,205 | 109,7295 → 109,7285 | 0,110688 → 0,110688 |

La liaison seule économise environ 0,19 µs lorsque le slot est fixe. La médiane du service hôte gagne seulement ~0,10 µs ; le deuxième ABBA fixe n'a pas de gain cohérent (premier témoin initial à 194,226 µs pendant la montée en charge). Les p95/p99 GPU du fixe agrégés ne se dégradent pas, mais les queues fluctuent ; le slot alterné reste équivalent en p50. **Porte de 0,5 µs non atteinte : ne pas ajouter de cache produit dédié sur cette preuve.** Aucune extrapolation à d'autres moteurs ou au lecteur. La capture composite, qui diminue le nombre de soumissions, est un levier différent.
