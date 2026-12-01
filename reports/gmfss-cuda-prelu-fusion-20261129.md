# GMFSS GridNet — fusion du chargement et du PReLU, présélection

RTX 4070 Ti SM89, CUDA 13.5.37, noyaux de référence issus de 4b7e15a6. Trois couches GridNet réelles et trois crops irréguliers 13×19, activations issues de l'oracle CPU du même GridNet, format NHWC FP16. Les 20 noyaux compilés ont zéro stack/spill. Le candidat fusionne le chargement global et l'activation avant la convolution, évite une lecture/écriture shared et réduit les rendez-vous ; le mode HMUL2 vérifie aussi que chaque pente FP16 est représentable exactement. Aucun changement du produit.

**Parité GPU : 90 comparaisons exactes** (trois modes candidats, cinq formes, trois couches × deux géométries), aucune valeur non finie, oracle CPU RMSE relative sur vraies formes 0,157–0,236 %. Toutes les sorties du candidat coïncident avec le témoin bit à bit. Les 63 488 demi-précisions finies × trois pentes ont également été comparées par CPU pour la variante HMUL2. Ptxas K32R1 : 114 registres témoin → 96 fusion float → 88 fusion HMUL2. Le gain d'occupation n'est pas supposé.

ABBA/BAAB, quatre fenêtres de 20 mesures par bras, même stream, données et calcul. Chaque forme stock est mesurée trois fois face aux trois variantes ; le tableau présente la médiane de ses p50, et le meilleur p50 candidat (mode 2). Valeurs en ms.

| Couche | Stock p50/p95, forme | Candidat p50/p95, forme | Gain p50 vs stock médian |
|---|---|---|---:|
| C64, 576×960 | 0,3380/0,4092 K64R2 | 0,3451/0,3860 K32R1 | −2,08 % |
| C128, 288×480 | 0,3293/0,3532 K32R2 | 0,3058/0,3338 K32R1 | +7,15 % |
| C192, 144×240 | 0,1874/0,2083 K64R1 | 0,1874/0,2058 K64R1 | +0,02 % |

Le résultat C128 **n'autorise pas encore une promotion** : son témoin apparié K32R1 est déjà à 0,3154/0,3430, soit seulement +3,04 % p50 et +2,69 % p95, inférieur au seuil prospectif de 5 % sur les deux métriques. La température/fréquence ont varié du repos (37,41°C/345MHz) à la fin (52,46°C/2805MHz) ; un ABBA ciblé sur une carte préchauffée doit confirmer l'écart avant toute intégration. C64/C192 rejetés. Aucun chrono de chaîne ni candidat de release.

Sources, commandes, journaux ptxas, SHA des entrées, 90 comparaisons et échantillons bruts dans `gmfss-cuda-prelu-fusion-20261129/`. Pour une nouvelle mesure C128, comparer à la meilleure forme stock répétée et au stock de la même forme ; si ≥5 % p50+p95, Compute Sanitizer et bloc consommateur avant la décision produit.

## Seconde hypothèse : conserver cp.async et activer les fragments

Le prototype indépendant `gmfss-cuda-register-prelu-20261129` déplace l'activation après LDMATRIX, avant MMA, pour supprimer la transformation partagée tout en gardant cp.async. Mode 4 sélection bit à bit, mode 5 HMUL2+HMAX2, mode 6 contrôle qui ne change que le traitement en shared (half2), mode 1 contrôle apparié. Ptxas K32R1 respectivement 118/112/112/110 registres contre 114 stock, zéro stack/spill, SASS prouve LDSM/HMUL2/HMNMX2. GPU parité sur 3 dimensions réelles et crops 13×19 : zéro différence dans tous les modes ; validation GPU des mots FP16 des pentes en plus de la preuve CPU. La duplication des activations de fragment est ~5,65× (Rows1) ou ~6,78× (Rows2), car les fenêtres 3×3 recouvrent la même activation.

Trois ABBA/BAAB C128 K32R1 : mode 4 perd systématiquement 5,45–6,63 % p50 ; mode 5 gagne seulement 0,12–0,25 % ; mode 6 gagne 9,42 / 1,43 / 2,82 % p50, et 2,14 / 2,47 / 1,65 % p95. La première série de contrôle mode1 présente en outre des outliers >4 ms, archivés sans les effacer. Aucune variante franchit les 5 % p50 **et** p95 répétés. **Arrêt de cette frontière de fusion, garder le noyau actuel.** Pas de changement produit, pas de Compute Sanitizer supplémentaire nécessaire pour une variante rejetée. Données brutes, compilation, provenance et commandes dans `gmfss-cuda-register-prelu-20261129/`.
