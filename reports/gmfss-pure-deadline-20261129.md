# GMFSS seul — anticipation des paires encore utiles

RTX 4070 Ti, 165 Hz Wayland, TensorRT 11.3, binaire Release `45865593`, extrait réel 1080p à 220 s, SPAN Balanced natif + TemporalFix Light, GMFSS Fortuna Union seule, facteur fixe ×2, SDR grade **éteint et vérifié au journal**, aucun constructeur, mêmes plans/poids et profil privé. Une chauffe puis ABBA, seul changement `KIRARI_AB_GMFSS_AHEAD_DEADLINE=1`. Températures de fin 49,4–50,1°C des passages mesurés et fréquences 2 790–2 835 MHz ; aucun banc GPU concurrent.

| Passage | Fraîches / présentations confirmées | Échéances manquées | p95 / p99 intervalle (ms) | Visibles/s | Avances inutilisées / évitées |
|---|---:|---:|---:|---:|---:|
| A1 | 708 / 707 | 201 | 71,587 / 77,859 | 35,364 | 52 / 0 |
| B1 | 741 / 740 | 169 | 54,404 / 56,329 | 36,994 | 1 / 42 |
| B2 | 742 / 732 | 169 | 53,002 / 56,330 | 36,605 | 0 / 47 |
| A2 | 703 / 701 | 209 | 71,757 / 77,310 | 35,074 | 62 / 0 |

Moyennes A→B : 705,5→741,5 images fraîches (+5,10 %), 205→169 manques (−17,56 %), p95 71,672→53,703 ms (−25,07 %), p99 77,585→56,330 ms (−27,39 %), visibles/s 35,219→36,800 (+4,49 %). Précalculs inutiles 57→0,5, 44,5 évités. Les deux B battent les deux A sur ces métriques. Succès fonctionnel : réduire du travail inutile, conserver le même réseau, la même horloge et la reprise on-demand. **Ne rend pas encore GMFSS temps réel à 1080p ×2** sur cette carte (cible 47,952/s).

Scope précis : grille fixe uniquement. En Instantané, le calcul de paire/fusion attend déjà un instant réellement retenu (`late_fate` et FreeGrid) ; le garde-fou d'anticipation fixe n'y est pas actif. Ne pas attribuer le gain à ce mode. La prochaine décision est un passage HDR séparé puis une promotion ciblée en cadence fixe si les tests de recalage et de repli à la demande passent. Pas de nouvelle option utilisateur.

Script `gmfss-pure-deadline-20261129.py`, données brutes `gmfss-pure-deadline-abba-20261129/` (voir les journaux, PTS, retours écran, GPU stage, télémétrie et cache invariant).

## Confirmation HDR indépendante

Même binaire, profil, résolution et cadence fixe, mais grade HDR activé et attesté dans le journal. Une chauffe puis ABBA séparé ; températures de fin 48,9–50,4°C, fréquences 2 820–2 835 MHz.

| Passage | Fraîches / présentations confirmées | Échéances manquées | p95 / p99 intervalle (ms) | Visibles/s | Avances inutilisées / évitées |
|---|---:|---:|---:|---:|---:|
| A1 | 695 / 694 | 218 | 70,881 / 76,673 | 34,774 | 65 / 0 |
| B1 | 732 / 731 | 181 | 53,163 / 55,588 | 36,564 | 1 / 46 |
| B2 | 731 / 729 | 174 | 54,599 / 57,166 | 36,500 | 0 / 47 |
| A2 | 674 / 672 | 242 | 70,768 / 73,645 | 33,651 | 64 / 0 |

Moyennes A→B : 684,5→731,5 images fraîches (+6,87 %), 230→177,5 manques (−22,83 %), p95 70,825→53,881 ms (−23,92 %), visibles/s 34,213→36,532 (+6,78 %). Les deux B battent les deux A. Précalculs inutiles 64,5→0,5. Données brutes `gmfss-pure-deadline-hdr-abba-20261129/`. Ce résultat confirme l'activation en grille fixe, pas un gain sur Instantané ni une cadence temps réel totale.

## Binaire définitif, sans variable de banc

Le candidat Release retire la variable expérimentale ; la projection de grille fixe est désormais toujours disponible, et reste exclue pour Auto/Instantané. Le test CPU reproduit le défaut : source droite 160 ms encore future, milieu 140 ms, horloge 125 ms et période de sortie 20 ms, la paire était calculée inutilement sans le garde. RED deux assertions, GREEN 227 assertions GMFSS, 30 répétitions ; suite ciblée 241 cas / 8 788 assertions. Nouvelle régression pour une grille Instantané sans intermédiaire, puis reprise correcte après recalage, sans RIFE. Aucun changement du calcul du réseau ni du backend GPU.

Le binaire exact a passé quatre lectures réelles cache seul : fixe SDR 741 fraîches, 739 confirmées, 45 avances évitées / 0 reprises inutiles ; fixe HDR 729/727, 50/1 ; seek +4,984 s puis −5,026 s avec trois époques PTS monotones et 427/426 images soumises/confirmées ; Instantané 148/147, zéro avance évitée, mode Rapide attesté (aucune optimisation fixe appliquée). Les logs confirment GMFSS seul et absence de repli RIFE. Grade OFF sur les trois essais SDR, ON uniquement sur le cas HDR, cache moteur inchangé. Le mode Instantané reste en dessous de la cible de débit (environ 24,55 visibles/s sur 6 s, pas un ABBA).

Preuves `gmfss-pure-deadline-20261129/final-reader/`, script `gmfss-deadline-final-20261129.py`. Ne pas interpréter les quatre lectures de validation comme une nouvelle comparaison causale ; les ABBA dédiés fournissent les gains.
