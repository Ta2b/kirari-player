# SPAN full acc32, 24 tuiles 4×8 — une seule hypothèse privée

Suite au vrai rouge lecteur SPAN→RIFE B2 motion 2×, le détail [du plan parent](../README.md) attribue une hypothèse nouvelle : la porte stricte revient du meilleur choix acc16 à la somme pleine mais conserve sa géométrie non retunée. Les 24 C64 des 8 blocs sont passées de `{tm=4,subgroups=8,halo=1}` public à `{4,4,halo=1}` local. Une seule recette proposée, **somme FP32 inchangée**, aucun Winograd, aucune diminution de garde, deux autres choix différents public/local volontairement laissés locaux.

`span_full_tile_retune.cpp`, `span_full_tile_retune_prepare.py` et `prepare-v1.json` : dérivation CPU à partir du plan local exact SHA `18e37f9635c77ff57364dfc7ffd2f10401b84d1afe1ae782687525f09fe936b8`, comparaison graph/weights/shape/pilote avec le public SHA `9964f00d…` en lecture seule. Pas de relabel public ni d'import de cache : le CPU reproduit les dispatchs locaux aux hypothèses d'alignement 4,8,16,32,64,128 ; les 24 choix 4→8 subgroups sont tous énumérés par `candidates`, abaissés identiquement à chaque hypothèse compatible, 36 dispatchs et catalogue local byte-identique. Le parser exact confirme graph identique et seulement 24 choix/dispatchs modifiés, constante WG128→256, pas de canal inchangé. Plan candidat distinct SHA `8611867e5ab13ea44a8637294a6eb76b5acb888c9bdf4528c84d8cd99d1f7234`, fichier `candidate-full-acc32-tile4x8-local.ajpvk`. **Ce n'est pas une preuve GPU** jusqu'à `verify_artifact` sur la cible réelle et garde.

Sonde C++23 Release `-Werror` réutilisant mêmes primitives de qualification SPAN+RIFE, binaire SHA `74b6cf155e3998b513e683c77e524fd3a084e3ac0056eccb90a02092ddc56aa2`, scratch `build/chantier-nvidia/upgrade-11.5-20261130/span-full-acc32-retune4x8-local-v1`, 187,195,174 octets init, 265,420,800 captures attendues, cap768Mio. Les lecteurs base/candidat utilisent même app privée/module RIFE B2, mêmes six plans RIFE et seul SPAN différent, chacun dans un namespace profile séparé ; la copie du fichier candidat sous la clé normale du modèle est limitée à son profil privé et **n'est jamais lancée avant qualité réelle**. Aucune cache de l'utilisateur modifiée.

1. Une cellule GPU qualité (timeout180s) : `verify_artifact` sur vrai profile, gate_network strict float sans aucun fallback, frame historique et vraie paire Nia A,C SPAN→motion 2×, double readback et ring. Les cinq sorties GPU byte-exactes au local indépendamment qualifié permettent de reprendre son oracle exact ; sinon calcul des références SPAN et RIFE whole CPU FP32 mêmes gardes historiques+55 comme le témoin. Aucun chrono si garde rouge.
2. Service ABBA base/candidat/candidat/base, 3 warmups puis 10 forward+attente fin GPU par cellule, input/output/poids résidents, transferts et double readback qualité hors fenêtre chronométrée. Sortie attendue exacte de la cellule qualité. p50/p95/p99 et télémétrie par phase.
3. Vrai lecteur ABBA même source8,008s native1080→2160 + RIFE B2 motion, strict, sans TFix/grade/reuse, même binaire/app et profils séparés, 7 artefacts et autotune immuables par phase. On mesure le rouge cadence/coverage comme résultat (la route exacte est le prérequis, pas une garantie de temps réel) ; premier vrai défaut identité/fallback/rebuild arrête. Tous résultats descriptifs, ne pas promouvoir automatiquement.

```bash
PY=/home/ta2b/.local/share/kirari-modelopt/venv/bin/python
D=reports/portabilite-kirari-20261130/rife-fused-diagnostic
$PY -B "$D/span_full_tile_retune_run.py" --phase quality     # prévol CPU seul PASS
# Sous réservation du propriétaire :
$PY -B "$D/span_full_tile_retune_run.py" --phase quality --local-authorized
$PY -B "$D/span_full_tile_retune_run.py" --phase service-abba --local-authorized
$PY -B "$D/span_full_tile_retune_run.py" --phase reader-abba --local-authorized
```

## Résultats matériels : byte-identique, effet dépendant du contexte

GPU qualité unique exit0, **140 assertions**, gate stricte **75,6936 ≥ 75,5711 dB**, pas de fallback. Les cinq dumps complets sont **byte-identiques** à la voie locale déjà jugée contre l'oracle indépendant (SPAN fixe, SPAN Nia A,C, warp Nia réel 2×, RGBA16 ring). Garde historique fixe PSNR canal84,703/85,277/82,624 dB, max .00091803, p99 .00020349 ; qualité combinée Nia 83,32809 dB, max .00102675, RMS .00006817 inchangée. Aucun oracle modifié, aucun reroll. `quality/result.json`.

Service résident ABBA réel, 4×78 assertions, 3 warmups/10 mesures, aucune copie dans l'intervalle de temps, sortie identique à la qualité avant/après, même catalogue local ; médianes de deux passages :

| Service hôte jusqu'à fin GPU | Base 4×4 | Candidat 4×8 |
|---|---:|---:|
| p50 ms | **22,642** | 26,038 |
| p95 ms | **23,591** | 26,708 |
| p99 ms | **23,914** | 26,833 |

Les deux A p50 22,668/22,615, deux B26,033/26,044. **Candidat +15% plus lent isolé.** Cela réfute l'hypothèse simpliste « géométrie publique meilleure en microbanc » et ne prouve pas qu'enregistrer le meilleur full isolé résoudrait le problème lecteur. Journaux `service-abba/summary.json` et bruts.

Vrai lecteur local 1080→2160 SPAN + RIFE B2 motion, ABBA contigu, tous les caches et route exacts, EOF 7,966s à chaque phase. Les quatre phases se sont terminées exit0 pour le contrat de mesure ; la cadence reste l'issue à évaluer, pas une garde cachée de qualification. Médianes des deux passages :

| Vrai lecteur | Base 4×4 | Candidat 4×8 |
|---|---:|---:|
| GPU SPAN p50 ms | 41,190 | **29,185** |
| Images nouvelles | 191 | **263** |
| Nouvelles confirmées | 188,5 | **247,5** |
| Confirmées par seconde | 23,461 | **31,002** |
| Manquées | 181,5 | **108,5** |
| Interpolées | 4 | **73** |
| Visibilité p95/p99 ms | 48,497 / 73,156 | 60,607 / 60,614 |
| Sautées | 0 | 1,5 |

A1/A2 SPAN p50 41,88/40,50, B1/B2 29,32/29,05, donc contraste reproductible **−29,1% au lecteur**, malgré le microbanc contraire. B1 0 coupe et B2 1 coupe reconnue : couverture non uniformément verte ; 108,5 échéances manquées, pas temps réel RIFE×2. La qualité est bit-identique, les queues/famille identité route sont inchangées ; les GPU snapshots sont archivés. `reader-abba/summary.json`, bruts logs/TSV et reçus.

**Conclusion limitée.** Le levier 4×8 aide fortement le vrai lecteur actuel, mais pas la latence isolée. L'interférence entre charge du lecteur, rendu/présentation et workgroups est une hypothèse causale raisonnable, pas une trace Nsight prouvée. Pour un choix durable, garder les deux preuves et choisir/qualifier sur la chaîne réelle, ou calibrer le tuner dans un contexte de charge représentatif de la file adoptée. Ne pas imposer 4×8 à tous les GPU ni appeler la géométrie du meilleur full mesuré en isolation « meilleure lecteur ». Pas promotion, pas variante supplémentaire, aucun GPU après terminal de cette ABBA.
