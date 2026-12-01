# SPAN : un seul slot résiduel FP16 intermédiaire

**Décision : GO pour un essai isolé dense, pas pour le produit.** Analyse du commit `6a7fe551`, sans GPU ni compilation. La piste diffère du compactage FP8, du changement d'ordre CTA et du repli compact déjà implémenté : partager X0/X1 au lieu d'en faire un ping-pong. Elle économise statiquement un tenseur complet, sans nouvel arrondi, pour les blocs intermédiaires b≥2. Gain de débit inconnu.

## Comparaison avec les travaux existants

| Voie examinée | Fait Kirari | Conséquence |
|---|---|---|
| Concaténation | `NativeBody::wave` référence déjà 4 tenseurs virtuels et écrit la projection sur S0. `vertical_gate_cat_` fusionne même la dernière porte et la projection en dense ; chemins masqués séparés. | Pas de nouvelle concat virtuelle à proposer. |
| Bandes L2 | Défaut 64/128 lignes selon L2 ; ancien C64 direct 10,98→10,64 ms à 128, sur Ada 4070 Ti. Le repli compact utilise S0 plein + cinq anneaux de 64 lignes (379,69→100,78 Mio, parité GPU du vrai chargeur), sans gain stable hors pression. | Ne pas attribuer cette économie à notre variante, ni réimplémenter l'anneau. |
| Winograd F(2×2) et vertical F(2,3) | F(2×2) 13,72 vs direct 10,64 ms malgré sa parité. Vertical plus récent, projection fusionnée : C48 Performance ~3,76–3,80→3,63–3,69 ms (minima ABBA), Sharp1 ~4,05–4,12→3,96–3,97. Sharp1 garde C2 directes ; compactage partagé C48 et borne vectorisée vérifiés bit à bit, 5,278→4,952 ms dense. | Conserver chemins, C2, choix de noyaux et formats exactement. |
| Fragments A/rows C64 | `reports/span-rows-c64-20261129/README.md` : six parités, 168 registres, zéro spill ; C1/C2 +0,70/+0,78 %, paire +9,90 %. STOP à la porte conjointe préenregistrée. Anneau partagé ReLU×2 également rejeté : C64 ~0,57–0,63→1,01–1,33 ms, C48 ~0,39–0,42→0,72–1,04. | Ne pas réessayer sous un autre nom. Ordre spatial CTA inversé reste une hypothèse distincte, pas le choix de cette note. |
| FP8 liens privés | Kirari a déjà des ReLU FP8 et résidu/concat FP16. Sur Nia le corpus strict donne 15,0659/255 au p99,9 et 10,1788/255 sombre (>10 et >4,5) malgré PSNR moyen 49,5353. FP8 recherche uniquement. | Ne pas prétendre que le compactage de stockage E4M3 est exact même avec calcul FP16 : le décodage convertit une valeur déjà quantifiée. Ne changer aucun seuil. |

Sources : `docs/span-native16.md` sections bandes/repli et fusion de projection, `docs/span-bilan.md`, `docs/span-fp8-cutlass.md`, `reports/span-fp8-qualification-corpora-20261129/qualification.md` ; audit amont voisin `../ANALYSE-AMONT-MPV-ANIJ.md`. Aucun code amont importé.

## Preuve de liveness : pourquoi X, pas K1 ni T1/T2

`src/gpu/cuda/backend/span_native16.cu` : `Tensor`, `workspace_bytes`, `bind`, `Front::next`, `wave`. S0 est conv_1, puis projection in-place, puis reste intégralement vivant jusqu'à `launch_tail`. K1 est la sortie du bloc 0 conservée jusqu'à concat. T1 stocke C1 (y compris la sortie C1 du dernier bloc utilisée par concat), T2 C2. Le résidu du bloc 1 est K1 et sa sortie est X ; ceux des blocs b≥2 ne sont plus conservés après la fin de leur porte, sauf la dernière sortie nécessaire à concat non fusionnée.

La convolution C3 lit **T2** avec halo, jamais X avec halo. La porte lit X uniquement au pixel de sortie, et C1 a terminé ses lectures X avec halo avant ce lancement C3 dans le même stream. `span_native_conv.cuh::gate_tile` charge le skip par `load_nhwc<Cout,0,...>` puis attend toutes les copies et synchronise le CTA ; `finish` synchronise avant `store_nhwc`, lequel ne stocke que la tranche `[y0,y1)` correspondant au CTA. `span_native_wino_vertical.cuh::vertical_gate` lit le skip X à `(old_x,old_y,channel)` uniquement ; `finish_tile` synchronise tous les lecteurs avant `store_output`. Les CTA ne se recouvrent pas sur les pixels qu'ils écrivent ; l'arrondi à la paire ou à la tuile au départ ne cause pas de lecture skip d'un autre CTA. Le halo Winograd reste sur T2. Pour le dernier bloc fusionné, X n'est même pas écrit : sa porte est passée à la projection localement. Aucun `restrict` contractuel n'interdit `Params::skip == Params::out`.

Dans une vague, `Front::next(1)` avance C1 d'au moins deux lignes sur C3 (ou plus avec les paires verticales). Sauf EOF, C3 ne réécrit pas les lignes encore requises pour la prochaine C1, halo compris. Le même raisonnement pour chaque bloc intermédiaire ordonne spatialement les générations X coexistantes dans le slot. EOF n'a pas de vague suivante. Les pointeurs restent constants pendant un lancement et son graphe ; pas de changement de stream, slot de présentation ou queue.

**Prototype CPU reproductible** (référence DAG immuable, disposition réelle 6 slots vs 5, codes de producteurs et intervalles de lecture dépendants du halo) :

```sh
python3 reports/tfix-libaji033-20261130/span-activations/alias_oracle.py
```

Exécuté : 11 760 triplets hauteur/bande/blocs et modes combinés, chacune sous 2 dispositions, 73 712 204 lectures de lignes conformes. Direct, vertical par paires, C2 direct Sharp1, concat séparée et fusionnée, B=2..8, hauteurs 1..540 et bandes 1..1000 dont irrégulières et EOF impair. Deux contrôles négatifs détectés : C1 sans dépendance halo et X aliasé à K1 pourtant vivant jusqu'à concat (producteur attendu 3, lu 15). L'oracle est une preuve de provenance sémantique des lignes, non une mesure du résultat numérique CUDA ni des lectures physiques de pixels hors bande inactifs. F(2×2), anneau rolling, et véritables tuiles masquées ne sont **pas** qualifiés par ce script.

## Économie statique, pas encore VRAM mesurée

Pour une entrée 1920×1080, tenseur NHWC C×960×540 en FP16, aligné 256, six slots pleins actuellement :

| C | Ancien | 5 slots | Différence |
|---|---:|---:|---:|
| 48 | 284,77 Mio | 237,30 Mio | 47,46 Mio |
| 64 | 379,69 Mio | 316,41 Mio | 63,28 Mio |

Il s'agit de la demande d'arène de SPAN, **−16,67 %**, non de toute la VRAM lecteur. `SharedActivations::reserve` ne réduit pas une zone déjà plus grande (`bytes <= bytes_`), et un autre moteur de la même voie peut fixer le maximum. Mesurer donc en processus neufs, arène utilisée/réservée, pic et régime du lecteur (en particulier SPAN conjoint aux autres). Le nombre logique de lectures/écritures des noyaux est identique. L2 peut réutiliser l'adresse X ou souffrir d'autres conflits : aucun gain de trafic garanti.

## Expérience suivante (après accord et GPU libre)

1. Dans un scratch exact `6a7fe551`, ajouter une variante **banc uniquement** (option booléenne de `SpanFp8Weights` propagée au `NativeBody` et au `kirari_span_fp8_run`, pas de réglage permanent). Quand dense plein, `workspace_bytes()` passe de `full + 5*step` à `full + 4*step`, `bind()` pose S0, K1, X0=X1, T1, T2 à cinq offsets alignés ; les appels `wave` sont inchangés. En témoin garder le code et le même binaire Release. Refuser les chemins compact rolling, F(2×2) et masqués pour ce microbanc explicitement dense (pas de désactivation produit). N'introduire aucun changement de quantification ni d'ordre CTA.
2. Comparer A/B au **mot FP16 exact** à chaque porte intermédiaire (instrumentation distincte, ne pas écrire de grandes captures permanentes) et à la sortie complète. Au préalable, conserver les ptxas/SASS pour confirmer que les kernels direct/vertical sont strictement inchangés, puis Compute Sanitizer memcheck/initcheck/racecheck/synccheck. Tester 17×31, 145×913, 540×960 demi-résolution, bandes 1/3/31/127/128/0, C48/C64, Sharp1 C2 direct et vertical avec/sans fusion ; b5/b8, NaN/Inf 0. Oracle indépendant ONNX Runtime CPU FP32 et corpus réel Nia + positif (modèles/fixtures du rapport FP8 ciblé) ; FP16 témoin/candidat bit à bit, mêmes scores FP32. Ne pas relâcher 42/38 dB, 0,985 SSIM, 10/255 et 4,5/255 de la porte FP8 historique (elle n'est pas remplacée par ce test FP16), ni le refus Nia.
3. Après parité seulement, ABBA 5 rondes graphe capturé, préchauffage identique, mesure par événements puis lecture réelle sans profilage : C48/C64, bande auto, avec/sans pression mémoire. Rapporter p50/p95/p99, arène allouée, pic/provision VRAM, L2/DRAM sous profil ciblé distinct, fréquence, puissance, cadence de présentation ; comparer au meilleur témoin actuel y compris le repli compact si pression. Succès VRAM : au moins 90 % du tenseur théorique récupéré en processus SPAN isolé et gain effectivement utile sur chaîne, pas de perte du p95 >2 % dans aucune des variantes qualifiées, pas de régression de parité. Si on revendique un gain temps, exiger ≥5 % stable en chaîne. Si la voie ne rend pas de mémoire utile, ou si le p95 se dégrade, STOP.
4. Avant promotion, qualification indépendante des masques dynamiques (nouvelles tuiles après seek, changement de masque/réemploi/shift, sans fusion en masque), et si étendue, des anneaux rolling ou de F(2×2). La zone est partagée et la sélection de masques arrive après réservation dans `SpanFp8Engine::enqueue`; **ne pas** réduire l'arène et conserver naïvement une voie masquée à six slots sans réservation explicite. Les sélecteurs du chargeur comparent `workspace_bytes()` entre candidat et référence ; réexaminer leur garde ainsi que la génération de l'arène et la capture en cas de redimensionnement. Qualifier repli, export, seek, scène, EOF et pression mémoire. Aucun changement de produit à ce stade.

Alternative crédible : optimiser/élargir le repli rolling déjà éprouvé, dont l'économie statique est supérieure. Son coût inclut nouvelles contraintes de noyaux Winograd/masques/adressage circulaire. Le meilleur contre-argument à X alias : un simple slot en moins ne libère peut-être rien dans la zone partagée de la voie et le gain cache n'est pas une conséquence logique. C'est précisément ce que l'ABBA et le suivi du maximum réellement alloué doivent pouvoir réfuter.
