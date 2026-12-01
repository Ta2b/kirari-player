# TemporalFix Light — tuner de la tête confiance HWC8 (TensorRT 11.5)

RTX 4070 Ti Ada, TRT 11.5 build63 isolé, tête réelle Light S1 demi-taille, entrée physique HWC32 (25 canaux logiques), sortie HWC8 (1 canal logique). Témoin HWC8 historique SHA `d1e175a622a6f4483dfe43b7922216f519c9efa72cff15d63bf2012b900d85c2`. Même forme, poids, niveau constructeur 5/3, --noTF32, deux captures réelles + mire uniforme, oracle FP32 indépendant et ancien témoin logique exact. Le filtre interne TensorRT n'est pas utilisé comme preuve de parité. Deux verrous GPU, pas de constructeur concurrent, budget de disque surveillé ; aucun changement produit.

Recherche ciblée : 5 routes rapides (défaut + coût de fusion, tiled layout, global tactics, mises à jour tactiques) puis une route fixe `cask_fusion:num_tactics=40`. Le knob à entier non borné n'accepte pas la variation en liste ; la route fixe est supportée. 4/5 premières routes et 1/1 seconde construisent un moteur ; les cinq plans satisfont le contrat physique et les trois cas de parité. La route `tiled_layout=off` n'a pas produit de plan admissible (journal brut conservé).

Présélection hors tuner, 301 échantillons/plan, mêmes entrées, vérification numérique avant chrono. En ms :

| Route | p50 | p95 | p99 |
|---|---:|---:|---:|
| Témoin | 0,677856 | 1,07831 | 1,30457 |
| Défaut | 0,677856 | 1,18579 | 1,48071 |
| cost=off | 0,674866 | 1,26874 | 1,56363 |
| allow_tactic_updates=on | 0,684998 | 1,22058 | 1,59027 |
| global_tactics=off | 0,677856 | 1,09363 | 1,26263 |
| num_tactics=40 | 0,685059 | 1,13153 | 1,29742 |

**Aucune route ne franchit la présélection prospectivement fixée de 5 % p50 et p95.** La meilleure médiane ne gagne que 0,44 % et son p95 se dégrade de 17,66 %. Aucun ABBA de promotion ni modification du lecteur. La tête HWC8 précédente reste le challenger isolé à 11.5, non une raison de promouvoir ce runtime. Prochaine expérience distincte : supprimer la conversion d'entrée B2 de la voie 11.3 actuelle, pas retuner aveuglément cette tête.

Artefacts et preuves reproduisibles dans `tfix-head-hwc8-tuner-20261129/` : commandes, version et options, tests opérationnels du processus, cinq plans et rapport Inspector, trois cas de parité, temps bruts, télémétrie et décision. L'exécution réelle a terminé exit0 (`47169`) avec budget maximum observé 52 021 047 octets (entrée transitoire comprise).
