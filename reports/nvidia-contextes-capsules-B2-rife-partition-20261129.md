# B2.1 RIFE — partition minimale des captures (29 novembre 2026)

**Staging uniquement**, pas de changement produit appliqué ni de compilation/GPU. Patch :
`reports/nvidia-contextes-capsules-B2-rife-partition-20261129.patch` (`git apply --check` vert).
Snapshot de travail : `build/chantier-nvidia/B2-rife-partition.EaPsyC`.

## Cause mesurée, portée

ABBA TRT seul, même lecteur/plans/recette `--no-rife-native --rife-hwc8` :
`build/chantier-nvidia/lot2-rife422-b2-abba-trt-20261129/`.
Le module conforme B2 donne 376 rejeux, 22 captures, 213 préparations refusées,
contre 689 rejeux et 19 captures (ancien module, contexte mutable). Log B,
« huit contextes capturés résidents ». Pas de refus d'instanciation CUDA ; p95
RIFE 6.73/6.87 ms contre 4.71/4.84 ms. C'est une dégradation mesurée,
pas une preuve que les contextes immuables sont intrinsèquement lents.

Log 04-B : 724 appels, dont 300 encodages gardés, 405 B seulement, 19 Both ;
50 paires à plusieurs passes, 300 passes à l'arrivée de la paire. Les sorties
de mouvement `mids_[2]` et `direct_.full[kMaxInstantsPerPair=10]` sont des
adresses capturées différentes. Deux entrées `rife_ins_[2]` alternent.
L'ancienne clé rassemble ces sorties, fenêtre, entrée, travail de l'encodeur
et permutation des deux emplacements, premier bloc, L2, route, arène/décalage.
Une chaîne avec Both réclame deux contextes du même encodeur, et une chaîne
avec None réclame quand même un contexte par bloc TRT. Cela explique le
nombre insuffisant de contextes même si le registre logique offre 64 places.

## Challenger, zéro nouveau noyau

1. `run_encoders` : même input offset exact et emplacement existant, mêmes
   Both/Second/None ; `TrtEngine::enqueue` ordinaire, contextes et cap8 du seul
   ICudaEngine encodeur. En L2 explicitement activé, encodeur direct : le
   registre ordinaire ne distingue pas cette fenêtre, et le direct hérite de
   l'attribut courant du flux.
2. `run_blocks` : entry/glue et blocs TRT capturés ensemble, mêmes X/Y dans
   l'arène. Clé conserve *tous* leurs paramètres : input, permutation A/B,
   first_block, arène/génération/décalage/stream, route et L2. Enlève seulement
   Encode, output/flow/mask, fenêtre (ils ne sont lus ni par cette colle ni par
   les bindings X/Y). `rife_time` modifie déjà le demi plan6 sur le même stream.
3. `finish` : même noyau, à la fin du même flux, paramètres de l'appel courant.
   Pas de conversion, copie ni nouvelle zone ; même ordre GPU. Aucun wait CPU
   ajouté par image. `partition_stream_` mémorise le flux de la fin directe et
   est drainé à la destruction/fin d'essai, y compris si le graphe avait été
   refusé. Le test de chargement passe par la recette candidate puis draine
   l'encodeur ordinaire et les captures avant la destruction de Scratch.

Borne **conditionnelle** pour cette recette : 2 entrées × 2 emplacements ×
`{0, warm_blocks_}` = au plus 8 clés du corps dans une génération stable,
au plus 4 dans cette ABBA (`--rife-warm` absent, défaut off). Chaque bloc a une
occurrence par corps ; encodeur ≤6 bindings (2 entrées × A:slot0, B:slot1,
B:slot0). Les générations/routes/flux/fenêtres L2 différentes peuvent déborder
temporairement : le registre existant conserve le repli et le cap physique.
Cela ne prouve pas la cardinalité d'un appelant arbitraire ni celle d'une route
hybride. Le journal ajouté affiche les clés présentes de dernière génération,
le travail d'encodage et les compteurs du sous-registre encodeur.

L'autre challenger, table device input+encode_a/b by-value avant replay, peut
réduire le corps à 1/2 clés et permettre une fin indirecte dans la capture. Mais
il exige de modifier la colle/finish et de mesurer le trafic supplémentaire ;
pas nécessaire pour viser ≤8 dans la recette actuelle. Capturer les seuls blocs
individuellement supprimerait aussi les clés de colle mais multiplie les
lancements hôte, à ne retenir que si Nsight et ABBA l'établissent. Aucun changement
de seuil, de modèle, de cache des plans ou de route native ; pas de promotion.

## Preuves préparées

- `--debug --no-rife-native --rife-partitioned-graphs` ; bit 18 de capacité
  optionnelle, pas de changement de disposition ABI. Refus explicite du module
  ancien et des combinaisons `--rife-native`/`--no-fused-graphs`.
- Test caché `[.rife_partitioned]` : exactement les mêmes plans RIFE422 image et
  flot/masque, sorties rotatives indépendantes des 2 entrées, canaris 0xFFFF dans
  la sortie cible et une sortie voisine, comparaison FP16 bit à bit contre la
  chaîne monolithique, Neither/Both/Second, modification de t, reprises à chaud
  et refus de forme, fenêtre L2 on/off, SPAN au milieu, compteurs de replays et
  aucune préparation refusée. Puis relancer `[.rife_fused]` et `[.trt_capsules]`.
  Les TU de fixtures qui incluent les classes privées modifiées doivent être
  recompilées ; le module antérieur n'est pas compatible avec leurs inlines.
- CPU : parsing opt-in/combinaisons, négation de capacité sur module ancien.
  Pas de compilation effectuée durant les bancs du parent.

## Qualification restante, arrêt

Une fois compilé et le test exact vert : même binaire/module/plans/vidéo pour
A (chaîne monolithique, option absente) et B (option seule en plus). Profil prêt
en cache-only pour chacune, 2 chauffes distinctes puis ABBA 20 s ×4 (préférer
2 tours si résultat proche), même PTS, cadence, thermique et paramètres de
`nvidia_rife_capsules_abba.py`. Actualiser le wrapper pour ne pas faire passer les
deux bras par l'option. Contrôle A de même recette face à la série précédente,
puis B face à A et à l'ancien module 9482 sans confondre conformité et vitesse.

Attendu discriminant : ≤4 clés bloc en génération stable, zéro préparation
refusée après chauffe, replays majoritaires, p95 meilleur que B2, pas de perte
GPU/présentation additionnelle. Le compteur de capture comprend le chargement
et transitions ; distinguer fin de génération et total de la séance. Si la
parité échoue, arrêt. Si l'option enchaîne encore des refus, mesurer distribution
des clés/transition d'arène ; une table device chiffrée devient pertinente. Si
les replays reviennent mais le p95 ou les pertes ne gagnent pas (ou débit baisse
au-delà de variabilité ABBA), chercher l'overhead encoder/finish via traces
node-level ; ne pas augmenter le cap ni promouvoir ce prototype sans gain réel.

