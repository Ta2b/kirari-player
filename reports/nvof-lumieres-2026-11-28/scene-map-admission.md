# Diagnostic d'admission d'une carte NVOF exacte (29/11)

**Essai opt-in, pas une décision produit ni une garantie temps réel.** Aucun nouveau GPU, aucune compilation
Release, aucun changement d'ordre du grade ni des comportements par défaut. Les tests CPU intégrés et le
passage réel restent à faire par le détenteur du banc.

## Pourquoi cet essai

Les campagnes de grade avant warp et de grade final ont chacune une première divergence de **disponibilité
de la vraie paire**, dans une zone hors pulse : contrôle préwarp PTS 1 772 500 µs, témoin lumineux écran PTS
1 272 000 µs (`/tmp/kirari-grade-order-{prewarp,screen}-20261129/trace-{control,bright}.json`). La carte est
relue côté base et trop tard côté guidé, d'où une composition différente au même PTS. Ce n'est pas une
preuve de fuite du masque écran, ni une preuve qu'attendre réparerait les scènes réelles.

`UpscaleStage::outputs()` fixe d'abord la grille et mesure la paire, puis `scene_pair()` demande sa carte à
`SceneMap::for_pair()`. La lecture courante est non bloquante. Une paire exacte encore pending est comptée
trop tard immédiatement ; si ses tuiles arrivent avant la caméra affinée, `settle()` peut la publier avec
la caméra NVOF brute. Une paire non lancée (`busy`, notamment) ne peut pas être récupérée par une attente.
La décision a lieu **avant** l'acquisition du moindre slot de sortie (`RingStage::emit` appelle `outputs`
avant `fate`, `next_free_slot`, `produce`). Elle peut néanmoins consommer du temps du producteur et rendre
la chaîne moins capable de remplir l'anneau ; absence de slot retenu ne veut pas dire coût nul.

## Diagnostic implémenté

- `--debug --scene-map-wait-us=N` : valeur entière de 0 à 5 000 µs, défaut 0, pas de réglage persistant.
  Sans `--debug`, refus. Aucun mécanisme n'est activé implicitement.
- Le budget est calculé à l'appel, après les mesures de la paire : plus petit PTS de la grille déjà décidée
  (même un instant de tête déjà jugé tardif) ou PTS de la source seule. En temps hôte, réserve :
  `max(span_source / rate, service_Rapide_si_mesuré) + médiane_soumission→prêt + 1 ms`.
  Le budget est au plus la différence positive entre le délai de cet instant et la réserve, lui-même
  plafonné par N. Horloge invalide, ancienne époque, rate non fini ou nul, PTS/span inconnus, retard non
  mesuré, coupe, source corrompue, recette invalidée ou carte inactive : aucune attente. Un export sans
  horloge maître ne change pas de comportement.
- `for_pair` ne retarde sa décision que si le ticket **de cette paire** (left/right/epoch déjà en file)
  existe encore après le premier poll. Les relectures optiques restent non bloquantes, l'ordre des cartes
  antérieures est respecté ; un premier sondage supplémentaire, puis sommeil maximal de 100 µs entre deux
  sondages, jusqu'au cutoff monotone. Dès que la vraie carte est relue, le poll s'arrête sur elle, sans
  laisser une éventuelle carte suivante l'écraser. Ticket absent, périmé ou backend refusé : arrêt, aucune
  carte voisine substituée. Si seuls les tiles sont prêts à expiration, `settle` conserve le repli historique
  de caméra NVOF brute. Le mode ne garantit pas un secondaire local/roundtrip prêt à son échéance.
- Une ligne `admission carte exacte (essai)` par paire : époque, A/B et leurs PTS, ticket, budget accordé
  / demandé et raison, attente hôte ajoutée, durée d'admission avant consultation roundtrip éventuelle,
  nombre de sondages, expiration et résultat (relue/absente/trop-tard/inactive/etc.). L'attente additionnelle
  est incluse dans le lead mesuré par l'Auto. Aucun changement des PTS prévus ni du nombre d'instants de la
  grille. Les compteurs usuels de cartes tardives et d'instants calculés/jetés trop tard restent lisibles.

### Prudence sur la réserve

La réserve est une **prédiction conservatrice**, non une borne de pire cas : la médiane de latence n'est
pas un quantile haut, elle peut dater d'avant un seek ; le pilote, les lectures/affinages hôtes, une
notification de changement d'horloge et l'ordonnanceur ne sont pas préemptibles par cette boucle. Le délai
peut donc dépasser N. Le journal sépare le temps passé et le budget ; toute expiration ou dépassement ne
constitue pas une permission de publier une carte voisine. L'option n'est pas une correction de production.

Sur Nia ×7/165, la chaîne RIFE a 8 slots (`ring_depth` pour facteur ≥5), une source à 23,976 i/s donne un
span 41,708 ms et un instant ×7 de 5,958 ms. Une avance théorique typique de 8–9 instants correspond à
47,7–53,6 ms (phase/slot actuel non fixés), donc seulement ~5–11 ms avant retranchement de la médiane
soumission→prêt et le plafond 5 ms. Il est plausible que le budget réel soit très souvent nul. Le passage
historique Nia `captures-propres-v1/interpolations/01-off/lecture.log` mesure 143 i/s en mouvement, 78 pertes
GPU, quatre cartes non lancées et quatre tardives, 584 attentes de slot : marge réelle probablement faible.
Ce journal n'a toutefois pas mesuré la marge de la nouvelle règle par paire ; il ne permet pas d'en déduire
une fraction nulle. Le p95 de retard de présentation n'est pas la médiane `FrameLatency` utilisée ici.

## Vérification et protocole de reprise

Tests Catch2 ajoutés : `[scene_wait]` (budget, vitesse et refus de données inconnues, exact ticket pending
récupéré au retry, époque différente et voisin absent), `[options]` (0..5ms, entier strict, debug seulement).
L'ancienne API n'exprimait pas un délai d'admission : pas de RED runtime intégré revendiqué, tests écrits
avant l'implémentation. Smoke CPU isolé du vrai `scene_map_wait.h`, C++23 et `-Wall -Wextra -Werror
-Wno-missing-field-initializers` : exit0, budgets `5000 1500 0 0 0 0 0 2000 0 0` (rate 1/2, horloge
arrêtée/infinie, PTS/latence/époque inconnus). `g++ -fsyntax-only` sur `scene_map.cpp` avec ces flags : exit0.
`clang-format-20` et `git diff --check` passent. Les deux fichiers proches de la limite restent à 790 et 798
lignes. Les tests Catch2 et le rebuild Release groupé restent séparément à exécuter.

Sur le nouveau binaire Release, commencer par les deux fixtures pulse/contrôle et les quatre recettes HDR
déjà rouges, options et profil chaud identiques. Pour chaque mode, comparer `--scene-map-wait-us=0` à 5000
à facteur fixe, `--trace-scene-layers`, collecte vidéo seule, même PTS/IDs/fractions exacts. Puis répéter
sur Nia au même segment, ×7/165, et au moins une cadence plus basse (par exemple ×2/60), sans extrapoler
la réussite d'une cadence à l'autre. Un test export sans échéance serait un autre diagnostic explicite,
pas le mode de lecture ci-dessus.

Pour chaque paire, rapprocher le résultat et son ticket des traces de composition et des PTS effectivement
présentés. Compter budget accordé >0 / toutes paires, raisons de refus, sondages effectifs, expirations,
target pending qui finit attaché avec réessai, carte manquante/non lancée, pertes. **Attaché après sondage
ne signifie pas nécessairement sauvé d'une absence de carte** : le flot pouvait déjà être prêt et seule la
caméra affinée attendue. L'ablation 0/5000 sur le même tuple et le détail de caméra/traces distinguent ces
cas. Si les paires où le décor diverge n'obtiennent jamais de budget, essai non concluant et non preuve que
la carte ne peut aider. Ne pas contourner la réserve par défaut ; un rejeu hors temps réel serait le témoin
de discrimination suivant.

Quantiles p50/p95/p99 de budget, attente et admission, nombre de dépassements de budget (inclut le travail
non bloquant), tardifs/absents/attachés avant/après, premières paires divergentes et contenu trace. Examiner
les vidéos continues à PTS égaux et les masques/plaque/affine ; si la vraie admission concorde mais le décor
reste altéré, la segmentation et la composition restent à traiter. Le chrono formel doit être séparé
des snapshots/traces (ABBA, même binaire et option hors trace, présentations confirmées, p95/p99 de service,
latence, pertes et échéances). Le diagnostic lui-même a une journalisation qui peut déplacer l'échéance :
son chrono est descriptif, pas une décision de promotion. Le mode strict reste inchangé.
