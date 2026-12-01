# Plaque de présentation distincte de SPAN — grade source

## Invariant et périmètre

À PTS, époque, recette, modèle et état antérieur identiques, une paire sans carte lit
les mêmes tenseurs sources et produit le même RIFE avec ou sans plaque. Les couleurs
de référence sont celles de la chaîne sans plaque (SPAN, puis grade source s'il est
actif). Ni la plaque présentée ni une autre sortie ne deviennent l'entrée de SPAN
par tuiles, du flot, du warp, de RIFE ou une clé de plaque. Une coupe, un seek, un
refus ou un changement de géométrie ne permettent aucun recyclage de présentation.

Le test `[plate_feedback]` prépare deux paires de vrai panoramique LK CPU et une
troisième paire sans carte sur `UpscaleStage`, via son backend factice. Il observe
les écritures de la plaque et la provenance effective des tenseurs lus par le warp
3→4, ainsi que l'égalité des PTS et des identités de source. La provenance n'est pas
une comparaison de pixels ; il faudra ensuite qualifier le vrai CUDA/Vulkan.
Écrit, non compilé à la date de ce rapport (build groupé en cours).

## Chemin candidat

1. `span_body()` écrit le tampon canonique de B. La capture de la clé (Refresh)
   lit cette sortie non gradée ; ne jamais faire de Use dessus.
2. Lors d'un Use, copier B canonique dans une seule texture FP16 de présentation,
   composer la plaque sur cette copie. Un échec de copie/composition ne touche
   pas le canonique. État de présentation validé seulement après succès, lié à
   l'identité/époque/recette de B ; invalidé avant l'arrivée de toute source et à
   tout reset/repli. La réutilisation SPAN d'une tenue ne valide pas une plaque
   pour un nouveau PTS ; elle ne réécrit pas le canonique.
3. Si le grade source est actif, grader B canonique puis sa copie avec **la même
   recette et le même état temporel antérieur** (voir ci-dessous). Sinon les deux
   restent dans le domaine non gradé ; le grade écran conserve son comportement.
4. `produce_source` seul choisit la copie présentable ou B canonique ; les warps,
   l'analyse, les caches et l'interpolation de toutes les paires lisent uniquement
   le canonique. La copie devient éligible à réécriture seulement après la dernière
   lecture par l'écriture du slot (ou une dépendance GPU équivalente prouvée). Pas
   de partage avec un `middle_out` encore consommé, pas d'hypothèse implicite sur
   la synchronisation des voies.

Avec ce contrat, la plaque ne corrige **pas** en elle-même les intermédiaires ;
le problème de calques/raccord uniforme est distinct. Une alternance visuelle entre
source plaquée et intermédiaire non plaqué reste donc possible. La nouvelle porte
visuelle ne doit pas être confondue avec l'invariant de non-contamination.

## Pourquoi un appel double naïf au grade ne convient pas

Preuves dans le code : `PlaceboSourceGrader::grade` (`src/app/play/placebo_source_grade.cpp`)
lit `share_->get()` et applique `follow(state)` puis `follow_effects(source)` à
chaque invocation. Celui-ci avance `effects_.source`, met à jour le tally et note
le masque au PTS exact. L'interface `SourceGrader::grade()` n'offre aucun snapshot
ou mode replay. Plus bas, le hook `src/render/shaders/anime-hdr-anime/2-area.hook`
stocke `history[32768]` et **l'écrit lors de chaque rendu**. La formule de
lissage dépend de `video_fps`. Deux rendus au même PTS modifient donc deux fois
l'état, même si les paramètres et le masque CPU sont copiés à l'identique. Garder
l'état UI seul est insuffisant ; la carte locale lissée de la source suivante
changerait aussi. Le peak detection libplacebo est documenté dans l'en-tête local
`renderer.h` comme inactif sur le SDR en entrée ; vérifier la couleur effective et
les autres états du renderer dans un test intégré (pas une supposition de parité).

## Proposition de contrat dual-render

Option ciblée à qualifier, non implémentée : une méthode synchrone logique
`grade_source(ops, canonical, optional_presentation, debanded, exact_source)`.
Un seul snapshot `SourceGradeState` et un seul `follow_effects` pour ce PTS ;
retour séparé de l'état gradé du canonique et du statut de la copie. Pas de copie
si pas de grade, pas de double historique, pas de changement de signature du
chemin normal si l'implémentation opte pour une extension plutôt qu'un remplacement.

Pour le hook de zone, ajouter un mode interne (pas un réglage persistant) :

- `Advance` : sémantique actuelle, sans écriture de snapshot temporaire.
- `AdvanceCapture` : pour chaque texel, sauvegarder `kept = history[idx]` dans
  `previous[idx]`, puis appliquer exactement le calcul actuel et écrire
  `history[idx]`. B canonique seul fait avancer l'état de la vraie source.
- `Replay` : relire `previous[idx]`, appliquer le même calcul avec la mesure
  locale de B plaqué, n'écrire ni `history` ni `previous`. Le rendu de présentation
  part du même état antérieur que le canonique ; il ne devient pas l'historique
  de la prochaine source. Le statut et le masque de rendu sont les mêmes, les
  mesures locales peuvent être différentes car les pixels présentés le sont.

Le renderer doit restaurer `Advance` même après refus. Le mode Replay n'est admis
qu'après un Capture réussi de la même forme et de la même source, sans rendre une
autre image entre les deux. Réutiliser les deux slots de grade et leurs valeurs
de sémaphore croissantes ; ne pas interrompre un transfert en vol. Le résultat
canonique réussi reste valable si le second rendu est refusé ; présenter le
canonique sans plaque (si la chaîne de transfert est compromise, appliquer les
replis backend existants). Si la recette n'exige pas de grade avant le warp, aucune
évolution du masque/historique, et les deux copies restent non gradées. Un grade
source refusé conserve le repli écran et n'autorise pas une présentation partielle.

**Repli provisoire acceptable** : si ce contrat n'est pas qualifié, ne présenter
aucune plaque en présence d'un `SourceGrader` non compatible. Garder le grade
utilisateur, RIFE et les autres options. Ce repli n'est pas une qualification de
la plaque HDR. Le challenger séparé `--grade-at-screen` évite deux grades source,
mais il change volontairement l'ordre grade/warp ; l'image et la cadence doivent
être qualifiées à PTS exacts sur le corpus HDR avant toute décision produit.

## Porte de preuve et coût

Avant code : test de provenance `[plate_feedback]` RED/GREEN avec véritable Use.
Ajouter l'observation du slot de présentation exact au PTS 3 (un tampon plaqué
est effectivement présenté), afin qu'un candidat qui ne fait que désactiver la
plaque ne passe pas. Le test est conservé avec la variante grade :

1. FakeGrader avec recette changeante à chaque snapshot et compteur temporel :
   quatre sources ON/OFF → même ordre/état canonique, quatre évolutions du grade,
   une replay sur la troisième, même état antérieur/masque. La sortie de B plaquée
   est la seule qui diffère. Sans carte 3→4, aucune contamination de l'entrée ni
   changement du statut `RingFrame::graded` ou des PTS à l'intermédiaire.
2. Vrai shader grade, images A/B/C de faible luminance, D coupe et E seek :
   canonique séquentiel ON/OFF bit-identique (ou parité numérique justifiée par
   le vrai renderer), B présentée identique à une exécution indépendante repartant
   du même préfixe A et remplaçant B par B plaquée. C canonique ON=OFF tranche la
   non-évolution d'historique par le rendu B' ; B' depuis l'état déjà avancé doit
   échouer comme contrôle négatif. Forcer le refus Replay, la reconfiguration,
   la perte de carte et une source non présentée. Tester aussi le grade devenu
   inactif puis réactivé, l'effet local et le changement de look au voisin PTS.
3. GPU réel : mêmes PTS sur `lumieres`, Nia E7 21:05–21:09 et plan négatif avec
   parallaxe/acteur. Comparer ring exact, clips en mouvement (OFF/ON/repli),
   couverture et raccord, aucun effet fantôme. Chronométrer la chaîne combinée
   par passes isolées puis ABBA, pas une extrapolation du microbanc.

À 2560×1440, une texture 3×FP16 = 22,118,400 octets (21,09 MiB). Le snapshot
`previous[32768]` ajoute 128 KiB par instance de grade concernée. La copie ajoute
44,24 Mo de trafic logique lecture+écriture par Use. Une seconde passe de grade
lit/écrit à minima le planar et deux fois les textures RGBA16 du ring :
écriture+relecture du ring ≈103,22 Mo, rendu entrée/sortie ≈58,98 Mo (hors shader,
texture de plaque, accès caches et synchronisation). Ensemble copie+grade :
≈206,44 Mo par Use, ≈4,95 Go/s à 24 Use/s, **pas une mesure DRAM**, ni une preuve
de coût en ms. Les sources sans Use doivent rester sur le chemin normal sans copie
ni rendu supplémentaire. Une seule copie peut être suffisante si les durées de
vie interop sont démontrées ; sinon prévoir un slot supplémentaire ou une
synchronisation mesurée plutôt qu'un écrasement.

## Correctif provisoire — 29 novembre

RED réel confirmé sur le chemin `UpscaleStage` avant correctif : 29 assertions,
27 passent et 2 échouent exactement à `left_plated=true` et `actual != off` pour
le warp 3→4 sans carte. Ce n'est pas un effet déduit de métriques de qualité.

Implémentation après RED : `LayerStage::after_span` capture uniquement la clé
raw ou l'éligibilité de la source fraîche. `produce_source` choisit seul la
présentation via `source_for_presentation`, qui copie puis compose sur une texture
dédiée, allouée paresseusement au premier Use affiché. Écritures et lecture du
slot sont sur la même voie Upscale (et ordonnées sur les mêmes handles par CUDA).
La présentation est invalidée à chaque arrivée/rupture/allocation ; la source
tenue ou sautée ne valide pas de nouvelle présentation. Un refus de tampon ou
de copie/composition éteint la plaque sans muter le canonique ni désactiver les
calques indépendants. L'indicateur de cache `SpanReuse::plated` devient sans objet
et a été retiré ; le grade garde sa copie canonique avant réécriture.

Le grade source **effectivement** appliqué (ou refusé pour cette source) supprime
l'éligibilité à une plaque, avec un journal unique et un compte de synthèse
`sources sans plaque sous le grade source`. Un grader installé mais inactif,
notamment en SDR, ne la supprime pas. `--grade-at-screen` garde la présentation
éligible. Ce choix conserve ordre et historique du grade ; le replay à deux
sorties reste la proposition non implémentée ci-dessus. Il est donc insuffisant
pour revendiquer une plaque HDR préwarp qualifiée.

Le test a été renforcé : pour le grade écran/inactif, la copie plaquée de la
source 3 est effectivement lue par `write_ring` (slot et signal exacts), puis le
RIFE lit la source 3 canonique. En grade actif/refusé, aucun slot plaqué et même
suite d'appels et métadonnées de grade qu'OFF. Les tests LayerStage vérifient
copie distincte, réutilisation d'une présentation de la même source, aucune
réutilisation de l'ancienne présentation avant SPAN, refus grade ou perte de
carte, et nouvelle allocation. Code écrit et formaté ; GREEN et GPU à confirmer
dans le build commun. Ni qualification visuelle du grillage ni promotion.
## Résultat CPU après corrections de sûreté du 29/11

Le vrai test `UpscaleStage` `[plate_feedback]` (quatre modes : écran, grader inactif, actif, refus avant écriture) est vert : **192 assertions**, source 3 effectivement présentée avec plaque en SDR/grade écran, fallback 3→4 lit les sources SPAN canoniques, PTS et métadonnées contrôlés. Le groupe `[layers]` 15 cas/950 assertions et la suite complète `[app][stage]` 110 cas/2 765 assertions sont verts. En préwarp actif, plaque demeure en repli explicite sans contamination ; le replay de l'historique du grade n'est pas encore implémenté. Ces preuves CPU ne valident pas la continuité visuelle ou les performances ; séquences réelles après rebuild Release indispensables.
