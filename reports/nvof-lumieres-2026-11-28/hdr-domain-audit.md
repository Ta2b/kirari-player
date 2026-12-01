# Revue HDR / NVOF après le retour utilisateur (29/11)

Base : `198ac94c` avec le chantier local non construit. Les défauts statiques ci-dessous sont distincts de la
porte intégrée rouge des lueurs. Aucun GPU, nouveau rendu d'épisode ou mesure de débit n'a été lancé durant
cette revue ; les bancs SPAN ont la priorité sur la carte.

## Périmètre et état connu

- Guide seul (écran et avant warp avec SPAN) : porte du pulse synthétique passée, pas une qualification
  des épisodes réels, des autres mouvements ni de la chaîne avec calques/plaque. Celle-ci reste rouge ;
  le signal spatial persistant et les cartes manquantes soutiennent une hypothèse géométrique, pas une
  attribution au seul guide. Voir [après-lueur](afterglow.md) et [preuve intégrée](prewarp-integrated-diagnostic.md).
- Le guide vrai B est construit sur la matière de travail avant grade/SPAN, par éclaircie positive actuelle
  après compensation caméra. Il est projeté en B ; sans carte ou preuve actuelle, le sûr est supprimé.
  Une tenue de même SourceId contiguë conserve la preuve, pas une identité de luma. `EffectBook` est borné
  et les sources demandent époque/PTS/ID ; les synthèses écran vérifient aussi les deux IDs et la fraction.
- Le grade avant warp, à l'inverse, incruste son résultat **dans le tenseur SPAN** de chaque source.
  Dans ce chemin, TemporalFix → SPAN → plaque → grade PQ → warp/calques → écran. Les mesures et RIFE
  voient encore le RGB de travail SDR. Les opérations photométriques des calques après le grade, lorsqu'elles
  en lisent, ne sont pas prouvées équivalentes dans ce domaine. Le diagnostic `--grade-at-screen`, non
  qualifié sur les épisodes, garde le warp/calques en SDR et grade l'image finale.

## P1 : des données non compatibles peuvent être prises pour une synthèse HDR

1. `upscale_span.cpp::grade_spanned` remet le drapeau de **chaque** tampon à zéro et gradue en place.
   `PlaceboSourceGrader::grade` surveille `SourceGradeShare` à chaque appel : paramètres absents, sortie
   SDR, refus de passe ou de relire peuvent changer le résultat entre A et B. Le réglage de grade et la
   sortie peuvent changer en direct tandis que l'étage reste en avance. `pair_graded()` n'est que `A && B`.
   Lorsque A et B diffèrent, `upscale_motion.cpp` et `upscale_drba.cpp` soumettent quand même le warp.
   Si le résultat contient du PQ et du SDR, il est marqué non gradé (`upscale_stage.cpp::produce`) puis
   l'écran le considère comme SDR et peut le grader une seconde fois. Inversement, des sources proches
   peuvent reprendre un SPAN entier déjà PQ sur une source maintenant SDR (`reuses_span`).
2. `upscale_gmfss.cpp::run_gmfss_early` appelle `make_keys()` avant le slot. Selon la route, le premier
   `span_current()` se trouve seulement dans `interpolate_by_motion()` au slot. À `make_key()`, le
   `pair_graded()` peut donc lire **le drapeau de la précédente utilisation du tampon B**, pas B actuelle.
   Le premier mélange est particulièrement exposé ; aucune clé `GmfssKey` ne porte de domaine explicite.
   Si une clé n'est pas gradée, `interpolate_middle` peut la relire avec des sources PQ, voire la copier
   seule au PTS de la clé ; `produce` marquera pourtant la synthèse gradée. Si `grade` renvoie `false`
   sans refus sur une clé, le code n'examine pas cette valeur, seulement l'état de `expected`.
3. Un refus de `read_ring` n'est **pas une preuve de pixels SDR intacts**. Le backend TensorRT peut avoir
   enfilé `launch_read_rgba16` puis échouer seulement à `finish_slot` (signal sémaphore) ; `grade_spanned`
   désinstalle pourtant le grader et retourne succès avec le drapeau faux. La sortie du tenseur peut
   être modifiée ou sa disponibilité inconnue. La voie Vulkan/les refus d'ordre ont également besoin d'un
   contrat explicite. Ne pas relire ce tampon sur simple supposition de repli.
4. `PlaceboScreen::Impl::frame_color` attribue aux images déjà gradées **la cible de présentation actuelle**.
   Une image PQ calculée avant une transition HDR→SDR (file ou image gardée en pause) est donc interprétée
   dans le transfert SDR de la nouvelle cible. Sa couleur d'encodage n'est pas son écran de destination.
5. Le `SourceGradeShare` est détenu par l'écran, et ses paramètres sont publiés par `ready_grade()` à la
   présentation seulement. `player_run.cpp` renseigne la couleur source et la demande HDR avant `Pipeline::open`,
   mais installe `set_grade` après ; `Pipeline::open` lance déjà le thread de décodage vers l'étage GPU.
   `set_grade()` sélectionne le grade local mais ne publie pas cette recette au share. La première chaîne
   peut donc avoir des endpoints sans paramètres avant la première publication puis en recevoir, et une
   réouverture peut lisser/graduer les premières sources avec la matière et la recette de la **chaîne d'avant**.
   Le secteur à risque ne suppose pas une intervention manuelle au milieu du plan. Il faut publier une
   recette initiale fraîche et admissible à la nouvelle génération avant de démarrer le producteur, ou
   démarrer sans grade source tant que la recette courante n'est pas attestée, sans mélange lors de l'adoption.

**Ces mécanismes sont établis par chemin code, pas encore reproduits sur le GPU, ni attribués avec certitude
aux bavures signalées dans un plan sans changement de réglage.** La clé GMFSS est indépendante d'un changement
de réglage visible. Ce mode est à distinguer de GMFSS union seul, qui ne suit pas le même chemin de clés.

### Contrat de sûreté et correctif réversible proposé

- Un résultat source/clé préparé porte son propriétaire (époque/ID/PTS, pour une clé paire et fraction),
  sa génération de matière, son domaine RGB **réel** et son état de validité. La décision de repli ne repose
  jamais sur l'ancien contenu d'un tampon physique. Le domaine d'encodage est immuable jusqu'à la prochaine
  écriture validée. Une alias SPAN de dessin tenu doit vérifier l'identité du cache et l'éligibilité du grade
  (pas juste la luma et l'ancien booléen). Le drapeau de composition ne dérive que des entrées réellement lues.
- Premier repli sans nouveau tampon : une paire A/B valide mais de domaines différents ne passe pas au warp,
  même si le flot a déjà été calculé. Répéter A au PTS de la grille jusqu'à B, annoté A/A, t=0, `repeated`,
  avec son vrai domaine/débandage. B reste publié normalement à son PTS si valide. C'est une interruption
  bornée du mouvement à une transition de grade, pas une désactivation utilisateur ni un changement de cadence.
  Le garde-fou doit précéder les consommateurs `blend`, `blend_poses`, warp direct ring, calques fusionnés,
  DRBA et GMFSS ; l'insérer à l'endroit où `span_current` a réellement produit B évite de déplacer toutes
  les inférences RIFE derrière SPAN sur les paires normales. Un tampon dont la relecture a pu être enfilée
  puis refusée n'est pas un B valide : propager le refus et reconstruire depuis la matière SDR, ou conserver
  la matière originale explicitement. Un simple booléen n'autorise aucune rétroconversion.
- Pour les clés hybrides, challenger minimal sans déplacer tout GMFSS : continuer de préparer le réseau et
  le SPAN SDR en avance, annoter `SDR / en attente de grade / PQ / invalide`, puis résoudre le domaine de la
  clé après la préparation effective des deux sources, **avant sa première utilisation**, une fois par clé.
  Si les endpoints sont tous SDR, la clé reste SDR. S'ils sont PQ, chacune des clés lues doit réellement être
  PQ ; refus/variation de la recette → abandonner la clé, reprendre RIFE entre les deux endpoints PQ valides
  si la route sait le faire, sinon répétition A au PTS courant. Ne pas ajouter une attente de host NVOF pour
  déduire le domaine. Le changement de placement du grade GMFSS peut déplacer un coût sur le chemin critique :
  mesurer seulement après la porte image. Alternative conservatrice : grade à l'écran pour **toute** la route
  hybride ; cette variante change l'ordre et le coût, à tester sans la promouvoir par anticipation.
- Le ring doit annoncer le RGB PQ réel lorsque déjà gradé, même si l'écran est désormais SDR. Le minimum est
  un espace PQ BT.2020 fixe sur ce chemin ; conserver en plus les métadonnées de sortie effectives du rendu
  source, via un contrat neutre `core::ColorInfo` ou équivalent, est préférable si le tone mapping les lit.
  Pas de type libplacebo importé dans core. Diagnostiquer aussi les variations de grade vivant (LUT, peak,
  KWin, débandage) et la durée des images en vol ; changer de contexte doit invalider les données appropriées.
- Le share de paramètres doit porter la génération de chaîne et un état explicitement publié après
  configuration de la matière et de la sortie. Réinitialiser les résumés de source à la même frontière,
  puisque leurs tuples époque/PTS/id peuvent aussi se répéter. Le nouvel étage ne doit jamais interpréter
  une publication de l'ancienne chaîne comme sa propre autorisation de grade.

Deux tests Catch2 `[grade_domain]` ont été construits : transition de grade dans les deux sens qui répète
réellement A avec le bon PTS et le bon domaine, et GMFSS hybride clés tôt ou au slot, toutes réellement
gradées lorsque les endpoints sont PQ. Le RED transition a produit sept assertions fausses (warp 1→2,
identité, répétition et grade), tandis que le cas GMFSS initial était déjà vert ; il ne prouvait pas la clé
préparée trop tôt. Le garde de paire est maintenant en place avant les consommateurs RIFE, poses, warp
direct, DRBA et GMFSS (la première construction groupée donne **52/52 assertions vertes** `[grade_domain]`).
Il conserve le vrai débandage du tampon A ; une B que DistilDRBA comptait montrer tôt est encore admissible
à son instant source. Il ne qualifie pas pour autant les pixels GPU ni la couleur des images en vol à l'écran.

Deux nouveaux témoins ont ensuite reproduit des défauts distincts sur backend factice :

- `[grade_key_domain]` : `SourceGrader::grade` retourne `false` uniquement pour les clés, avec sources PQ.
  RED exit42 (16/18), zéro répétition malgré trois clés refusées, en avance comme au slot.
- `[grade_readback]` : le grader retourne un refus non récupérable après écriture possiblement enfilée de B.
  RED exit42 (4/5), aucun refus remonté alors qu'attendu un (`reported.size()==0`).

Sources : `build/chantier-nvidia/nvof-grade-red-20261129.log`,
`nvof-key-green1-20261129.log`, `nvof-readback-green1-20261129.log` ; première construction GREEN1 exit0.
Les garde-fous correspondants sont préparés après ce RED : chaque clé garde son instant et son domaine
effectif (`grade_attempted`, `graded`), son grade est reporté à la première lecture lorsque B n'est pas prête,
les clés incompatibles ne sont pas lues (répétition A) ; un refus de relecture à contenu non prouvé est
propagé, `DeviceLost` est toujours fatal. Les pré-refus prouvant le RGB intact et `FormatUnsupported` sur
la relecture (garantie des implémentations Vulkan/CUDA et du défaut sans read_ring, vérifiées statiquement)
conservent le repli écran. GREEN2 (rebuild `87998`, exit0) : `[grade_domain],[grade_readback],[grade_key_domain]`
**4 cas / 79 assertions vertes**. Les tests ne prétendent pas avoir reproduit le cas d'ordonnancement d'une
clé réellement préparée avant B ; ils prouvent le refus de clé et le garde-fou de contenu.

Dernier lot préparé : `SourceGradeShare` ouvre une génération seulement après création réussie du ring ;
le retrait ou un échec l'invalide, réinitialise l'état et les notes, et toute écriture/lecture explicitement
attribuée à une génération non courante est ignorée. Le grader et les captures transmettent la génération
réelle de leur ring. Une recette n'est établie que lorsqu'une image de la génération courante arrive à
`ready_grade` (la cible vient d'être acquise) ; les tours d'interface sans image peuvent alors actualiser
les réglages vivants, mais ne peuvent pas amorcer le grade d'une nouvelle génération. Les premières sources
peuvent donc rester non gradées ; le garde de paire borne leur transition si le grade PQ devient admissible.
La publication source n'autorise désormais que le HDR10 PQ BT.2020 connu, hors source HDR native. Un
`RingFrame::graded` est interprété en PQ BT.2020, même vers une sortie SDR ; si la cible courante est encore
HDR10, ses métadonnées sont conservées comme avant, faute de métadonnées de grade effectivement inscrites
par image. Le transfert et les primaires ne sont plus déduits d'une cible SDR.

Tests-first `[grade_provenance]` ajoutés pour la génération (mêmes PTS/ID/époque, état et notes tardifs,
invalidation et nouvelle publication) et pour la couleur de la source déjà gradée vers cible SDR/ HDR10.
RED runtime n'était pas représentable avec l'ancienne interface (génération absente, `frame_color` privé
et simple choix sur la cible). Le défaut est établi par source statique ; nouvelle construction et exécution
de ces tests restent à effectuer, ainsi que la qualification GPU des transitions, relecture en pause et débit.

## Rupture de cycle : guide écran d'une autre génération de ring (corrigé)

L'époque/Pts/SourceId peuvent être réutilisés par une nouvelle chaîne. `EffectFollower::show()` testait la
génération seulement pour reconnaître la représentation exacte d'un slot ; la condition `same` de suivi
du masque omettait cette frontière. Dès lors, une nouvelle note neutre de même tuple peut être ignorée et
le masque sûr de l'autre chaîne persiste. Le rechargement d'un ring ne réinitialisait pas ce follower.

Le petit témoin CPU, sans GPU, appelle les vrais `effect_book.cpp` et `effect_mask.cpp` deux fois avec même
époque/PTS/SourceId et une note positive puis neutre, seules générations de ring distinctes. Résultats :

| Version | Retour `show` | Neutre | Sûr 1ère tuile | Exit |
|---|---:|---:|---:|---:|
| RED (code avant patch) | 0 | 0 | 0,632121 | 1 |
| GREEN (reset sur changement génération) | 1 | 1 | 0 | 0 |

Commande CPU minimale `g++ -std=c++23 -O0 -Isrc /tmp/kirari-effect-generation-red-green.cpp
src/app/play/effect_book.cpp src/render/effect_mask.cpp -o /tmp/kirari-effect-generation-{red,green}`,
exécutée séquentiellement durant la construction de plan autorisée ; les deux exécutables et le fichier
temporaire restent sous `/tmp`, le même test est dans `tests/unit/app/effect_book_test.cpp`.
`clang-format-20 --dry-run --Werror` et `git diff --check` passent. Test Catch2 intégré non compilé pendant
la campagne SPAN. Ceci ne prouve pas les bavures au sein d'un même plan, ni la stabilité temporelle HDR.

## Porte vidéo continue avant toute déclaration de fiabilité

1. Vérifier le nouveau binaire Release (SHA, modèle/plan, profil isolé, écran PQ effectif et journal de route).
   Reproduire les quatre passages du pulse mobile, guide OFF/ON, pulse/contrôle, grade avant/après warp,
   RIFE4.25 ×2 puis ×7 ; conserver SPAN, TFix et calques/plaque identiques par comparaison. Ajouter RIFE4.22,
   DistilDRBA et hybride GMFSS avec leurs routes attestées. Sur une ablation d'ordre, séparer les passages
   avec/sans calques/plaques et la disponibilité de cartes ; le guide doit rester positif pendant un pulse,
   le post-pulse et le contrôle ne doivent pas franchir les portes existantes (pas de baisse de seuil).
2. Générer pour les réels extraits Nia E07 à 1265s, SNK E01 autour de 220s et plusieurs épisodes du corpus
   comportant vrais éclairs, contour coloré isoluminant, pose tenue, mouvement souspixel, occultation, travelling
   multicouche, fondu, coupe, texture fine et bords irréguliers, des **séquences vidéo continues** de 8–20 s
   au lieu d'une mosaïque de PPM épars. Pré-roll identique suffisant pour réchauffer historique, aucune
   duplication/coupe ajoutée silencieusement, signal UI retiré (vidéo seule), timestamps de sortie collectés
   depuis le même passage et réellement alignés sur la grille. HDR PQ 10 bits (pas de capture SDR pour
   conclure sur HDR) et une sortie SDR dédiée ; FFprobe pour transfert/primaires/plage/PTS/durée. Examiner
   séparément les vidéos exportées sans deadline et les présentations réellement obtenues par la lecture.
   Une capture qui perturbe les deadlines doit le signaler et ne remplace pas la trace de présentation.
3. Pour chaque fenêtre : comparer OFF/OFF répétition déterministe, OFF/ON avec une **seule** option qui
   change (guide, calques, plaque, cache SPAN entier, tuiles, TemporalFix), et A/B interordre à trace de
   paire identique. Le même PTS dans deux processus ne suffit pas si le vrai `left/right@PTS+epoch`,
   fraction, couleur de sortie, grille, grade scope, identité plaque et carte effectivement relue diffèrent.
   Rapporter le nombre de PTS exacts communs, de trous et de captures répétées ; ne jamais utiliser une
   synthèse voisine ni un recalage spatial pour faire passer une porte. Pour la perception, jouer les
   séquences côte à côte en boucle à cadence native et ralenties ×1/4, puis inspecter les pires vrais et
   synthétiques, le halo et son extérieur. Faire clignoter le guide ON/OFF à PTS identique uniquement comme
   inspecteur de différence, pas comme preuve d'animation fidèle.
4. Segment négatif dédié : pulse éteint + nouveau objet qui occupe la même zone, même luma différente RGB,
   deux poses répétées avec une coupe franche, fondu clair / sombre, caméra rapide et parallax + masques
   manquants. Seek vers le même PTS dans un nouveau cycle, lecture jusqu'à EOF, retour HDR⇄SDR, pause et
   reprise, changement profil/grade, erreur simulée de carte et de grade, saturation ring. Le défaut qui
   apparaît seulement avec un contexte de présentation différent reste rouge. Comparer la trace horodatée
   et récupérer les images avant/après à PTS exact ; une seule image « jolie » ne peut pas qualifier le plan.
5. Décider la promotion par garde-fous de fidélité (aucune bavure visible à cadence native, aucune traîne
   d'un propriétaire précédent, contours/aplats/colorimétrie et métadonnées cohérents), puis seulement mesurer
   ABBA Release combiné sous verrou GPU suivant la recette de référence. P50/P95/P99 et présentation réelle,
   pas seulement les temps de soumission. Si la meilleure variante de fidélité manque le temps réel, rendre
   le compromis explicite au propriétaire plutôt que préserver silencieusement le défaut image.

## Qualification CPU du 29/11, après garde de provenance

Le build de tests complet a été reconstruit (`build/chantier-nvidia/tests-nvof-provenance-20261129.log`, exit0). Les filtres `[grade_provenance],[grade_domain],[grade_readback],[grade_key_domain]` : **6 cas, 97 assertions**, exit0 ; classements, refus de relecture, clé GMFSS, portée de génération et encodage PQ couverts. `[scene_map],[scene]` : 15/347 ; `[layers]` : 15/950 ; `[plate_feedback]` : 1/192 ; **`[app][stage]` complet 110 cas, 2 765 assertions**, exit0, logs `build/chantier-nvidia/nvof-*-20261129.log`. La première suite stage GREEN2 avait refusé 1 cas de plaque, car le faux grade de ce test utilisait désormais un refus non récupérable alors qu'il simulait aucune écriture ; la fixture déclare explicitement `recoverable=true`, sans affaiblir la garde de production. Les tests de provenance de nouvelle API sont tests-first, pas un RED runtime de l'ancienne API ; le défaut de portée et la couleur dynamique étaient établis statiquement. Ces tests isolés et d'étage ne qualifient pas le rendu visuel intégré ; rebuild Release et séquences continues restent nécessaires.

