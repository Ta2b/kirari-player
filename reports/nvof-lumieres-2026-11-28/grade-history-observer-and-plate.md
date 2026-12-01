# Grade temporel : plaque et instantané sans avance supplémentaire

29/11/2026 — revue statique, proposition à qualifier. Aucun nouveau défaut de
configuration, aucun rendu ni chronométrage GPU réalisé pour cette revue.

## Deux chemins qui partagent le même problème

La correction actuelle de la plaque sépare le SPAN canonique, les clés et les
entrées du warp du tampon de présentation. Elle supprime explicitement la plaque
lors d'un grade source effectivement appliqué (ou refusé). C'est un repli de
sûreté, pas le résultat final attendu ; voir
`reports/nvof-decor-20261128/suivi-local/plaque-grade-contrat.md`.

La composition plaque + grade ne commute pas, même pour un tampon brut intact :
le grade est non linéaire et temporel. `3-anime.hook` exploite la mesure locale,
la zone lissée, le contraste/chroma ainsi que le masque d'effet dans la décision
de montée et de gain. Le canal alpha temporaire contenant le masque est réutilisé
pour l'émission, et le tenseur gradé canonique stocke trois composantes. Une
correction d'éclats appliquée ensuite sur le RGB PQ ne peut donc pas être supposée
équivalente à activer le guide au sein du grade actuel. Une plaque brute
composée directement avec ce PQ serait en outre un mélange de domaines interdit.

Un autre consommateur du grade est déjà un observateur mutable dans le code :

- `placebo_screen.cpp::show` fait `ready_grade(request.frame)` et
  `follow_effects(request)` une fois ; il rend `compose`, ou `compose_kept` (qui
  peut relire une composition intégrant les sous-titres), ajoute l'UI, puis
  appelle `take_snapshot` avant la soumission à l'afficheur.
- `placebo_snapshot.cpp::save_snapshot` crée un nouvel espace RGBA16 pour
  `.pq.ppm` sur cible PQ, sinon RGBA8. Même avec `snapshot_filter.video_only`,
  il ne fait que retirer les overlays et omettre `draw_ui`. Il appelle encore
  **`compose(image, sdr)` sur le même renderer et le même Grade**. Le chemin
  `compose` pose les hooks lorsque le grade correspond à la cible et que le
  `RingFrame` n'est pas déjà gradé. Donc une capture vidéo seule PQ sous grade
  écran, ou SDR sous grade SDR écran, exécute encore le grade. En revanche,
  en `.ppm` SDR d'une sortie PQ, le grade PQ est volontairement sauté ; sur un
  `RingFrame::graded`, il est également sauté. Ne pas attribuer un second passage
  du hook à ces deux derniers cas.
- Le follower CPU et son tally ne sont pas rappelés par `save_snapshot`.
  L'API réelle `Grade` expose notamment `set_params`, `set_video_fps`,
  `set_effect_mask`, pas une méthode `update` qui serait invoquée par `compose`.
  Ce n'est donc pas une double évolution du masque CPU, mais du stockage GPU.
  `2-area.hook` conserve un SSBO `history[32768]` (128 KiB), lit `history[idx]`,
  lisse la mesure et écrit `history[idx] = value + 1.0` à chaque invocation.
  `compose_kept` évite ce travail seulement tant que sa clé demeure valable.
  Une recomposition de la même image (recette, taille ou sous-titres changés)
  peut aussi réexécuter le hook. Le temps GPU relevé par `compose` est remis à
  zéro à chaque invocation, y compris l'instantané ; ne pas confondre capture
  et mesure normale d'affichage.

La récurrence suffit à démontrer que l'observation n'est pas neutre en général.
À 24 i/s, `alpha = 1 - 0.7^(48/24) = 0.51`. Pour des mesures de zone A=.35,
B=.44, C=.41 (toutes sous la coupure de .12), après A, B puis C on obtient
.35, .3959, .403091. Avec A, B, **B relu**, puis C : .35, .3959, .418391,
.41411159, en arithmétique réelle sans l'arrondi du stockage +1. La différence
sur C est d'environ .011 PQ de *la carte de zone*, pas de la sortie écran.
Ce calcul est une preuve de non-idempotence de la récurrence, non une mesure
de pixels ni une preuve de bavure visible précise.

Il existe donc un facteur de confusion pour les comparatifs d'instantanés
`--grade-at-screen` passés avec grade écran et série de captures. Les traces
des cartes exactes tardives divergent réellement entre OFF/ON, ce constat reste
valable ; le rôle propre du second rendu doit être isolé avant de conclure sur
l'ordre de grade. Un rendu supplémentaire peut aussi modifier autre état/timing
libplacebo (dither, détecteur de pic en entrée PQ) : le hook n'est pas la seule
raison de préférer une observation sans nouveau rendu vidéo.

## Priorité : observation d'une composition déjà rendue

Ne plus présenter `save_snapshot` comme une lecture de l'écran : aujourd'hui
c'est un second rendu. Pour une option expérimentale **code écran vidéo seule**,
préférer cette voie courte, sans modifier l'ordre de grade :

1. Déterminer l'admission de la capture via `SnapshotFilter::accepts` sur le
   `RingFrame` exact **avant** sa composition. Ne pas déclencher une prise sur
   la prochaine image faute de correspondance ; référencer `(generation, epoch,
   slot/ready_value, pts, left, right, t_num/t_den)` et même cible/crop.
2. Si la composition existante est vidéo seule et effectivement lisible,
   observer ses pixels. `compose_kept` conserve normalement vidéo **et
   sous-titres** : il est interdit de la considérer systématiquement vidéo seule.
   Si la texture cible est `blit_src` et le chemin de transfert le permet,
   copier la vidéo *avant* overlays/UI. Ne pas demander une lecture directe à
   une surface swapchain sans cette capacité.
3. Sinon, pour une capture admise (et seulement pour elle), composer la vidéo
   une fois dans une texture propre de **même format, mapping, dimensions,
   représentation, couleur et crop** que la cible ; la copier sur la vraie
   cible puis dessiner sous-titres/OSD et UI séparément. Le chemin de composition
   gardée démontre déjà cette primitive de blit et d'overlays séparés ; vérifier
   ici les caps `RENDERABLE`, `BLITTABLE`, `HOST_READABLE`, `blit_dst`, ainsi
   que chaque catégorie d'overlay. La composition propre doit rester valide
   tant que la lecture GPU/CPU n'est pas achevée, même si le slot média se libère.
   Si un cache déjà composé n'a pas la version propre, ne pas le repeindre en
   mode Advance sous prétexte d'une capture : capture exacte indisponible ou
   Replay explicitement prouvé. Aucun coût de texture/lecture en l'absence de
   capture ; pas de modification permanente de la composited cache du lecteur.
4. Télécharger le propre résultat ; encoder le RGB selon le format réel (ordre
   `sample_order`, `host_bits`, profondeur effective, padding, endian et
   représentabilité). Refuser explicitement les formats non pris en charge.
   Une capture PPM16 d'un écran 10 bits contient des codes écran 10 bits élargis,
   **pas** les 16 bits du second rendu RGBA16 historique. La distinguer par un
   mode/journal/nom explicite, ne pas substituer silencieusement l'oracle des
   campagnes passées. Une capture HDR → SDR n'est pas non plus une observation
   des mêmes codes. Avec UI voulue, une capture du résultat final après UI
   est possible si les capacités de copie de cible le permettent ; ne pas
   remplacer le mode vidéo seule par le mode avec UI.

Cette voie ne fait pas de deuxième avance de la zone, mais l'équivalence du
premier rendu à celui normalement fait directement sur la cible n'est pas
automatique (dither, choix du scaler, format et chemin overlay). Comparer les
codes rendus avant/après avec même format et la présentation finale, et vérifier
contraste/chroma des sous-titres dans leur espace sur la cible. L'absence d'un
chemin de capture exact sur un GPU/OS est un refus de diagnostic, jamais un
motif pour modifier silencieusement l'image normale.

Au format packed 4 octets/px et 1280×720, une copie lecture+écriture ajoute
7,37 Mo logiques par capture, puis 3,69 Mo de readback + conversion PPM ; les
latences réelles et l'impact sur la carte NVOF exacte admise sont inconnus.
Le timing de lecture est distinct de l'absence de mutation du grade. Pas de
téléchargement ni de nouveau stream dans la voie de lecture sans capture.

## Si les 16 bits historiques ou le grade de la plaque doivent être rejoués

Un second calcul vidéo peut être légitime sur **une entrée différente** B'
(plaque compositée), ou sur une autre quantification (oracle RGBA16). Il ne doit
ni devenir l'histoire canonique de B, ni relire un masque/paramètre plus récent.
La transaction de grade par identité exacte conserve une seule recette, LUT,
cadence, couleur, guide et un état antérieur. L'extension de `SourceGrader`
proposée dans le rapport plaque reçoit canonique et présentation optionnelle :

- `Advance` : une seule vraie avance au PTS prévu ; chemin courant sans Replay.
- `AdvanceCapture` : garde dans `previous[idx]` **le code stocké** `kept`
  avant toute écriture dans `history[idx]` puis réalise la passe normale.
  Sauver les codes exacts (incluant le zéro non initialisé) évite un arrondi
  gratuit de l'encodage +1. Pas de lecture de `history` devenu B pour graduer B'.
- `ReplayPrevious` : refait la mesure de B' et sa même récurrence à partir de
  `previous[idx]`, **aucune écriture** ni dans `previous`, ni dans `history`.
  Un replay du même B est possible pour un observateur ; un simple
  `ReadCurrent` (relire `history−1`) perd déjà potentiellement de la précision
  sur le même B et ne couvre pas B' où la mesure locale change.

Le token autorisant Replay contient le propriétaire d'historique, génération,
époque, identité, PTS, dimensions/grille, domaine/recette, état de validité ;
aucun changement de source ou de recette entre Capture et Replay. Il expire à la
nouvelle avance ; une recomposition de taille, de recette ou un seek exige un
nouveau contrat d'état (repartir proprement si incompatible), pas une réutilisation
sur l'index de la grille précédente. Prévoir explicitement les coupes et retours
du grade, la coupure texel `.12` ne constitue pas un reset de scène. Une
capture demandée seulement après une composition déjà rendue peut échouer si
le token n'a pas été conservé ; conserver `previous` à chaque vraie avance est
une option mesurable, pas un préalable invisible. Une image re-présentée au même
PTS/identité dans le cache ne doit pas changer l'avance ; une nouvelle image de
lecture (même dessin, autre PTS) est distincte et garde la durée de lissage prévue.

L'option snapshot/replay doit aussi prouver l'indépendance des autres états du
renderer. Utiliser un renderer scratch avec les ressources de hook partagées
seulement si leur synchronisation et leur absence d'autres écritures sont
établies ; autrement faire un test sur le renderer même. Un save/restore du SSBO
en place implique deux copies, les barrières avant/après le rendu et leur ordre
sur la queue ; restaurer les floats CPU ne restaure pas l'état de tous les
autres traitements. Le mode shader read-only évite ce aller-retour, mais il
faut vérifier que libplacebo ordonne les écritures/lectures des deux dispatchs
et les mises à jour du paramètre de mode. Aucun `sleep`, aucune attente CPU
ajoutée sans dépendance démontrée ; validation Vulkan + timeline nécessaire.
Le détecteur de pic de libplacebo est documenté inactif sur entrée SDR dans
`/usr/include/libplacebo/renderer.h`, pas sur PQ déjà gradé ; ne pas généraliser
l'indépendance de tous les états à cette seconde voie.

Dans le SPAN préwarp, la copie B' doit partir du SDR canonique **avant** que B
soit gradé in-place. La voie la plus simple à tester prépare B' seulement sur un
Use frais, puis transaction B→B' avec un seul `follow_effects`, une seule avance
canonique et statut distinct de la copie gradée. Le tampon B' devient présentable
uniquement après réussite Replay dans le domaine réel de B. `produce_source` seul
le choisit ; RIFE/GMFSS/TemporalFix et les clés conservent B canonique. Si faute de
slot B n'est jamais présenté, la préparation de B' peut coûter inutilement ; un
Replay tardif est une alternative, uniquement si le tampon brut ET le token sont
encore valides lorsque le slot est pris. Ne pas garder des copies permanentes de
toutes les extrémités pour optimiser a priori. Échec Replay recoverable avant
mutation de B' → présenter B canonique ; refus post-écriture d'une copie rend la
copie invalide ; `DeviceLost` ou interop fatale garde le repli backend existant.
Garder le statut `RingFrame::graded` attaché aux pixels choisis, PQ BT.2020 si
gradés, RGBA/PTS/source exacts, aucune publication d'une SDR étiquetée PQ.

La clé synthétique GMFSS a maintenant un garde de domaine mais ses appels au
grade restent à examiner : le masque CPU transitoire ne fait pas avancer le
follower, le hook GPU actuel peut néanmoins muter `history`. Ne pas réutiliser un
token B sans preuve du rôle/temps exact de la clé ; proposer un état/replay
explicite séparé et tester canonique A→B→C avec/sans cette clé. C'est une hypothèse
d'impact, la présence d'écriture par rendu est prouvée statiquement.

## Challenger : grade après la géométrie

| Voie | Contrat qualité | Coût à mesurer |
|---|---|---|
| Préwarp + Replay de plaque | préserve le grade canonique actuel ; B' est gradé depuis le même passé | 1 grade par source + 1 par Use ; copies, interop supplémentaire ; les intermédiaires ne bénéficient pas automatiquement de la plaque |
| Grade écran après composition SDR (diagnostic existant) | plaque et synthèses passent dans un seul grade final du vrai PTS ; toutes les entrées géométriques restent SDR ; ordre grade/warp différent | grade par nouvelle image vidéo (×7 à 23,976 ≈167,83/s au lieu de 23,976/s), à une autre résolution/cible ; peut saturer ou au contraire réduire la charge source/ring |
| Split base artistique + guide tardif | demande de redéfinir/exposer mesure locale, zone, paramètres de gain/chroma et masques cohérents après warp ; non équivalent à l'existant | maps/canaux supplémentaires, recoloration par synthèse, invalidations ; challenger de recherche, pas correction minimale |

Le meilleur challenger de simplicité est le grade final : il ne demande pas le
Replay de plaque en préwarp. Le meilleur contre-argument est qu'un warp des
pixels gradés peut préserver mieux certaines émissions et qu'un grade à chaque
synthèse peut amplifier scintillement et charge ; les artefacts de géométrie ne
sont pas réparés par le grade final. Les comparatifs intégrés des deux ordres
rouges à cause de paires exactes admises différemment n'arbitrent pas cette
objection. Une qualification du grade final, avec observation non mutante et
admission comparable des cartes exactes, précède tout changement de défaut.

Le Replay préwarp à 2560×1440 implique le tampon FP16 planar 22,12 Mo et environ
206,44 Mo logiques copie+grade supplémentaire par Use (cf. rapport plaque, hors
shader/plaque/cache). À 3840×2160, ce calcul proportionnel vaut ≈464,49 Mo/Use
et ≈11,15 Go/s à 24 Use/s ; ce n'est ni une mesure DRAM, ni une latence. Le
snapshot GPU `previous` est 128 KiB alloués ; en grille 1/32 à 4K, ≈8160 floats
écrits pour une passe pleine (arrondis de grille à vérifier), ce n'est pas le
coût dominant du double grade. Aucun coût supplémentaire n'est supposé nul.

## Tests RED/GREEN à écrire avant le changement

**Priorité 0 — l'observateur rend le bon PTS sans avance.** Utiliser
`tests/unit/render/grade_gpu_support.h` et le helper `graded_image` dans deux
instances indépendantes de grade/renderer (ne pas appeler le helper `steady`
qui stabilise l'historique dans `grade_before_warp_test.cpp`). Mire A/B/C avec
zone sombre évoluant sous le seuil .12, émetteur/spark local et contraste
de fond. Commencer par faire varier le fond (par ex. de 20–30 à 35–50 nits) et
une bande claire stable (90–160 nits) ; calibrer la sensibilité de la fixture
sur les deux séquences de vrai shader :

- témoin sans observation A,B,C ; contrôle négatif A,B,**B deuxième rendu**,C.
  Exiger une différence mesurée reproductible sur C pour déclarer cette mire
  discriminante, sans inventer sa grandeur a priori. Conserver le résultat RED.
- mode proposé A,B,capture(B),capture(B),C ; les deux captures doivent porter
  le même token exact et les mêmes pixels que B (en mode code écran, comparer
  dans la quantification écran, pas à un autre format ; en Replay même format
  exiger une parité bit ou justifier les éventuels 1–2 codes observés avec
  la précision du renderer). C doit être identique au témoin A,B,C. Vérifier
  un compteur Advance distinct de celui des lectures, aucune mise à jour du
  follower/tally par observation, et une capture inadmissible ne lit rien.
- En chemin `PlaceboScreen`, faux renderer/texture ou point d'injection ciblé :
  une capture vidéo seule du même `RingFrame` ne doit pas rappeler `compose`
  mutable ; elle exclut UI/OSD/sous-titres mais ces derniers existent bien sur
  l'affichage normal. Avec copie de cible refusée, échec explicite et image
  normale non modifiée. Test RED du chemin réel, pas seulement test de fonction
  pure. Puis test GPU même format avec/sans capture ; inclure redessin/cache
  invalidé, même PTS, nouveau PTS, seek/génération et cible SDR/PQ. Le format
  historique RGBA16, si besoin de Replay, est une seconde classe de test.

**Priorité 1 — plaque + grade réellement présents.** Renforcer `[plate_feedback]`
au-delà des 192 assertions actuellement vertes (où le préwarp actif supprime la
plaque). Le FakeGrader change sa recette à chaque appel de suivi : exiger quatre
avances (quatre vraies sources OFF et ON), exactement une Replay de source 3,
même token et état antérieur, vrai slot 3 issu de la copie B' gradée, PTS/ID et
metadata PQ corrects. L'entrée et la sortie du warp sans carte 3→4 restent
canoniques, inchangées ON/OFF. Test RED car l'actuel grade supprime ce Use et
ne possède pas de Replay ; ne pas comptabiliser un RED runtime avant exécution.
Tests refus explicite, erreur fatale, saut de source, changement de recette,
coupe/seek, forme différente, slot précédent en vol et teardown.

Pour le shader, trois branches indépendantes : A→B→C ; A→B' pour la référence
plaquée ; A→B→Replay(B')→C. Vérifier B' contre la seconde branche et B/C contre
la première. Contrôle négatif B' calculé depuis le passé devenu B doit être
discriminant. Couvrir lueur qui disparaît, évolution douce et forte, lueur
guidée, résolutions et avec/sans LUT ; puis tester avec/sans gradage de clé GMFSS
et même état des vrais PTS. Une seule avance du follower CPU pour B ; le GPU
ne reçoit aucun état de la mauvaise génération.

**Priorité 2 — décision qualité/cadence.** Rendre le même extrait aux PTS source
et synthétiques exacts sur mire sans effet et bougie/allumage, Nia E7 21:05–21:09,
panorama/acteur, occlusion, coupe suivie de fond proche, et plan négatif. D'abord
chaîne ralentie/offline (carte exacte connue et confirmée par trace identique,
sans carte voisine) pour isoler l'ordre ; puis ABBA temps réel au même écran,
corpus, binaire Release, ×7/165 et 24, avec maps/late, slots, synthèses, répétitions
et p50/p95/p99. Examiner clips continus au tempo normal et ralentis, pas seulement
captures ; inclure raccord entre source plaquée et synthèse, absence de bavure
dans contrôles quiet, lueurs et noirs, et timing réel de l'observation.
Loguer rôle (Advance/Replay/Observe), token, raison de refus, domaine, PTS,
map exacte/late ; avec capture, séparer le coût GPU de l'affichage du readback
et de l'écriture disque. Une divergence de disponibilité de cartes doit rester
un résultat d'ordonnancement distinct d'une divergence de grade.

## Décision proposée, non acceptée

Corriger en premier la nature de l'observateur HDR pour retrouver un oracle
temporel neutre : capture propre au format réellement présenté lorsque les caps
le permettent ; refus diagnostique sinon. Ne pas écrire une variante shader avant
la mire discriminante. Si l'oracle RGBA16 ou le grade source + plaque est requis,
étendre ensuite la sémantique d'état antérieur par transaction Replay pure, avec
preuve GPU de l'ordre et du non-impact sur C. Maintenir le repli plaque sous
préwarp en attendant. Comparer grade final et préwarp+Replay au même périmètre de
qualité et de présentation ; pas de promotion d'ordre de grade sur ces seules
preuves statiques.
