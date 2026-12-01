# Nia — distinguer disponibilité, matériau et visibilité des calques secondaires

## Cause démontrée sur le dernier Release, à mêmes PTS

Campagne `/tmp/nia-motion-final-retry-20261129` : 167/167 instants exacts, même
source/identité/fractions/cache/recette ; trois retours A explicitement écartés
par Wayland (`presented_us=0`, IDs 164/169/244, PTS 1267808000/1267912500/
1269477000). La porte playback est rouge. Le clip FFV1 `composition-seule`
contient **toutes** les compositions exactes vérifiées sans perte, sans les
présenter comme pixels/retours de l'écran. Résolution 1280×720 physique, SPAN
interne 3840×2160, ×2 à écran 60 Hz. Aucun verdict sur le débit ×7 à 165 Hz.

Sur les 83 paires dans le plan 1266.557–1270.019 :

| Mesure exacte | A parallax OFF | B parallax ON |
|---|---:|---:|
| Carte primaire relue à sa paire | 83 | 83 |
| Primaire planifié et composé | 35 | 35 |
| Refus « décor hors du modèle de caméra » | 48 | 48 |
| Secondaire planifié et composé | 0 | 3 |
| Fusion primaire avec warp | 28 | 25 |

Les affines de la carte et les IDs exacts sont identiques pour les 83 paires.
Les 39 changements consécutifs d'éligibilité du primaire existent dans les deux
bras. B a six changements d'éligibilité secondaire : trois singletons isolés.
Les seuls trois hashes primaires et routes de composition qui divergent sont
ces trois paires, preuve `trace-pairs-diagnostic.json`. En revanche, le résumé B
sur l'ensemble de la lecture rapporte **106 affinages secondaires lancés,
106 relus/vérifiés, 4 cartes enrichies, 101 preuves relues après la décision**.
Un primaire prêt n'implique donc absolument pas un secondaire prêt. Le taux
101/106 est global (pas limité au seul intervalle des 83 paires).

| PTS synthétique | Part primaire A→B | Secondaire B | delta RGB moyen A/B plein cadre |
|---|---:|---:|---:|
| 1267120000 | 56,47→55,25 % | 17,21 % | 6,107 codes (p95 51) |
| 1267620500 | 58,87→57,55 % | 18,87 % | 8,246 codes (p95 71) |
| 1269122000 | 52,45→51,52 % | 22,84 % | 7,786 codes (p95 65) |

84/84 vraies sources A=B bit-identiques. Les 80 autres synthèses ont des petits
écarts de calcul (delta moyen médian 0,0112 code avec primaire, 0,0123 sans
calques ; maxima locaux jusqu'à 54) : ne pas attribuer toute différence
numérique à la seconde affine. Aux trois événements, le delta moyen du maxRGB
loin sur la grille gauche est 48,7/71,8/63,0 codes. Les six petits rectangles
intérieurs acteur choisis dans les endpoints communs ont maxRGB ≤1 : aucune
bavure du corps observée là, **pas** une preuve de silhouette complète. Sur
une bande grille près du bord gauche du personnage, delta moyen 0,12–0,15 code
(RIFE demeure quasi inchangé), à droite 2,9/10,1/9,1 (reprise partielle). Les
plis du motif restent près du personnage. `secondary-temporal-strip.png` et
`secondary-silhouette-strip.png` montrent les textures quand on passe de la
vraie source à la synthèse puis à la source suivante : trois flashes de grille
mouchetée en B, au milieu d'endpoints nets/identiques ; A présente également
des ondulations locales. La préférence visuelle ne peut pas être résumée à
« le second plan corrige la caméra ».

### Phase correcte, mélange incorrect

`nia-continuous-raccord.py` et `raccord-temporal-metrics.json` transportent la
ROI matière fixée auparavant (60:210, 570:670 à 1280) via le modèle local A brut
historique, indépendant des sorties ON/OFF, et lisent les vrais endpoints PPM.
Support du masque coarse historique A 100/100/94,2 % aux trois événements.
Modèle affichage/échantillonnage bilinéaire : **proxy**, non parité du tampon
interne SPAN ni vraie vérité du milieu. Les sources alignées, et leur moyenne
géométrique G, ont la grille régulière (corrélation périodique ≈0,98–0,987).

- Première/dernière phase G à zéro : OFF −0,278/−0,284/+0,240 de corrélation,
  ON +0,858/+0,854/+0,886. Phase OF souvent décalée d'environ une demi-période
  (4,44–4,94 px affichage ; ambiguïté du motif), ON au zéro sur les trois
  événements. Les voisins sans seconde affine reviennent à la phase RIFE.
- ON meilleur **relativement à la géométrie** : erreur moyenne maxRGB au G proxy
  87,4→24,8 / 90,1→25,6 / 58,4→20,1. Pourtant la puissance spatiale native
  >0,22 cycle/pixel augmente à ces seuls instants : 41,6→45,8 %,
  38,6→44,1 %, 37,9→41,2 %. Endpoints moyens 40,2/38,6/38,7 %. La périodicité
  OFF→ON varie .849→.854, .918→.852, .673→.868 : elle ne suffit pas à résumer
  l'image et l'alternance est mauvaise dans les deux cas.
- Les deux vrais endpoints transportés ne sont pas égaux pixel par pixel
  (fermeture maxRGB brute affichage moyenne 8,4–9,3, p95 27–30 codes ; ce n'est
  PAS la preuve basse échelle calibrée précédemment). Rejouer dans cette ROI
  le même `kY=clamp(1−(abs(Y(A')−Y(B'))−4)/8,0,1)`, sans changer les seuils,
  et `OFF+kY*(G−OFF)` donne 32,5–33,4 % d'alpha partiel, 15–17 % nul. Le delta
  de ce proxy corrèle au vrai delta ON-OFF **0,905 / 0,907 / 0,894**. L'erreur
  restante est attendue (grille m=1 optimiste, garde réelle avant rendu, modèle
  historique et non l'affine interne exacte). Le montage
  `raccord-material-proxy.png` montre visuellement le moucheté du vrai ON et du
  proxy micro-alpha, alors que G pur et les deux sources sont cohérents.

Conclusion mesurée : une phase géométrique utile existe, mais elle est injectée
intermittentement par un mélange spatialement variable. Le simple changement
de phase peut flasher même si le G est plus juste ; une garde locale qui crée
un damier de phases amplifie le problème. Ce constat ne valide pas la
sélection d'un rectangle de grille en produit.

## Audit du chemin actuel : pourquoi primaire et fusion changent

`LayerPlan::secondary_layers` crée une carte locale avec l'affine secondaire et
ses tuiles prouvées ; il ne transporte pas `roundtrip`/`roundtrip_photo_edge_a`
de la primaire (justement, leurs preuves sont liées à une autre affine). Il
garde les protections classe/sweep. `SceneSecondaryHistory`/`scene_secondary_verify`
vérifie déjà deux paires consécutives, écart de modèle et ancien masque transporté
au **centre** de tuile, plus texture/écart de luma sous LK. Ce n'est ni une
identité sémantique, ni une preuve de visibilité de chaque empreinte de filtre,
ni un test d'observabilité de phase. Ajouter arbitrairement « deux paires »
ne corrigerait pas ce qui manque.

Dans `plan_layer_planes`, si une tuile est revendiquée par deux affines, elle
sort toujours du secondaire ; si leurs mouvements diffèrent au-delà du garde
existant aux quatre coins, elle sort aussi du primaire (RIFE). Les 2040 tuiles
de grille expliquent les pertes primaires 25/27/19 tuiles et secondaires
retenues 351/385/466 dans les trois traces. L'affine primaire reste identique
et presque fixe ; l'autre est autour de 4,8 px de translation de travail,
avec cisaillement horizontal. Ce n'est pas une nouvelle estimation primaire.
`LayerStage::warp_pair` refuse la fusion si `secondary_` existe ; le RIFE est
alors produit puis les deux plans composés en séquence, primaire puis secondaire
(`compose_pair`). Une différence liée à la répartition des masques/fusion existe
donc aussi. À isoler avec un témoin **mêmes masques B, primaire seul non fusionné**
avant d'imputer chaque pixel du delta au seul secondaire.

La spec `kernels/spec/layers.h`, la référence `ref/layers.cpp` et le noyau CUDA
`gpu/cuda/backend/layer_sample.cuh` calculent exactement le même mélange :
`out + m*k*(G−out)`, `m=clamp(2*g−1)` issu des bits de grille et `kY` d'écart
des deux lumas avec les seuils 4/12. La garde à deux sources ne voit ni RGB
isoluminant, ni la phase incompatible de RIFE, ni une incohérence de composante
matériau. Les deux sources doivent être dans l'image pour que la différence
soit mesurée ; sinon `d=0` et la source restante est normalisée. Aucune carte
de visibilité par endpoint n'est lue pour les deux sources (le `source_grid`
sert à la plaque, une source). Les masques issus de la carte sont dans le
repère des tuiles de a et évalués à l'instant de sortie ; ce n'est pas une
preuve de propriété pixel projetée dans les deux endpoints. Pas de port Vulkan
de cette composition secondaire dans le code actuel. Ne pas changer cette
spec globalement sans qualifier le primaire, la plaque, l'export et le HDR.

## Chantier 1 — rendre l'admission secondaire exacte à l'échéance (diagnostic)

`SceneMap::for_pair` ne patiente pas actuellement sur le secondaire même avec
`--scene-map-wait-us` : sa boucle est bornée par `!attached_exact()` (primaire).
`finish()` vient de lancer le secondaire et interroge une seule fois, publie
latest primaire ; l'étage fixe ensuite `latest_decided_=true`. `poll_secondary`
ne publie qu'avant cette décision et pour les IDs/époque/plan exacts. Cela
explique les 101 preuves tardives malgré 83/83 primaires disponibles.

`secondary-wait-staging.patch` **non appliqué**, `git apply --check` OK : utiliser
uniquement le reste de la deadline du diagnostic existant pour interroger le
secondaire exact, pas d'attente d'un autre ticket, pas de nouvelle mesure ni
délai supplémentaire alloué. Champs de trace distincts (ticket raffinement,
attente/sondages/expiration, attaché/sans preuve/trop tard). Tests de la vraie
`SceneMap` avec fake backend qui rend l'affinage au deuxième take, timeout et
pas de réécriture après décision. RED/GREEN Catch à faire dans le build prévu ;
le patch n'a pas été compilé. Le délai observé peut évidemment augmenter dans
le budget, et le coût d'un poll/vérification hôte n'est pas une borne temps réel.

Mesurer sur la même Nia ×2 et un vrai test ×7 : secondaire lancé/relus/enrichi/
tardif **par paire exacte**, budget utilisé et retards/slots/p95. Pas de promotion
sur seul taux d'admission ; davantage de secondes affines avec le mélange
actuel pourrait aggraver le moucheté. Challenger architectural si le budget est
insuffisant : **amorcer l'affinage suivi de la seconde affine au lancement du
ticket de flux actuel**, comme pour le primaire suivi, à partir du dernier
modèle secondaire vérifié et d'une grille/recette/époque compatibles. Le modèle
antérieur n'est qu'une amorce, jamais une carte publiée ; vérifier sur les
pixels EXACTS de la paire en cours, appliquer coupes/occlusions/phase puis
publier. La découverte sans historique garde sa dépendance au primaire;
qualifier nombre de readbacks d'affinage en vol, concurrence du primaire et
coût GPU, ne pas supposer un deuxième slot gratuit.

## Chantier 2 — contrat du matériau cohérent, puis preuve de sa visibilité

**Le matériau n'est pas son masque de visibilité.** Candidat ciblé (hors produit)
pour le seul plan secondaire : une identité de matériau avec affine validée
et ancre/phase stable en coordonnées du plan, distincte de son occupation
instantanée. Attacher les identités à la source/époque/recette, pas au rang
primaire/secondaire qui peut changer. Le rendu d'une composante certifiée à
chaque t doit être **un seul transport de matériau** : soit G géométrique
avec deux lectures déjà de même phase et poids dépendant du seul t, soit une
ancre fixe/atlas si une preuve de phase/alias plus forte l'autorise. Ne pas
intercaler la phase RIFE par pixel. Le rendu qui dépend du temps de disponibilité
ou vote A/B différemment d'une paire à l'autre ne peut pas être uniforme.

Porte causale, en deux étapes séparées :

1. **Identité et visibilité de source.** Intersecter les preuves positives de
   propriété transportées dans les deux sources, avec empreinte entière du
   filtre et non le centre d'une tuile. Éliminer toute occupation acteur,
   contour incohérent, trajet balayé, découvertes, projection hors image,
   coupe/saut/recette changée. Les deux endpoints qui voient le décor ne
   garantissent pas que l'acteur ne le traverse pas entre eux. Un acteur rigide
   qui suit temporairement l'affine n'est pas automatiquement décor. L'alias
   périodique doit être levé par diversité de phase et fermeture RGB à partir
   de plusieurs vraies sources, avec un milieu source tenu VRAIMENT hors
   choix du modèle et comparaison à un oracle (cf. `segmentation-consensus.md`,
   `oracle-calques-causal.py`, essais positifs/négatifs précédents). Garder les
   portes fixées sur source et cas négatifs ; pas de relaxation de Y4/12 ni
   de choix de patch après sa sortie.
2. **Composante, rendu et raccord.** Pour une composante positive, choisir un
   mode matériau unique pour toutes ses coordonnées visibles et tous les
   instants valides d'une même paire/épisode. Rendu binaire intérieur par affine
   exacte. La garde de visibilité reste un veto, pas une micro-opacité de
   texture. Un mélange de raccord ne se fait que là où sa phase est
   compatible/texture faible sous preuves existantes ou sur une frontière
   physique de propriétaires positivement différents (montant, silhouette).
   Un trou indéterminé au milieu d'une même grille n'est pas une frontière ;
   s'il impose une couture incompatible, refuser **la composante**, et pas
   forcer un rectangle de grille. Si la seconde composante est refusée,
   ne pas modifier le masque primaire ni sa voie fusionnée : l'exclusivité
   doit s'appliquer entre régions effectivement admises, pas entre simples
   hypothèses. Aucune carte d'une autre paire, aucun acteur extrapolé quand
   une preuve manque ; le repli peut être visible et doit rester rapporté.

Ce ne serait PAS suffisant de supprimer les trois activations en demandant
plus d'images « fiables ». `scene_secondary_verify` a déjà deux paires à
l'oracle luma. Ce ne serait PAS suffisant non plus de supprimer kY ou relever
son seuil : les négatifs alias, isoluminance et occultation réfutent cette
solution. G pur est une **proposition de rendu après un certificat** et pas une
preuve que les 94–100 % de la ROI historique ont été certifiés au niveau pixel.
L'autre challenger, un atlas de matériau dont ancre et phase sont prouvées sur
les sources, reste ouvert si la moyenne de deux SPAN échantillonnés est elle-même
ambiguë. Il doit laisser les vraies sources canoniques intactes et invalider
ancre/masques aux coupes, changements de recette, échec d'occlusion. Une plaque
présentée aux vraies sources exige son propre contrat de grade (cf.
`plaque-grade-contrat.md`), aucun feedback vers RIFE/TemporalFix/cache.

### RED/GREEN du rendu, avant toute porte runtime

Fixture CPU autonome `secondary-coherent-contract.cpp`, compilée avec les vrais
`kernels/ref/layers.cpp`, `warp.cpp`, `warp_pan.cpp`, C++23/O1/warnings -Werror :

```
RED mixed=17739/25344 max error=0.28 ; GREEN max error=2.98023e-08 ;
hors panneau bit-identique=27648 ; 3 négatifs gardent RIFE
```

Trois sources analytiques d'un panneau à motif périodique, pan 4 px et
fractions ¼/½/¾ ; même mouvement exact dans les deux sources, écart symétrique
d'exposition 8 codes (garde 4–12 intacte), RIFE de mauvaise demi-phase. RED
appelle le vrai `ref::compose_layers` : même à m=1 loin d'une frontière, la
sortie mélange les deux phases et n'est ni le vrai G ni le RIFE. GREEN est un
prototype de **rendu avec certificat oracle donné**, lit les deux images
sources et applique l'affine unique ; précision numérique, aucune réécriture
hors panneau physique. Négatifs analytiques : acteur qui traverse tout le
panneau alors que les deux endpoints sont visibles ; acteur qui suit
parfaitement le mouvement ; texture discrète dont immobilité et déplacement
d'une période donnent **exactement les mêmes endpoints** et des vrais milieux
différents. Ils gardent RIFE, pas un seuil photométrique ad hoc. Ce test ne
qualifie PAS le détecteur causal ; le certificat est un oracle que la future
porte doit savoir prouver. Il est falsifiable : un simple « jamais de
secondaire » échoue au contrôle positif de transport pur.

Réalité : les trois montages GPU et proxy pure G donnent la nouvelle fixture
de régression (PTS, images, affines, crop, preuves archivés). Première
expérience discriminante avant code produit : conserver ces vrais endpoints,
rejouer le rendu G / ancre avec un masque visibilité **oracle indépendant**
et frontière physique, sur tous les instants voisins et sur un vrai milieu de
source tenu-out qui n'a servi ni au modèle ni à la décision. Vérifier d'abord
si le rendu peut garder une phase et des raccords cohérents avec oracle ;
ensuite seulement réduire l'oracle à une preuve causale des sources. Si cette
porte n'autorise aucune composante du vrai grillage, conserver le refus et
étudier l'alias/atlas plutôt que déplacer des seuils. Contrôles indépendants
isoluma/lueur, panoramique simple, rotation/zoom, coupe, poses et bords impairs.
Un futur port CPU→CUDA doit donner la parité de sortie, les mêmes refus et
les mêmes PTS, puis un **vrai clip continu regardé** et des chronos ×7 à 165 Hz,
SDR et HDR. Pas de promotion ni modification des défauts dans ces expériences.

État : analyses réelles terminées et bruts A/B autorisés à être archivés après
vérification sans perte. Patch wait staging non appliqué ; fixture de rendu
CPU seule mesurée. Aucune correction de composition en produit à ce stade.
