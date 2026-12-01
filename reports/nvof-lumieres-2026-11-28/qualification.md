# Qualification CPU des lumières — 28 novembre 2026

## Périmètre et provenance

Code CPU du checkout courant, en cours de modification par plusieurs intervenants :
ce passage prépare la qualification, il ne constitue pas une comparaison immuable de deux commits.
Aucun calcul GPU nouveau. Flux matériels historiques, grille 4, preset medium, coût et hints,
archivés dans `/home/ta2b/kirari-seance/flux-carte-arch/` :
`flux-carte-aura.tar.zst` et les deux parties de `flux-carte-lueur.tar.zst`.
Chaque archive contient 160 lumas 960×540 et 159 flux. Diviseur du lecteur : 2.
Le rejeu a été compilé séparément dans `/tmp/kirari-lights-qualification/build` (Release, deux tâches).
Les fichiers bruts et les tâches du passage sont dans `/tmp/kirari-lights-qualification/`.

Source retrouvée : `/home/ta2b/ajp-reports/rezero18.mkv` et exemplaire original sur le Bureau,
Re:Zero saison 4 épisode 18, 1920×1080, YUV420P, 24000/1001.
Le premier luma de chaque archive est bit-identique au décodage logiciel de cette source :
`scale=960:540:flags=area,format=yuv420p,extractplanes=y`, seeks 1000 et 977 secondes.
Les PTS ci-dessous viennent de FFprobe, pas d'une multiplication par une cadence arrondie.
Les ROI documentées sont en pixels source ; celle de la bougie est une annotation visuelle nouvelle,
à confirmer par Tatoub. Le masque n'est pas une annotation de vérité terrain.

## Témoins réels retenus

| Archive / paire | PTS A → B (s) | ROI source x,y,l,h | Annotation et attente |
|---|---|---|---|
| aura 103 | 1004,296 → 1004,338 | halo 450,0,198,114 ; main 708,121,398,234 | Halo visible mais immobile ; négatif pour la détection dynamique. Main : contrôle dessin. |
| aura 120 | 1005,005 → 1005,047 | mêmes ROI | Fin du plan tenu ; négatif dynamique, pas un positif de lumière. |
| aura 121 | 1005,047 → 1005,088 | plein cadre | Coupe réelle, négatif pour toute preuve de lumière. |
| lueur 70 | 979,938 → 979,980 | bougie 1730,780,130,170 ; mur 1300,650,250,200 | Bougie sous mouvement de caméra : négatif provisoire de changement intrinsèque. Ne pas conclure depuis une simple différence sans recalage. |
| lueur 143 | 982,983 → 983,025 | corne 931,97,65,213 ; visage 841,488,362,213 | Corne lumineuse fixe ; négatif dynamique, visage contrôle. |

Une corne, un halo et une bougie visibles ne constituent pas en eux-mêmes des positifs de lumière
**qui change**. Aucun positif de ce type n'a été établi sur ces fenêtres. La scène de fumée apparaissant
vers 1006,55 s est un candidat d'effet mobile, pas encore un positif de lumière. Aucun fondu réel annoté
n'a été trouvé dans les fenêtres retenues. Il reste nécessaire d'annoter un positif mobile et un fondu
avant de modifier les seuils de classification.

## Résultats mesurés

- Halo, paires 103 et 120 : 24 tuiles de centre dans la ROI, toutes mesurées ; mobile p95 = 0 ;
  aucune tuile de classe Effet. Même absence d'activité sur le visage/la main des témoins tenus.
- Corne, paire 143 : 14 tuiles mesurées ; mobile p95 = 0 ; aucune classe Effet.
  Visage : 84 tuiles mesurées, mobile p95 = 0, aucune classe Effet.
- Bougie, paire 70 : 24 tuiles mesurées ; mobile p95 = 0,668, accord p50 = 0,024 ;
  aucune classe Effet. Mur : 49 tuiles mesurées, mobile p95 = 0, aucune classe Effet.
  Les centiles ne sont pas conjoints : ils ne prouvent pas qu'une tuile passe tous les critères.
  Contrôle individuel des 24 tuiles : aucune ne passe simultanément mobile ≥ 0,1, accord ≥ 0,6,
  bords/mobile ≤ 0,25 et erreur recalée ≥ 0,5 × erreur initiale (avant voisins et vecteurs).
- Coupe aura121 : écart absolu moyen des lumas bruts = 70,182 codes ; absence de mesures après caméra.
  Le rejeu historique ne transporte pas les coupes externes du lecteur : le drapeau de la carte seul
  ne suffit pas à exclure ce témoin. Le lecteur doit remettre le masque au neutre à la coupe reconnue.
- Sur aura120, l'écart moyen brut plein cadre n'est que 0,000104 code : arrondir à zéro ne signifie
  pas bit-identique. Les seuils de mouvement du modèle restent inchangés.

Les fichiers `aura-regions.json`, `bougie-regions.json`, `corne-regions.json` gardent les mesures des
32, 30 et 36 paires respectives. Une tuile sans mesure est comptée explicitement ; zéro mesure
n'est jamais assimilé à un décor prouvé. `ecart_garde` peut dépasser 1 ; il n'est pas écrêté.

## Outil et protocole avant tout réglage

`carte_rejeu --mesures-tuiles` conserve son ancien flux de diagnostic et ajoute, pour chaque tuile,
colonne, ligne, classe lissée, confiance, pixels mesurés, part mobile, part éclaircie, part de bords nets,
erreur et erreur après recalage. Sans caméra affinée, les mesures sont nulles mais la classe est conservée.
Le changement est documentaire/diagnostic : aucun critère du lecteur n'est modifié.

```sh
cmake -S tools/bench/qualite/carte_rejeu -B /tmp/kirari-lights-qualification/build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/kirari-lights-qualification/build -j2
/tmp/kirari-lights-qualification/build/carte_rejeu --diviseur 2 --mesures-tuiles \
  < /tmp/kirari-lights-qualification/aura/tasks.tsv \
  > /tmp/kirari-lights-qualification/aura/mesures.log
python3 tools/bench/qualite/lumieres_rejeu.py \
  /tmp/kirari-lights-qualification/aura/mesures.log --premiere-paire 103 \
  --region halo=450,0,198,114 --region main=708,121,398,234
```

Les régions sont dans le repère A. Seules les tuiles dont le **centre** est dans la ROI sont comptées ;
ce n'est ni une mesure par pixel ni une IoU. Les régions doivent suivre l'objet pour une scène mobile.
Le début d'une séquence rejouée réinitialise l'historique : le premier verdict n'est pas celui d'une
lecture lancée plus tôt. Ne pas comparer des historiques ou des points de départ différents.

Critères préalables : annoter un cœur et sa couronne sur au moins deux paires réellement modifiées,
et leurs contrôles hors effet ; établir le changement résiduel après caméra, exclure coupe et fondu,
examiner accord, bords des huit voisines, erreur conservée et vecteurs sous la caméra. Garder les tuiles
et PTS individuels : les centiles seuls ne satisfont pas ces conditions conjointes. Mesurer rappel sur
les positifs et faux positifs sur dessin, décor, halo tenu et bougie recalée, avec couverture des mesures.
La règle d'arrêt minimale est aucune réouverture des faux effets sur les témoins négatifs annotés ;
le seuil utile de rappel dépend encore des positifs manquants. Comparaison avant/après au même code de
rejeu et aux mêmes archives, puis captures HDR aux mêmes PTS sur le GPU après disponibilité du tuner.

## Témoin synthétique sur décor réel : résultat positif indépendant

`tools/bench/qualite/lumieres_synthetiques.py` construit quatre séries de six images depuis
`aura/141.y` (salle, porte, piliers et traits du décor réel). Translation imposée de **2,3125 et −1,09375
pixels de flux par image**, représentable exactement en S10.5, interpolation bilinéaire, même
quantification pour tous les témoins. Le flux est un **oracle géométrique synthétique**, avec coût
constant 10 : il ne qualifie pas les vecteurs ni les coûts que produirait le matériel NVOF sur un halo.

Un halo gaussien additif (centre initial 640,300, sigma 45 pixels de flux) est ancré au décor avant
le déplacement ; son amplitude évolue en codes luma : 0,20,40,55,30,0. Les traits réels traversent
le halo ; la seule différence avec le témoin caméra seule est l'amplitude lumineuse ajoutée.
Contrôles : halo constant de 35 codes ; aucun halo ; exposition uniforme 0,6,12,18,24,30 codes.
Cette dernière est un témoin de fondu/exposition photométrique, pas un fondu réel annoté.

| Série, cinq paires | Effet plein cadre par paire | Effet dans le cœur suivi (64 tuiles) | Effet dans le contrôle décor | Fondu |
|---|---|---|---|---|
| Halo pulsé | 68,68,66,66,81 | 60,60,60,60,61 | 0,0,0,0,0 | 0/5 |
| Halo fixe | 0,0,0,0,0 | 0,0,0,0,0 | 0,0,0,0,0 | 0/5 |
| Caméra seule | 0,0,0,0,0 | 0,0,0,0,0 | 0,0,0,0,0 | 0/5 |
| Exposition uniforme | 0,0,0,0,0 | 0,0,0,0,0 | 0,0,0,0,0 | 5/5 |

L'extension hors du cœur est compatible avec la gaussienne, qui ne s'annule pas à la frontière de la ROI ;
ce compte n'est pas un taux de faux positifs. Les 64 tuiles du cœur sont mesurées sur chaque paire.
Le résultat confirme la réponse du mécanisme actuel à une lumière intrinsèque croissante et décroissante,
sans prendre son mouvement de caméra, un halo fixe ni l'exposition uniforme pour un effet.
Il ne démontre ni la robustesse sur toute texture, ni la capacité de NVOF à rendre les bons vecteurs,
ni le comportement sur des données HDR couleur. Aucune modification des seuils n'est proposée.

```sh
python3 tools/bench/qualite/lumieres_synthetiques.py \
  /tmp/kirari-lights-qualification/aura/141.y /tmp/kirari-lights-qualification/synthetique
for scenario in sans-effet halo-fixe halo-pulse exposition; do
  /tmp/kirari-lights-qualification/build/carte_rejeu --diviseur 2 --mesures-tuiles \
    < /tmp/kirari-lights-qualification/synthetique/$scenario/tasks.tsv \
    > /tmp/kirari-lights-qualification/synthetique/$scenario/mesures.log
done
```

La ROI source du cœur à la paire k est
`x=int(2*(576+k*2.3125)), y=int(2*(236-k*1.09375)), largeur=256, hauteur=256`.
Contrôle décor : `300,700,256,256`. Les JSON `synthetique-*.json` archivent les centiles et comptes ;
`synthetique-manifest.json` fixe les paramètres. Le diagnostic préexistant de carte_rejeu est identique
avec et sans `--mesures-tuiles` sur les 32 paires aura103..134, une fois les lignes ajoutées retirées.
