# Revue vidéo A/B à l’aveugle — protocole local

La question n’est pas « ces fichiers sont-ils identiques ? », mais « est-ce que la différence se voit, dans quel cas, et laquelle des deux versions préfère-t-on, le cas échéant ? ». Ce dossier prépare la revue ; il ne qualifie ni la fidélité ni la cadence du lecteur.

## Préparer la revue

Depuis la racine du dépôt, avec Python 3.11+ et NumPy, FFmpeg et FFprobe :

```sh
d=reports/tfix-libaji033-20261130/comparaison-visible
python3 -B "$d/revue_ab.py" temoin.mkv candidat.mkv --sortie "$d/ma-revue" \
  --source extrait.mkv --repere '1/2=occlusion à examiner'
python3 -B -m unittest discover -s "$d" -v
```

Travailler sur de petits extraits, deux images au minimum, 600 au maximum. `--source` et `--repere` sont facultatifs. Utiliser des notes sans rôle, nom de modèle ni réglage. Les PTS sont en secondes exactes, pas des instants arrondis au moment du pointage. L’outil refuse un autre nombre d’images, un seul PTS différent, des PTS manquants/dupliqués, ou des métadonnées vidéo différentes en piste ou par image : géométrie et recadrage lorsqu’ils sont signalés, SAR, interlacement, format, plage, matrice, transfert, primaires, chroma et annexes d’affichage/colorimétrie reconnues. Il fait ses comparaisons dans le temps rationnel, quel que soit le `time_base`. Une métadonnée absente des deux côtés reste inconnue ; la vérification ne prouve ni le cadrage du contenu à l’intérieur des pixels ni l’interprétation par l’écran.

Si la source est fournie, ses PTS doivent correspondre exactement aux bornes et à chaque image ou chaque *n*ᵉ image des deux sorties. Le rapport d’affichage est contrôlé lorsqu’il est signalé des deux côtés ; la couleur de la source est rapportée séparément, car le grade peut la changer. Vérifier à l’œil que l’extrait est bien le même et que les bornes et les images sources correspondent au contenu. Cette garde ne recale pas une source décalée, n’arrondit pas des timestamps, ne tolère pas une image terminale supplémentaire et n’infère ni l’identité des images synthétiques ni la présentation effective. Pour une preuve en lecture, préférer les captures vidéo seule et les PTS/identités/suivi de présentation de [`motion_capture_compare.py`](../../../tools/bench/qualite/motion_capture_compare.py).

## Regarder et noter avant de lever l’aveugle

1. Le préparateur ouvre **seulement** `revue/manifest.json` au relecteur et lui présente `revue/A.video` et `revue/B.video`. Le rôle est tiré au sort et noté dans `cle-privee.json`, séparé de la revue. Les alias sont des liens locaux : ne pas inspecter leurs cibles, titres ou tags. C’est un aveugle de protocole, pas une protection contre un relecteur qui ouvre la clé ou inspecte les fichiers. Les alias ne modifient et ne recopient aucun média.
2. Lire chaque passage d’abord à cadence réelle ; mêmes écran, mode HDR/SDR, zoom et paramètres, sans audio/noms/sous-titres ni traitements différents. Masquer le titre du conteneur, par exemple `mpv --no-config --aid=no --sid=no --force-media-title=A revue/A.video` et pareil pour B. Alterner l’ordre A/B et B/A entre les passages. Revoir ensuite au même PTS en pause, si possible à la taille native, et inspecter le voisinage temporel.
3. Prendre les repères comme **suggestions**, puis compléter : traits fins et aplats, panoramique lent, sous-pixel, occlusions et bords, poses tenues, coupes/fondus, début/fin, images sources et synthétiques si attestées, dégradés et HDR/SDR pertinents. Noter le PTS, la zone, ce qui est visible et si cela persiste à cadence réelle. Distinguer « aucune différence vue », « différent sans préférence », « préfère A/B, avec raison » et « cas non couvert ». Conserver le relevé avant de consulter la clé.

Les repères réutilisent la luminance de `recalage.py` (banc `scintillement.py`) et le décodage sans changement de cadence de `motion_capture_compare.py`. À 160×90, ils signalent de grands écarts A/B et des changements temporels forts/faibles — depuis la source si disponible, sinon communs aux deux bras. **Ce n’est pas une mesure du scintillement recalé**, ni une détection de coupe ou de pose fiable, ni un jugement de netteté ou de qualité. Une zone fine ou un écart chromatique peuvent ne pas remonter. En complément, si les sorties suivent chaque image source, utiliser `scintillement.py --source … --flux rife --rife …` selon [`docs/banc-qualite.md`](../../../docs/banc-qualite.md), avec le même flux pour les deux bras. Réserver la parité numérique à une optimisation censée conserver le calcul.

## Vérification locale du 30 novembre 2026

`preuve-47/revue/manifest.json` est une vérification du chemin CPU sur les deux exports déjà présents `export-dither-control{,-113-reference}/run-rife-trt/combined.mkv` : 47 PTS exacts de 0 à 959 ms, 3840×2160, 10 bits, SDR BT.709 limité, aucune source fournie. Quatre repères d’écart et des repères temporels ont été produits. Ni une revue visuelle, ni un résultat TemporalFix, ni une preuve de lecture en temps réel. Aucun média nouveau, GPU ou transfert externe.
