# Nia E07 — plan rigide annoté, démonstration visuelle hors ligne

Statut : **prototype**, pas détection automatique, pas chemin CUDA/Vulkan,
pas qualification du débit, pas modification du produit.

## Hypothèse testée et témoin

Le plan latéral du grillage est traité comme un seul matériau qui se déplace
continûment, même entre deux vues natives. La question ici n'est pas encore
« sait-on le reconnaître automatiquement ? », ni « quelle région est
garantie causale ? » : elle est « une reconstruction fixe du matériau,
rendue à chaque instant avec exactement la même vitesse, élimine-t-elle
visuellement le clignotement et reste-t-elle fidèle au dessin près de la
silhouette ? ».

Entrée : `build/chantier-nvidia/nvof-nia-motion-20261129/comparison.mkv` et
son `frames.json` (167 compositions exactes, 84 sources, 83 synthèses,
PTS 1266.557–1270.019 s, ×2, cadence nominale 48000/1001). Le bras A à
gauche est le mode sans secondaire (le primaire éventuel reste actif).
Les vraies sources A/B sont toutes identiques. Seules les compositions
sources ont le droit de contribuer à l'atlas. Le bras droit de ce nouveau
montage est **A + prototype manuel**, et non le B du montage d'origine.
Les deux moitiés conservent les mêmes dimensions 1280×720, recette et PTS.
La preuve originale concerne les compositions, pas tous les retours de
présentation écran ; le prototype hors ligne ne change pas cette limite.

Trajectoire : affines locales A historiques ajustées uniquement à partir
des vraies sources, puis une unique affine cumulative linéaire en temps
médiatique. Au rail bas et au bas d'image (6 points x≈20/530/1035), l'écart
entre cet ajustement et la composition des affines locales vaut au maximum
0,717 px horizontalement et 0,106 px verticalement. Ce sont des résidus
par rapport à une géométrie estimée, pas une vérité terrain du dessin.
Il n'y a pas de choix A/B de phase à chaque paire.

## Construction et limites fixées avant inspection

- Annotation manuelle du panneau frontal dans le repère de la première
  vraie source : à partir du rail bas (y≈548), jusqu'au montant de coin
  incliné à droite. Mailles, rail bas, montants intérieurs en font partie.
  Le coin, le panneau oblique, le rail supérieur et les pointes restent
  au témoin. Le mouvement du fond derrière le panneau n'est pas assimilé
  à celui du grillage.
- Atlas statique 2× : seules les vues natives du panneau sont recalées ;
  exclure le personnage et son empreinte de filtre. Ne pas répéter
  artificiellement une maille hors des vues. Les texels sans observation
  restent interdits. L'utilisation de sources futures rend cette
  première expérience **non causale**.
- Séparation approchée de la matière et des trous : couleur prémultipliée
  et transmission du fil, estimées visuellement à partir du contraste
  au fond sombre. Celui-ci est reconstruit localement à partir des
  pixels sombres visibles dans les vraies sources, interpolé en
  coordonnées écran au milieu. L'arrière-plan exact masqué n'est pas
  observable : ce n'est donc pas un vrai détourage optique et aucune
  récupération de détails cachés n'est revendiquée.
- Masque d'acteur guidé **manuellement** par une région de recherche
  et une graine fixe dans la taille, raffiné selon ses couleurs et
  l'absence de motif fin. Remplissage intérieur, marge 3 px. Visualiser
  ce matte, y compris aux instants synthétiques et entre les jambes.
  Les pixels protégés doivent rester exactement égaux à A. Une marge
  de repli peut laisser une bande de grille d'origine près du contour ;
  ni bavure ni couverture complète ne sont garanties a priori.
- Rendre le même atlas à *tous* les PTS, y compris aux vraies sources.
  Il y a donc une modification des images sources affichées à droite.
  Si observation manquante, masque acteur ou fond indéterminé, conserver
  A. Ne pas appliquer de micro-alpha avec une phase RIFE incompatible.

## Protocole

`python -m py_compile reports/nvof-decor-20261128/suivi-local/nia-manual-fence-atlas.py`
est passé. Les seeks 0,26,50 ont été contrôlés par le SHA RGB de la
composition originale ; 3/3 exacts. Trois poses manuelles ont donné un
masque de silhouette visuellement correct sur la région à traiter.

Avant l'encodage, inspecter le comparatif et le matte sur les PTS source
et synthèse ; constater notamment si le matériau est trop lissé, si le
rail est dédoublé, si la frontière du coin est incorrecte, si le personnage
est recouvert ou si la maille près de lui reste trop souvent au témoin.
Corriger l'annotation/l'échantillonnage, sans prétendre qu'une couleur
approchée est une vérité indépendante.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 19 \
  python reports/nvof-decor-20261128/suivi-local/nia-manual-fence-atlas.py \
  --out /tmp/nia-fence-manual-v1 --preview-only

# Après inspection positive, réutiliser exactement le même atlas.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 19 \
  python reports/nvof-decor-20261128/suivi-local/nia-manual-fence-atlas.py \
  --out /tmp/nia-fence-manual-v1 --reuse-atlas
```

L'encodeur n'écrit pas de PPM temporaires ; il conserve un FFV1 RGB
sans perte côte à côte et un sidecar décrivant les 167 vrais PTS,
fractions, IDs, SHA du témoin et du prototype. Le script relit chaque
image encodée et vérifie les hashes puis l'horodatage nominal du
conteneur (le sidecar garde le PTS médiatique original). Pas de
qualification tant que la relecture ne passe pas et que le mouvement
n'a pas été inspecté. La cadence nominale du fichier (47,952 Hz) est
celle du montage exact : ce n'est pas une mesure du 60 Hz de l'écran.

Le prochain choix produit dépend de l'avis visuel sur cette
expérience, et pas d'un score moyen. En cas d'échec, identifier
séparément erreur de matériau, mouvement, matte et raccord avant de
revenir à la détection automatique.

## Résultat reproductible de la V1, 29 novembre

Sorties `/tmp/nia-fence-manual-v1/` (aucune capture GPU supplémentaire) :

| Fichier | Périmètre |
|---|---|
| `comparison-manual-preview.mp4` | H.264 compatible, 10,91 Mo, étiquettes A témoin/B atlas manuel en haut, **avec perte** |
| `comparison-manual.mkv` | Maître FFV1 sans perte, 298 Mio, A à gauche/B à droite |
| `preview.png` | 6 sources et synthèses natives de la zone du grillage |
| `matte-preview.png` | Magenta = protection acteur, cyan = matériau recomposé |
| `report.json`, `manual-frames.json` | Provenance, géométrie, observation, PTS et SHA des pixels |
| `atlas.npz`, `atlas-premul.png`, `atlas-alpha.png`, `atlas-observations.png` | Atlas fixe et couverture de ses observations réelles |

**167/167** compositions encodées puis redécodées sans perte, SHA RGB
du montage et de chaque moitié vérifiés. Le témoin original est
bit-identique à gauche ; aucune modification hors de la zone
manuelle et de ses masques. Les 167 horodatages relatifs Matroska
sont exactement ceux du FFV1 témoin, même cadence nominale
48000/1001 (représentation ffprobe de DefaultDuration : 7001/146
pour les deux fichiers). Le MP4 est une dérivée avec perte plus facile
à lire, **167/167 mêmes horodatages relatifs** vérifiés, sans
revendication de parité des pixels. Durée du conteneur ≈3,48 s.

SHA-256 FFV1 :
`9eb18dc3811d66a82e33f976044b03989be1bfa1cf468ffddc24f37e947c85df`.
SHA-256 MP4 :
`585dd8261be83c7171ae8dd66e8e6349cc1f8a1ad2952d3bbf78618fd38af0b3`.

L'atlas utilise 29 vraies compositions (une source sur trois
et la dernière), **945 705 texels** effectivement observés, jusqu'à
29 observations. Sur les 167 instants, 29 449 955 pixels de panneau
recomposés, 1 522 pixels dont la matière reste non observée (repli A),
zéro pixel visible dont le fond estimé est invalide. Part du panneau
visible autorisée : minimum 99,9754 %, moyenne non pondérée 99,9946 %.
Ce dénominateur exclut le masque manuel de silhouette, le coin, le
rail haut, les pointes et l'autre plan oblique ; **ce n'est pas** un
pourcentage de segmentation sémantique de l'image ni une preuve
d'absence de fuite de contour. Le code vérifie que chaque pixel
protégé par le masque est bit-identique au témoin, sur les 167 images.

Inspection des six aperçus natifs : la déformation locale de phase
et le moucheté de A sont nettement réduits à droite du montant
comme à gauche, et proches de la jambe et de la main. Le rail bas
et les montants dans la maille restent alignés à l'œil ; le personnage
ne paraît pas recouvert sur ces six instants. Certaines mailles
deviennent légèrement plus lissées/claires : restitution non identique
au dessin original, notamment parce que le fond sombre et l'alpha du
fil sont estimés. Les petits espaces entourés par le bras et la
silhouette peuvent rester protégés, ainsi qu'une marge de quelques
pixels ; le masque n'a pas été validé par un oracle sémantique.

**Ne pas présenter ces images fixes comme une validation du
mouvement réellement affiché.** Le clip continu A/B est le résultat
à faire lire à Tatoub avant d'envisager l'architecture causal/réelle.
La version B modifie aussi les 84 vraies images : c'est une
démonstration manuelle de la cohérence d'un plan, pas une simple
interpolation, ni un correctif accepté en lecture.

Le lancement de l'encodage maître a initialement refusé l'égalité
textuelle de `avg_frame_rate` (7001/146 au lieu de 48000/1001),
après avoir validé tous les pixels. L'inspection a montré que
**le témoin portait exactement la même fraction Matroska**. La garde
a donc été remplacée par une égalité plus informative : mêmes trois
champs de cadence/timebase et mêmes 167 timestamps que le témoin,
en plus du contrôle des ticks nominaux. Le maître n'a pas été
réencodé. Commande de requalification et du MP4 :

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 19 \
  python reports/nvof-decor-20261128/suivi-local/nia-manual-fence-atlas.py \
  --out /tmp/nia-fence-manual-v1 --verify-existing --mp4-preview
```
