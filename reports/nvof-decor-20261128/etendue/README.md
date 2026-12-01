# Qualification CPU étendue du transport local — 28 novembre 2026

## Périmètre et preuve

Dix archives NVOF réelles historiques, chacune avec 160 lumas 960×540 et 159 flux/coûts, soit **1 590 paires**. Sources : six panoramiques, deux dialogues SPY×FAMILY, lueur et aura Re:Zero. Archives d'origine inchangées dans `/home/ta2b/kirari-seance/flux-carte-arch/`. Les SHA256 des archives, le protocole initial, le binaire avant correction et les résultats figurent dans `avant-overlap/manifest.json`. Empreintes des sources/binaire après correction : `empreintes-apres.json`.

Le rejeu compile l'API exacte `scene_secondary_request/verify`, puis le **vrai `plan_layer_planes`**. Aucun GPU lancé. Aucune modification de seuil du détecteur ou de sa référence photométrique dans cette campagne. Tous les affinages CPU sont disponibles à temps ; les retards, interop et latences GPU ne sont pas qualifiés par ce passage.

## Résultats avant le correctif de conflit

| Extrait | Début de la source | Demandes | Publications après deux preuves | Paires avec secondaire finalement composable |
|---|---|---:|---:|---:|
| panoramique | Re:Zero 2:24,9 | 0 | 0 | 0 |
| panoramique2 | Re:Zero 7:21,8 | 0 | 0 | 0 |
| panoramique3 | Re:Zero 12:10,1 | 0 | 0 | 0 |
| panoramique4 | Re:Zero 13:02,2 | 0 | 0 | 0 |
| panoramique5 | SPY×FAMILY 4:53,3 | 66 | 38 | 25 |
| panoramique6 | SPY×FAMILY 13:15,5 | 0 | 0 | 0 |
| dialogue | SPY×FAMILY 8:42,2 | 46 | 42 | 0 |
| dialogue2 | SPY×FAMILY 17:06,1 | 0 | 0 | 0 |
| lueur | Re:Zero 16:17 | 25 | 24 | 24 |
| aura | Re:Zero 16:40 | 47 | 31 | 10 |

Les 135 publications sont toutes sur des paires où le primaire est accepté par le planificateur. Cela n'implique pas que son masque couvre le même contenu. **28 tuiles-paires publiées portent la classe globale Effet ; aucune ne passe dans le masque secondaire finalement composé.** Les couloirs/effets du vrai planificateur sont exécutés, pas approximés par le diagnostic.

Les cinq coupes marquées par la carte ne publient aucun secondaire. La coupe réelle aura121, connue par annotation et écart luma brut, n'est pas reconnue par la carte seule ; il n'y a néanmoins aucune publication sur cette paire dans cette campagne. L'orchestrateur doit toujours transmettre les coupes du lecteur, pas se fier au seul drapeau de la carte. Aucun fondu réel n'est annoté ici ; le contrôle synthétique dédié le couvre séparément.

Le dialogue contient une variation isotrope estimée du primaire de +0,085 à +0,120 % par paire (centiles 5–95), compatible avec un zoom lent. Il ne s'agit pas d'une annotation physique indépendante du mouvement de caméra.

## Transport redondant et correction de conflit

L'écart est mesuré en **pixels de travail**, aux centres des seules tuiles publiées, entre les deux affines :

- dialogue : écart local médian 0,0044 px, p95 spatial médian 0,0095 px ; les 42 primaires sont acceptés et leur masque couvre déjà le secondaire. Ce n'est pas une preuve de parallaxe. L'ancienne exclusion mutuelle retirait inutilement environ 415 tuiles au primaire par paire, avant d'abandonner le secondaire trop petit.
- panoramique5 : écart local médian 0,00017 px ; certains masques globaux ont des trous, donc une certification locale peut encore être utile sous une affine pratiquement identique.
- lueur : écart local médian **2,89 px**, p95 spatial médian **3,52 px** ; le modèle propre de la silhouette se distingue réellement de celui du fond.

L'agent calques a corrigé le conflit : préserver le primaire si les deux affines s'accordent dans toute la tuile à 0,05 pixel de travail près, et toujours enlever le conflit au secondaire. Les modèles divergents gardent l'exclusion mutuelle. Le test porte sur les quatre coins, qui bornent l'intérieur affine. Aucune fusion de masque ni détente des gardes.

Rejeu identique avant/après sur cinq clips :

| Clip | Tuiles-paires retirées au primaire avant | Après | Récupérées |
|---|---:|---:|---:|
| dialogue | 17 450 | **0** | 17 450 |
| panoramique5 | 15 180 | **2 127** | 13 053 |
| aura | 11 083 | **2 746** | 8 337 |
| lueur | 1 353 | 1 353 | 0 |
| Nia latéral | 5 328 | 5 328 | 0 |

Les masques secondaires avant/après sont **identiques octet par octet sur les cinq clips**. Les quatre blocs de masque de lueur et Nia sont également entièrement identiques. Aucune nouvelle publication, aucun changement des modèles ou de leur preuve. Effet finalement composé : **zéro** avant et après. `comparaison-overlap.json` garde les comptes exacts.

Cette correction évite une régression de couverture ; elle ne supprime pas le coût d'un affinage secondaire redondant. Le coût GPU supplémentaire reste non mesuré.

## Garde et risques visuels

Calcul sur les pixels effectivement retenus par le planificateur secondaire, au milieu de la paire : Catmull-Rom avec anti-ringing local, géométrie affine à centres continus, masque bilinéaire resserré `2g−1`, garde 4–12 codes. Les images restent les lumas d'avant SPAN : **pas une mesure du rendu RGB final**, ni un oracle d'interpolation.

| Clip | Paires composables | Refus pondéré médian de la garde | Écart luma p95 spatial médian |
|---|---:|---:|---:|
| panoramique5 | 25 | 0,0083 % | 1,002 codes |
| lueur | 24 | 0,194 % | 1,349 codes |

Dans ces deux clips, le pire refus est respectivement 0,060 % et 0,430 %. Les contours des masques ont été inspectés sur les lumas : visages, cheveux et vêtements sont fréquemment certifiés ; cela démontre un transport rigide local, **pas une étiquette sémantique de décor**. Les yeux/bouches en changement n'ont pas d'oracle réel à l'instant intermédiaire ; leur seule cohérence photométrique ne valide pas la qualité artistique ou temporelle.

### Vérification couleur ciblée

Lueur et aura sont aussi décodés en RGB source par CPU. Sur aura, les 160 plans Y du même décodage sont bit-identiques aux lumas archivées : l'alignement des images est vérifié. Les gardes RGB sont diagnostiques, pas ajoutées au produit.

- Lueur : aucune masse pondérée avec écart luma ≤4 codes et écart maximal RGB ≥12 codes ; refus RGB maximal observé d'environ 1,03 % sur une paire.
- Aura132 : deux pixels seulement, aux positions flux `(673,304)` et `(675,316)`, poids de masque 1, ont un écart Y d'environ 1 code mais un écart RGB de 14–15 codes. Leur masse représente **0,00757 %** du masque pondéré. Cette petite variation chromatique dans une pose tenue montre la limite du témoin Y8 ; elle ne prouve pas un mauvais warp ou un artefact perceptible. Les sources diffèrent déjà à ces pixels.

Aucun seuil n'est changé pour faire disparaître ce signal. Une validation RGB finale des contours reste nécessaire.

## Contrôles indépendants

Les quatre séries de lumière, produites par `lumieres_synthetiques.py` à partir d'un décor réel et d'un **flux oracle**, ne sont pas des mesures NVOF : caméra seule, halo fixe, halo intrinsèquement pulsé (amplitudes 0/20/40/55/30/0), exposition +6 codes/image. **Zéro demande et zéro publication secondaire sur 5 paires chacune.** Le changement intrinsèque de lumière n'a donc pas été réinterprété comme un transport dans ces témoins.

Zoom affine connu +0,2 %/paire avec translation 3 px, flux oracle : **zéro demande/publication sur trois paires**. Les contrôles précédents image tenue, translation seule et ADN fixe restent négatifs. Les acteurs rigides central/à bord passent légitimement la preuve géométrique ; la protection des contours, occlusions et déformations relève de la composition testée séparément. Le test CPU de déformation forte refuse le plan ou ses tuiles altérées.

## Critères de refus et état de qualification

- Refuser toute publication sur coupe/fondu/forme incompatible, preuve absente ou après invalidation d'époque ; les tests d'orchestration couvrent ces états, la présente campagne ne simule pas les retards GPU.
- Refuser toute composition secondaire sur Effet global : **vérifié ici, zéro tuile**.
- Ne pas considérer un modèle équivalent au primaire comme une preuve de parallaxe ; conserver le primaire sur les conflits géométriquement équivalents : correction vérifiée ci-dessus.
- Une faible garde et une image source tenue ne sont pas un oracle temporel. Aucun succès général n'est revendiqué sur les occlusions, l'isoluminance ou les variations non rigides non annotées.
- Garder l'essai **désactivé par défaut**, sans plaque ni modification des classes globales/effets. Qualifier en lecture RGB sur GPU les contours à mêmes PTS avant promotion.

## Reproduction

`tools/bench/qualite/scene_secondary_spike/qualify_archives.py` extrait/rejoue les dix archives sans les modifier. Exemple avec un dossier de travail propre :

```sh
python tools/bench/qualite/scene_secondary_spike/qualify_archives.py \
 --archives /home/ta2b/kirari-seance/flux-carte-arch \
 --work /tmp/qualification-secondaire \
 --binary /tmp/nia-decor/campaign-build/scene_secondary_replay
```

Le dernier argument optionnel de `scene_secondary_replay` est le dossier des masques. Chaque `.mask` de cette campagne contient quatre grilles uint8 : preuve publiée, classes globales, secondaire planifié, primaire initial. Le rejeu ultérieur de suivi local ajoute une cinquième grille (primaire final), sans modifier les quatre précédentes. Les colonnes du TSV donnent les refus du primaire, les couvertures avant/après, le chevauchement Effet et les écarts des affines sur le masque publié.

`guard.py DOSSIER_CLIP SORTIE.json [--rgb DECODAGE_RGB24]` relit le troisième bloc, les affines et les tâches locales. Les raw RGB/Y, flux et masques nombreux restent sous `/tmp/nia-decor/qualification-etendue/` ; seuls les résultats compacts/provenances sont joints.
