# Porte suivante : raccord physique, captures propres et transport uniforme

Décision au point de reprise : **pas de code produit jusqu'à la preuve d'un raccord réel**. Le [rapport région cohérente](region-coherente.md) montre que G est meilleur que RIFE sur 408/408 fenêtres à source cachée, mais les graphes conservateurs précédents, sans notion positive de propriétaire de l'autre côté du bord, ne trouvent aucun panneau entier sur Nia. Les données impliquent qu'une activation locale arbitraire de G créerait une nouvelle couture de phase. Le présent expérimental est le plus petit essai qui peut réfuter ce blocage sans baisser les gardes globales.

## Entrées et appariement strict

- Source vidéo seule remuxée par l'agent calques (`/tmp/nia-clean-20261128/nia7-video-only.mkv`, payload/PTS identiques, overlay sous-titres absent). Capturer avec correction du faux toast, mêmes paramètres source, SPAN, précision, HDR/SDR et rendu, `--snapshot-interpolated` et PTS média exacts.
- Le lanceur versionné `capture-nia-propre.py` exige la confirmation journal exacte du nouveau `--snapshot-video-only`, CUDA/SPAN FP16 natif et RIFE fusionné. Les prises `off/on` synthétiques puis les vraies sources SPAN sont séquentielles, de 1 à 4 tours bornés en cas de pertes de présentation ; il conserve toutes les prises, commandes et logs sous un répertoire neuf. Il exige le PTS1266587000 t5/7 et ses endpoints1266557000/1266599000, ainsi qu'au moins trois PTS complets à trois fractions différentes. La capture OFF garde les calques primaires éventuellement actifs, comme la vraie image de fond sous le secondaire. Aucun témoin sans SPAN mélangé.
- `raccord-captures-propres.py` refuse toute paire sans PTS OFF/ON identiques, mêmes identifiants et fraction, ou sans deux PTS source consécutifs dans le dump initial tels que `A + t(B−A) = PTS` à ±1 µs. Il n'extrapole pas une caméra ou une image manquante. Une capture impure est à rejeter manuellement avant le passage `--confirm-clean`.

## Preuve source et frontière physique

Carte des propriétaires par **hypothèses positives** (A rapide, B lointain, identité/tenue) : sur chaque cellule RGB 8 sous son propre affine, l'écart moyen est au plus la moitié de chacun des deux concurrents, qui sont chacun réfutés par ≥25 % des échantillons à écart≥12. Au moins 90 % des pixels réellement présents sont visibles ; le dernier demi-bloc est traité selon son aire réelle. Ni aplat ambigu ni égalité d'hypothèses ne prouve une propriété. Répéter sur paire courante et précédente, vérifier B→A, puis projeter les deux masques sources à la fraction exacte du PTS. La permission de poser G conserve le balayage du **vrai planificateur** rejoué (masque A final), et retire les petits îlots ; la propriété RGB ne rajoute jamais de pixels hors de cette permission.

Une absence de propriété A est **inconnue**, pas une frontière physique. Seulement, éventuellement, si :

1. les blocs de part et d'autre ont des propriétaires **différents positivement prouvés** (A et B/tenue) pour au moins 75 % de leurs pixels ;
2. dans les deux images sources, projetées sous le **propre mouvement du propriétaire concurrent** (pas une composition déjà recollée qui fabriquerait un bord), l'arête RGB forte se place exactement sur la frontière candidate ;
3. le vrai RIFE OFF a sa propre arête RGB au même emplacement, même direction de contraste ; un maximum décalé de deux pixels, un bord isoluminant absent d'un canal, une orientation inversée ou une propriété inconnue ne confirment pas le raccord.

Alors seulement tester la **coupure dure physique** à cette arête, sans feather qui ferait entrer la texture étrangère dans le dessin. Le même propriétaire A de part et d'autre d'un montant n'est pas une séparation de mouvements : ce montant doit présenter une bande réellement phase-alignée, ou plate et confirmée par les deux sources, comme dans `raccord-region.py`. Un bord physique exact est un oracle dans les synthèses, pas une sémantique supposée de la grille.

## Sélection de région, pas alpha microscopique

Géométrie G reconstruite des vraies sources SPAN (captures affichées, projection de taille exacte). Construire les composantes solidaires de `raccord-region.py` : arêtes phase-incompatibles non coupables, sauf séparation physique positive. Tous les blocs d'une composante doivent être autorisés ; sinon **toute la composante reste au témoin RIFE** — ne pas retailler un rectangle favorable. Si deux composantes se raccordent dans une bande phase-alignée ou plate confirmée, opacité homogène avec feather côté G seulement et halo de contrôle ; si frontière physique, opacité dure. Toute couture high-frequency interne non expliquée rejette la région.

Pour une composante admissible, contre-épreuve atlas source causale existante sur son bbox (conservateur, pas de sélection a posteriori d'un petit rectangle) : minimum 128×96 pixels source et axes ≥96. Choisir **la première** longueur 6–14 sources qui satisfait la diversité des phases (.5 gap circulaire et au moins4 phases), avec continuité des tickets et sans coupe/fondu. Ancre des trois premières sources, au moins trois suivantes indépendantes ; si l'erreur RGB ou visibilité échoue, ne pas changer de longueur après coup. Les seuils spectraux, de phase, corrélation, RGB bas-échelle 4/12 et contraste restent ceux figés dans `porte-region-spectrale.py`. Le biais périodique et les régions nouvellement révélées restent prudemment refusés sans preuve propre.

## Mesures et règle de refus (fixées avant résultats)

- Zéro poids G hors masque A certifié et **deux** sources de propriété ; zéro dans le couloir acteur/effet déjà protégé.
- Injections de couture `|Δα| × maxRGB|G−RIFE|` : **zéro arête >12 non expliquée par une frontière physique positive** ; rapporter séparément les arêtes dures physiques, sans les masquer dans une moyenne.
- Gain utile dans la ROI grille précédemment mesurée (capture 003 affichée 2560 : x120:420/y1140:1340) : au moins la moitié de cette ROI en poids G pur ; pas de gain revendiqué sur un coin minuscule hors du problème utilisateur. À période horizontale fixée 19,75 pixels, corrélation du candidat ≥ min(OFF,G)−.01 et énergie haute fréquence ≤ max(OFF,G)+1 point. Ce sont des contrôles de **nouvelle dégradation** du raccord, pas un assouplissement de la preuve source ni une preuve de qualité absolue ; rapporter les valeurs OFF/ON/G/candidat séparément. La comparaison temporelle avec vraie source cachée reste indépendante et antérieure.
- Au moins trois PTS successifs à fractions distinctes avec région G satisfaisant les critères ci-dessus, et changement normalisé du masque transporté ≤5 % de l'union de ses poids. Transport entre **fractions réelles** (`M_p,t`), pas entre centres approximés. Pas de vote A/B alternant ; G reste le même mélange affine sur la région entière. Vérifier les bords à l'image synthétique, pas seulement au témoin source.
- Contrôle indépendant des autres plans : l'audit 1590 paires et lueur montrent que la route deux locaux conditionnelle n'est pas activée si primaire stable ; la nouvelle route cohérente doit en outre être exclusivement le secondaire qualifié et expérimentale. Laisser le primaire et la plaque intacts ; aucun test ne peut être gagné en adoucissant la garde globale.
- Contre-exemples existants maintenus (point-sampling, alias replié, mouvement entier, acteur même affine, isoluminance, traversée et coupes). Le nouveau test ajoute acteur tenu vs A, aplat sans propriétaire, frontière déplacée côté RIFE ou source, et couture haute non expliquée. Les tests du graph de raccord (montant/continu/flat/actor sweep) restent requis. **Un échec n'est pas une demande de changer le seuil : c'est un résultat de refus.**

Commandes de capture et de calcul réel à exécuter **uniquement quand le PC est disponible et le Release reconstruit** (aucune exécutée dans cette reprise statique) :

```sh
PYTHONDONTWRITEBYTECODE=1 python reports/nvof-decor-20261128/suivi-local/capture-nia-propre.py \
  --out /tmp/nia-clean-20261128/captures-propres-v1 \
  --profile-from build/chantier-nvidia/nvof-nia7-1265-20261128
OPENBLAS_NUM_THREADS=1 nice -n 10 python reports/nvof-decor-20261128/suivi-local/raccord-captures-propres.py \
  --intermediates /tmp/nia-clean-20261128/captures-propres-v1/interpolations \
  --sources /tmp/nia-clean-20261128/captures-propres-v1/sources \
  --output /tmp/nia-decor/deux-locaux/span-grillage/raccord-propre-gpu.json \
  --preview-dir /tmp/nia-decor/deux-locaux/span-grillage/raccord-propre-apercus \
  --confirm-clean
```

Tests CPU synthétiques légers : `capture-nia-propre.py --test` (1), `raccord-captures-propres.py --test` (8), et `capture-nia-propre.py --dry-run` sur un répertoire neuf (commandes vérifiées, aucune lecture vidéo). Les aperçus, facultatifs, conservent uniquement quatre petits crops au PTS exact et distinguent G approché des vrais OFF/ON. Aucun raster supplémentaire de la vidéo entière.

## Résultat mesuré — 28/11, captures GPU vidéo seule et rejeu CPU

Capture GPU Release réelle (agent parent), sortie `/tmp/nia-clean-20261128/captures-propres-v1` : **10 PTS exactement communs, 5 fractions distinctes**, les deux vrais endpoints retrouvés pour chacun, zéro rejet. Voir [appariements](appariements-propres-gpu.json) et [résultats bruts du rejeu](raccord-propre-gpu.json). Le calcul CPU `OPENBLAS_NUM_THREADS=1 nice -n 10` a terminé avec code 0 ; le verdict de la porte est en revanche `pass:false`, pas un succès. Les PTS couvrent 1266503286–1266873000 µs, f35–44. Aucun résultat n'a été sélectionné a posteriori et les critères ci-dessus n'ont pas changé après réception des captures.

[Contact sheet vidéo seule au PTS cible](video-seule-1266587000.png), haut OFF/ON, bas sources A/B : aucune barre, aucun toast, ni sous-titre ni curseur visible. Les quatre fichiers sont 2560×1440. Par comparaison avec le même PTS 1266587000 historique pollué, la ROI grille ancienne/nouvelle diffère de **0,11 code maxRGB en moyenne, p95=1** en OFF et **0,01, p95=0** en ON ; le cœur du personnage est >99,8% identique en OFF et >99,9% en ON. Le bas de l'image avec anciens sous-titres présente au contraire >31 codes de différence maxRGB en moyenne, p95=220. À noter : les anciennes **sources** SPAN RIFE désactivé étaient assombries par dégradés OSD/barre active (différence nouvelle/ancienne ROI ~30,7–30,8 maxRGB, p95=92). Les sources propres améliorent la corrélation Y avec l'oracle ORT SPAN FP32 réel (agrandissement approché) de .8723/.8736 à .9887/.9887 pour f37/38 ; MAE Y ~11,55/11,61 au lieu de19,24/19,27. Ce n'est pas une parité bit à bit : cela établit que les nouvelles sources affichées sont beaucoup moins contaminées. Le nouveau rejeu n'utilise aucune des sources polluées.

[Grille au PTS1266587000 t5/7, crop brut 300×200](raccord-propre-1266587000.png) : haut gauche OFF réel, haut droite ON réel, bas gauche G géométrique reconstruit des sources propres, bas droite candidat de région. G est manifestement régulier ; ON est fortement moucheté. Le candidat conservateur est **exactement OFF**, 60000/60000 pixels identiques dans la ROI. G et RIFE sont de phase différente (maxRGB moyen91,17 codes), donc une coupure arbitraire dans ce motif demeure interdite. ON−OFF vaut66,40 codes moyens dans cette même ROI.

| PTS cible, grille | OFF réel | ON réel | G pur approché | Candidat |
| --- | ---: | ---: | ---: | ---: |
| Corrélation période19,75px | .95654 | .69787 | .98218 | .95654 |
| Erreur Y de période (MAE) | 12,32 | 30,70 | 8,64 | 12,32 |
| Énergie haute fréquence (%) | 13,91 | 26,05 | 11,85 | 13,91 |
| RMS Laplacien | 93,24 | 123,99 | 83,81 | 93,24 |

Sur **10/10 PTS**, G pur reconstruit donne une corrélation de périodicité plus élevée que OFF (.9787–.9862 contre .7932–.9753), et moins d'énergie haute fréquence (11,51–12,62% contre 13,00–13,91%). ON a les mêmes statistiques que OFF sur 5/10 PTS et dégrade fortement les cinq autres : changement intermittent du traitement, cohérent avec le problème de glissement irrégulier. Ce contrôle de texture au PTS synthétique renforce la preuve à vraie source cachée déjà acquise (408/408), mais n'établit pas à lui seul la qualité absolue de G ni la sécurité aux frontières.

**Cause du refus de région** (parts sur écran complet, min–max des dix PTS) :

| Preuve | Part / résultat |
| --- | ---: |
| Propriétaire A positif (rapide) | 13,83–15,05% |
| Propriétaire B positif (lointain) | 0,013–0,060% |
| Propriétaire tenue positif | 0,20–4,51% |
| Masque A final, plein poids | 18,40–19,83% |
| Permission A renforcée (intersection) | 9,81–11,23% |
| Frontières physiques positives | 0/10 PTS |
| Composantes ≥min entièrement certifiées | 0 |
| Poids G candidat / ROI G pur | 0% / 0% aux 10 PTS |
| Plus longue séquence stable non vide | 0 |

Exemple PTS1266587000 : composante solidaire majeure de 16975 blocs 8×8 (1,086 Mpx, bbox x0–2560/y192–1440), traversant zones certainement non-A et zones inconnues. La preuve source du plan A ne suffit pas à prouver le propriétaire de l'autre côté et les coutures restent interdites. Aucune composante n'atteint ainsi la porte atlas : ce dernier test n'a pas été exercé en réel dans cette campagne. Le zéro de couture/flip affiché par le JSON provient du masque vide et n'est **pas** une preuve de nouveau transport stable. Sans région non vide, la partie qualité/temporalité n'est pas satisfaite et aucune raison de modifier le produit.

**Plus petite prochaine expérience réfutable, replay réel non exécuté** : la distinction positive B lointain vs tenue est particulièrement pauvre ici, car leurs mouvements peuvent être indistinguables. Tester une classe physique « non-A » sous l'enveloppe des deux concurrents : tous les tests d'A restent inchangés ; aux deux temps sources et dans la paire précédente (valide, sans coupe ni fondu), exiger que **chacun** de B et tenue explique les RGB au plus à la moitié de l'erreur d'A et que l'hypothèse A soit positivement réfutée par ≥25% des échantillons à écart≥12. Une telle appartenance n'infère ni B ni tenue individuellement, ne remplace jamais un A potentiel ni un B/tenue déjà individualisé, et ne crée aucun nouveau support pour poser G. Une frontière ne passe que si **les quatre sources projetées** (A et B temporels, sous chacun des deux mouvements concurrents) et RIFE ont l'arête RGB exactement au même emplacement/orientation. Une ambiguïté entre mouvements hors A n'est donc pas une permission d'extrapoler ; si les deux projections divergent à la couture, refuser. Contre-tests : classe sans texture, acteur qui suit localement A, transition rapide/occlusion, bords RGB isoluminants, alias périodique et un des concurrents décalé. Les mêmes seuils et le balayage actuel, l'atlas, la porte ROI≥50%, zéro couture non prouvée et la stabilité restent intacts. Si cette expérience ne produit toujours pas de vraie frontière, un vrai montant pourrait servir de séparateur matériel non périodique même entre deux groupes de même mouvement, mais seule une bande suffisamment large dont le contour est concordant dans les deux sources et le vrai RIFE permettrait de le tester (pas de rectangle imposé). À défaut, la seule issue prouvée est revenir au témoin RIFE plutôt que rendre la grille mouchetée ; l'objectif de glissement uniforme reste non atteint. Les autres plans n'ont pas été requalifiés ici, même si aucun chemin rendu n'a été modifié.

Option CPU séparée `--non-a-group` prête (11 tests légers verts, dont les trois nouveaux : ambiguïté B/tenue positive mais A/flat négatifs, quatre preuves de bord nécessaires sous les deux affines jusque dans les sources RVB isoluminantes, et aucun support groupe si un chemin source échoue ou si A/B sont déjà prouvés). Exécuter seulement avec accord de disponibilité CPU ; environ 3–4min pour le rejeu précédent. Conserver le JSON de baseline séparé, ne pas utiliser le résultat nouveau pour choisir a posteriori le seuil ou le contour :

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 nice -n 10 python reports/nvof-decor-20261128/suivi-local/raccord-captures-propres.py \
  --intermediates /tmp/nia-clean-20261128/captures-propres-v1/interpolations \
  --sources /tmp/nia-clean-20261128/captures-propres-v1/sources \
  --output /tmp/nia-decor/deux-locaux/span-grillage/raccord-propre-groupe-non-a.json \
  --confirm-clean --non-a-group
```

**Résultat 29/11 à 00:02, deuxième refus mesuré** : les dix mêmes PTS ont tous été rejoués, code processus 0, verdict `pass:false`. [JSON brut groupe non-A](raccord-propre-groupe-non-a.json). Nouvelle part du propriétaire non-A **exactement 0% sur 10/10**, aucune nouvelle frontière physique, aucune composante admissible, zéro G et zéro ROI G, stabilité toujours nulle. Les dix parts scalaires A, masque A et permission dans les JSON sont numériquement identiques aux précédentes ; cela correspond au contrat du code (le groupe n'élargit jamais A), mais les masques pixel à pixel n'ont pas été exportés pour comparer leur hash. Les dix aperçus PNG sont byte-à-byte identiques au baseline (cmp, inutile de dupliquer leurs rasters). Les paires précédentes f34–43 sont valides dans le TSV local et ne sont ni coupe ni fondu : le garde temporel initial n'explique pas en lui-même le zéro. Ce zéro ne distingue pas encore lequel de la preuve locale courante, précédente, inverse ou de leur intersection projetée échoue ; un diagnostic d'attrition des trois masques source pourrait le localiser rapidement sans nouveau rendu, mais **ne rouvrirait aucun seuil**. L'hypothèse initiale d'une simple ambiguïté B/tenue résoluble par l'enveloppe de deux mouvements est donc réfutée dans sa forme proposée. Aucun changement lecteur, ni raison d'en adopter un. Arrêter la recherche par relâchement des seuils et examiner un modèle de visibilité/segmentation différent si la correction fiable du glissement reste prioritaire.

Proposition suivante : [segmentation de matière, consensus multi-source et occupation](segmentation-consensus.md), à commencer par l'oracle de composition seule et sa meilleure alternative, pas par un nouveau détecteur produit.

Il s'agit d'un diagnostic CPU approché du rendu affiché (captures de source SPAN, garde calculée à la résolution affichée), avec modèles/masques du rejeu CPU, pas d'une parité du noyau interne. La première interprétation est qualitatif + bornes de preuve, non débit.

## Plus petit changement runtime envisageable **si** la porte passe

Un nouveau mode opt-in et indépendant (`--scene-parallax-coherent` à convenir), **jamais défaut**, attaché au plan secondaire final `PairLayers`, pas à `SceneMotion::camera` ni à la plaque. `LayerStage::compose_pair` compose déjà le primaire puis le secondaire sur le RGB RIFE ; les raccords doivent être jugés sur **cette sortie après primaire**, et les masques doivent rester disjoints. `warp_pair` garde son repli séparé lorsque `secondary_` existe.

Le planificateur cohérent produit un masque additionnel certifié _de région_, sous-ensemble du secondaire : intérieur G homogène, bande de raccord physiquement/photométriquement confirmée, toutes autres composantes RIFE. Ne pas surcharger `guard_low/high` : la garde Y4–12 habituelle reste exactement inchangée pour le primaire et les chemins normaux. L'ABI/les symboles GPU seulement lors du vrai portage autorisé ; l'expérience peut d'abord injecter un masque exact de référence keyed pair/forme/époque dans un diagnostic local, **non générique/non livrable**, afin de qualifier le rendu 4K, le bord et le coût avant l'architecture de preuve temps réelle. Pas de nouvelle plaque/cached RGB secondaire implicite. Aucun changement de code produit dans cette reprise.
