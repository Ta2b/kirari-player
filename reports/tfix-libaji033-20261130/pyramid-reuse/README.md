# TemporalFix — réemploi exact des pyramides voisines

**Verdict : ne pas ajouter de cache de niveau.** Dans la copie 11.5 (`198ac94c`, fichiers
examinés dans `build/chantier-nvidia/upgrade-11.5-20261130/src/src`) et dans l'overlay privé
du [filtre séparable](../conf-filter-prototype.md), les consommateurs du même niveau lisent
déjà le même tampon FP16. La réduction RGB de confiance, de même taille, n'est pas ce niveau.

## Dépendances contrôlées

| Étape | Entrée et sortie |
|---|---|
| Encodeur d'une image fraîche | RGB réseau (moyenne 2×2 gardée en mode demi) et 4 traits FP16 → flou binomial 5×5 zéro au bord, Resize demi-pixel et conversion FP16 → 3 niveaux CHW de 7 canaux dans `packed`. Un seul lancement `pyramid_kernel` avec 3 tranches. |
| X0 ; glues X1, X2 | X0 lit le facteur 8 ; X1 et X2 les facteurs 4 et 2. `packed[r] + s.pyramid[level]`, centre au rang 3, appuis 0, 1, 2, 4, 5, 6. X2 déplace les 7 canaux d'appui au niveau 2 avec la prédiction issue du bloc précédent. |
| Préparation de confiance | Les canaux du centre et la source des traits voisins sont **les mêmes mots** du niveau 2 de `packed`, déjà gardés. Pour les traits voisins, le warp emploie maintenant le flot final (`X2[24:26] + Resize(Y2[0:2])`), relevé à l'image, multiplié par 2, arrondi, filtré puis réduit avec `rounded(0.5 * rounded(down))`. Le RGB voisin, lui, vient de `net_image`, déplacé à taille réseau avec ce flot et arrondi **avant** la réduction ; les trois autres canaux réduits sont le flot et le masque, pas des traits d'encodeur. |
| Mélange | Relit `net_image` à taille réseau, accumule son GridSample en FP32, sans l'arrondi RGB intermédiaire de la confiance. Il ne lit pas `packed + s.pyramid[2]` pour ce warp. |

Le facteur 2 donne `H/2 × W/2` dans les deux cas : `H,W` **du réseau**, pairs et ≥16.
Les facteurs 8 et 4 utilisent un plafond, et chacun est construit depuis la maille réseau,
pas en cascade depuis le niveau 2. Dans l'overlay réel, l'intermédiaire horizontal du filtre
reste FP32 ; l'ordre d'accumulation change, mais ni les trois adresses d'entrée (RGB réseau,
traits gardés, flot de fenêtre) ni l'ordre warp → filtre → réduction. L'appel supplémentaire
`launch_tfix_pyramid` dans `trial_window` de `tfix_fused_native.cpp` est un essai de qualification
sur des tampons dédiés, pas une réexécution par consommateur en lecture.

La réutilisation existante se fait par `(frame.id, frame.epoch, reduction)` dans
`TemporalWindow`, à recette et géométrie fixes pour l'instance allouée. Les deux entrées de
fenêtre (RGB et packed) utilisent le même index choisi, y compris lors d'un reflet. L'encodeur
des seuls index frais est soumis avant la fenêtre sur la même voie ; une erreur vide la fenêtre,
un seek change d'époque et invalide les anciens slots. L'adresse et le rang seuls ne sont pas
une identité d'image. Inversement, même si deux rangs reflétés pointent vers le même slot,
les temps d'appui et flots de fenêtre peuvent différer : leurs valeurs déplacées ne sont pas
des données par image. Ce contrôle ne modifie pas la politique de coupe du lecteur.

## Contre-exemple CPU

Une impulsion `1` à `(6,6)` sur un plan réseau 16×16, un déplacement horizontal constant de
`+1` pixel et une lecture au niveau 2 en `(3,3)` suffisent. Les taps de réduction sont
`(1,5,10,10,5,1)/32`. Le niveau brut vaut `100/1024` ; le filtre après déplacement voit le tap
horizontal `5/32`, soit **`50/1024`**. Le warp du niveau brut à `+0,5` pixel moyenne `100/1024`
et `10/1024`, soit **`55/1024`**. Ces trois résultats, tous intérieurs, sont représentables
exactement en FP16 : ni halo ni changement de l'ordre des sommes ne peut expliquer l'écart.
C'est un contre-exemple de substitution des opérateurs, pas un clip ni une sortie de modèle.

## Rejouer et décider

Depuis la racine du dépôt, sans GPU ni compilation :

```sh
python3 -E -B reports/tfix-libaji033-20261130/pyramid-reuse/audit.py
python3 -E -B reports/tfix-libaji033-20261130/pyramid-reuse/test_audit.py
```

La première commande restitue les sites et leurs lignes pour le stock et l'overlay, puis les
trois valeurs du contre-exemple. Elle échoue si un site inventorié ou une ancre attendue change ;
c'est un garde ciblé, pas un analyseur C++ général. Les sept tests évaluent les deux vraies
variantes et injectent notamment un producteur de plus, un warp supprimé, l'oubli de l'époque et
un arrondi FP16 entre les passes. Aucun résultat de débit ou de fidélité de lecture n'en découle.

**Prochain geste (<1 min) :** rejouer les deux commandes avant tout patch visant ce réemploi.
Si elles restent vertes, clore cette sous-piste sans réserver de GPU. Le challenger crédible est
une matérialisation des seuls composants de `last_at` identiques entre confiance et mélange,
limitée à la fenêtre, et non un nouveau cache de niveaux. Elle économiserait des recalculs de
halo mais ajoute écritures/lectures globales et une dépendance. Pour la rouvrir, comparer d'abord
les octets sur les deux consommateurs, puis exiger bit-identité et un gain de fenêtre sur GPU
(avec p99 non profilé), sans toucher au filtre ni aux chantiers N2/N3.
