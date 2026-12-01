# Nia Liston E07 : plan latéral et plusieurs vitesses du décor

Mesures CPU du 28 novembre 2026, témoin `198ac94cc23f990f4ae01fbea207ec763e7d5450`. Source AMZN indiquée par Tatoub. Le rapport du dossier parent portait sur un **autre plan ADN** ; il ne diagnostiquait pas l'exemple visuel confirmé.

## Source et domaine

Dump `build/chantier-nvidia/nvof-nia7-grillage-lateral-20261128` :145 lumas 960 ×540,144 flux/coûts NVOF medium, grille 4, indices temporels. Premier PTS 1265,014 s. Le plan pertinent est f013…f120 inclus, PTS 1265,556…1270,019 s, soit 107 paires intérieures. Coupes f012→f013 et f120→f121. Aucun téléchargement/suppression de média, aucun essai GPU de cet agent.

## Mouvement mesuré indépendamment

Recherche entière et translation robuste sous-pixel sur les lumas floutées 3 ×3, sans NVOF ni code du lecteur. Les fenêtres fixes de gauche évitent le personnage. Chaque nombre ci-dessous est en pixels du flux par paire, centiles 5/50/95 sur 107 paires :

| Région | dx | dy | Écart luma moyen après son propre déplacement |
|---|---|---|---|
| Tableau x40:340,y135:295 |1,666 /1,693 /1,725 |−0,013 /0,001 /0,015 |0,303 /0,331 /0,365 codes |
| Grillage x40:340,y425:500 |2,941 /2,951 /2,961 |−0,003 /0,000 /0,003 |1,640 /1,770 /1,916 codes |
| Mur haut x40:340,y30:110 |1,505 /1,560 /1,627 |−0,026 /0,002 /0,030 |0,297 /0,319 /0,344 codes |

Le grillage avance à **chaque paire**, sans doublons de décor. Son écart au tableau est 1,2575 px médian. Le personnage est animé à un autre rythme. Il s'agit de parallaxe/multi-plans, pas d'une simple translation globale. Une affine globale peut en approximer une partie ; celle effectivement calculée ne suffit pas ici. Un ajustement affine LS indépendant sur 24 fenêtres du fond gauche (y≥188) donne un résidu p95 de 0,427–0,563 px du flux selon quatre paires examinées, au-delà des 0,25 px correspondant à0,5 pixel de travail ; ce constat local n'est pas une preuve universelle d'impossibilité d'une approximation globale.

## Deux échecs distincts du chemin primaire

1. **Alias périodiques de NVOF.** Dans le grillage intérieur `[48:352,432:496]`, paire 13, dx NVOF p5/50/95 vaut−19,0625/−11,9375/+3,0, dy≈0. La vraie translation image est+2,95. Le motif répété offre des correspondances éloignées d'environ 7,4 pixels. Sur paire 60, l'écart moyen après déplacement est 1,734 code à+2,95, contre 4,605 à−11,92 et 4,949 à−19,05. Un coût faible n'est pas une preuve de bon déplacement du grillage.
2. **Caméra primaire influencée par les dessins tenus.** Dans 76 tuiles de grillage, paire 13, l'affine primaire prédit 1,425 px au centre, puis les vérifications locales trouvent SX médian+1,605 px, moving 0,516 et erreur 16,356 codes :0 tuiles stationnaires. Paire 15, elle prédit 2,968 px ; SX−0,033,moving 0,0039 :74/76 stationnaires. Les paires voisines reviennent au premier régime. Le lissage tient ensuite Drawing, même sur la paire ponctuellement bien alignée.

Ne pas abaisser les seuils de coût/mouvement ou de résidu global pour contourner ces faits.

## Essai d'un modèle propre

L'API séparée `ref/scene_secondary.{h,cpp}` conserve la carte globale et ses classes intactes. Elle utilise les mesures locales résolues `prédiction primaire + sx/sy`, avec couverture/texture et `settled < kLightKept*error`, puis exige un décalage hors caméra selon le seuil existant `kShiftMoving`. Une affine est proposée, **confirmée par un autre affinage/contrôle des images sous ce modèle**, et conservée par son identité plutôt que son rôle primaire/secondaire. Le masque précédent est transporté à l'image suivante pour la preuve sur deux paires. Coupes/fondus/forme/preuve absente invalident l'état ; les tickets/époques relèvent de l'orchestrateur.

| Essai | Résultat grillage |
|---|---|
| Primaire seul, photométrie locale, sans rejet global |42,41%des tuiles-paires stationnaires |
| Second fit naïf sur résidus NVOF |Union primaire/secondaire 43,34%, insuffisante |
| Graines image, sans suivi |Union 95,28%, mais identité intermittente |
| Graines image + suivi, outil exploratoire |100%sur 107 paires ;106 stables 2+ |
| **API ref exacte avec publication après 2 preuves** |107 demandes,106 publications ;**99,065%**sur toutes les 107 paires,100%après la première |

La dernière API donne un résidu propre médian **0,0413 pixel de travail**, p95 **0,0484**. Les masks proposés contiennent typiquement 580 tuiles, sans l'étiquette sémantique « décor ». Les 80 tuiles de la ROI grillage sont publiées après la paire d'amorçage.

Mesure indépendante de composition fournie par l'agent calques, sur 107 paires et les affines propres : écart luma médian 2,463 codes, refus pondéré médian de la garde 11,6568%, contre 72,68%pour la translation du fond 1,69 px. Cela confirme l'utilité géométrique, pas encore toute la qualité visuelle du lecteur.

## Contrôles et limites

Rejeu exact API : ADN fixe 96 paires, translation caméra seule 3, image tenue 3 et fondu+6 codes 3 : **aucune demande/publication secondaire**. Acteur central rigide :2 publications sur 3 paires après amorçage ; acteur horizontal à bord :2/3 également. Leur transport est mathématiquement correct au cœur mais ne prouve aucune sémantique. Une règle « large et touche un bord » rejette le premier, pas le second ; elle ne suffit donc pas à reconnaître le décor et n'a pas été ajoutée à la production.

Test de déformation locale forte : le plan entier est refusé, les pixels déformés ne sont pas publiés. Les tests dédiés vérifient aussi amorçage 2 paires, repère travail, rejet du fond sous le mouvement de l'objet, cut/fade/forme et absence d'affinage. Ensemble CPU final : **876 assertions,3 cas, tous passent**. Format et vérification des différences réussis.

La source d'un transport rigide peut être un acteur : le propriétaire autorise l'interpolation locale si la qualité est prouvée. **Jamais de plaque, de changement des classes globales ou d'effet HDR** via ce résultat. La composition doit éroder ses frontières, protéger occlusions/déformations et conserver son repli. Les contrôles complets de composition et la lecture GPU réelle restent à qualifier avant toute activation par défaut. L'option expérimentale du chantier reste éteinte par défaut.

## Reproduction et preuves

Outils et commandes : `tools/bench/qualite/scene_secondary_spike/README.md`. Fichiers joints : mesures indépendantes `motion.tsv`, fenêtres `local.tsv`, caméras/contrôles primaires, essais NVOF/checks/suivi, rejoueurs ref exacts et journal du test final. Les images et flux lourds restent dans le build local. Les journaux de garde de l'agent calques sont dans `build/chantier-nvidia/nvof-nia7-grillage-lateral-20261128/spike-multiplan/`.
