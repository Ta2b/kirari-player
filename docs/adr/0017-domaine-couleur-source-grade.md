# 0017 — Domaine couleur et génération de chaque source / clé gradée

**Statut : proposée (29/11/2026), non acceptée.** Aucun changement d'ordre de grade par défaut ; le lot
de sûreté et la comparaison de qualité/débit attendent le rebuild groupé et l'accès au GPU. Détails des
constats et preuves : [revue HDR/NVOF](../../reports/nvof-lumieres-2026-11-28/hdr-domain-audit.md).

## Contexte

Le lecteur respecte la préférence d'un seul grade HDR anime (ADR 0012), n'applique pas le grade aux sources
HDR natives et emploie le grade avant warp lorsqu'il est admissible. Le grade avant warp évite de regrader
chaque synthèse ; le grade final est un challenger crédible pour la fidélité des contours et des calques.
Le guide NVOF seul a franchi une porte synthétique d'éclaircie, mais l'intégration calques/plaque reste rouge.
Les bavures signalées sur les épisodes ne sont pas attribuées à une cause unique.

Le code actuel réécrit B et A en place, et le booléen `pair_graded()` est un ET des deux drapeaux. Il ne
décrit ni un couple mixte SDR/PQ ni le domaine réel d'une clé hybride GMFSS calculée en avance. Un refus de
relecture peut survenir après le lancement GPU ; un ancien tampon ne prouve pas qu'il contient encore du SDR.
Le ring marqué gradé est ensuite interprété avec la cible de l'écran de maintenant, non sa couleur encodée.
Enfin, `SourceGradeShare` est détenu par l'écran, publié à la présentation seulement, alors que le producteur
de la prochaine chaîne peut déjà décoder ; son état et ses notes peuvent encore appartenir à l'ancien fichier.

L'ADR 0009 historique (ancienne méthode retirée) avait versionné la recette et porté explicitement la couleur
de sortie. Cette propriété est pertinente ici ; il ne s'agit pas de relancer son noyau ni son ancien runtime.

## Contrat candidat

1. Un tampon préparé porte **le résultat qu'il contient**, pas l'intention qui l'a choisi : propriétaire
   (génération de chaîne, époque, source/PTS, ou vraie paire/fraction), génération de matière, RGB natif
   non gradé / RGB PQ gradé / invalide, débandage effectif et révision de recette si celle-ci est nécessaire
   au réemploi. Distinguer validité du descripteur, commande en vol et validité de son futur résultat. Le
   protocole de file et de slot continue de gouverner l'attente réelle. Aucun traitement photométrique ou
   warp composite ne lit des domaines hétérogènes. Tout produit ring est annoté d'après les données lues.
2. Une révision de grade n'est admissible que pour la génération de chaîne dont la source, la sortie et
   la recette sont connues. `SourceGradeShare` est créé/réinitialisé lors de la création du ring, avant que
   le producteur puisse l'utiliser. Les publications sont de génération courante ; une lecture de génération
   ancienne obtient « non admissible », jamais la recette de la génération suivante. Les résumés de source
   aussi portent cette portée ; leurs tuples de PTS/id/époque peuvent se répéter au rechargement.
   Préparer/publier la première recette valide avant démarrage, ou démarrer sans grade source et appliquer
   le changement de domaine avec le garde de paire ; ne pas attendre aveuglément le premier `show()`.
3. Copier/répéter une source garde son domaine, ses métadonnées et l'identité réellement copiée. Un cache
   entier ou de tuiles ne gagne pas un nouveau droit au grade par identité de luma ; vérifier sa provenance
   (et l'absence d'écriture intermédiaire) comme pour ses autres consommateurs. Sur un refus avant écriture
   attesté, la matière non gradée peut servir au grade écran. Après une écriture possible et un refus, le
   tampon est invalide : propager le refus et reprendre dans une chaîne cohérente depuis la matière connue,
   ou disposer d'une copie originale prouvée. Pas de signalement « SDR » par déduction négative.
4. Le ring marque la couleur d'encodage ; l'écran convertit de cette couleur vers la vraie cible, même
   si elle a changé. Sans ajouter libplacebo à `core_types`, conserver au moins le contrat PQ/BT.2020
   immuable, idéalement les métadonnées HDR effectives lorsque le tone mapping les lit. Le domaine d'une
   source gradée ne devient pas SDR si la swapchain change. L'image de pause et l'export gardent le même
   principe. Les identités et versions bornées de composition/guide ne survivent pas à leur génération.

## Stratégie minimale, sans doubler les tampons permanents

Pour une transition de domaine entre deux sources valides, garder les passes de mouvement à leur place,
mais une fois B effectivement préparée, juste avant le warp, répéter A à l'instant prévu jusqu'à B. Publier
A/A, t=0, `repeated`, domaine/débandage réels ; publier B à son vrai PTS. C'est un repli borné de sûreté
plutôt qu'un changement de qualité par défaut. Il s'applique aussi aux routes direct ring, poses, DRBA,
Smooth, GMFSS et calques. Un refus avec contenu inconnu se traite comme invalide et ne peut être répété.

Pour une clé hybride GMFSS tôt préparée, poursuivre calcul du réseau et SPAN non gradé en avance, mais
résoudre le domaine de cette clé après les deux endpoints et avant sa première lecture, une seule fois.
Si A et B sont PQ et que la clé ne le devient pas effectivement, ne jamais la donner au warp ni la copier
en prétendant qu'elle l'est ; repli RIFE sur les endpoints homogènes si possible, sinon répétition A.
Cette séparation évite de déplacer toute la chaîne GMFSS derrière le SPAN/grade, mais le déplacement restant
du coût de grade de clé doit être mesuré. Un garde explicite par clé est obligatoire même « à l'heure ».

Alternative challenger : garder SDR natif jusqu'après warp/calques/GMFSS et grader l'image finale. Cela
évite intrinsèquement plusieurs problèmes de domaine et rend les critères photométriques des calques
cohérents avec leur matière d'apprentissage ; coût possible : un grade par image affichée au lieu d'un
par source, et non-commutativité visuelle du grade et du warp. Utiliser `--debug --grade-at-screen` et les
traces exactes existantes pour comparer, sans l'imposer avant la porte image et la mesure du coût combiné.
Une copie SDR distincte par source serait un autre challenger permettant de regrader/réparer une paire,
mais sa VRAM/écriture/relecture ne se paient pas sans besoin et mesure. Les gardes minimaux n'en exigent pas.

## Tests et qualification requise

- Régression du guide qui ignore la nouvelle génération malgré PTS/ID/époque identiques : micro-test CPU
  RED/GREEN déjà exécuté (voir rapport), Catch2 à reconstruire. Pour la provenance du share : G1 publie
  recette et masque, G2 est créée avec mêmes PTS/ID/époque et ne doit voir ni l'un ni l'autre, une note
  tardive G1 est rejetée, seule une publication propre G2 autorise le grade. Tester aussi le premier rendu
  non encore publié, la source SDR→HDR native et le rechargement politique HDR/SDR. `[grade_provenance]`
  est maintenant préparé, avec les gardes de génération dans la classe et l'écran ; l'état ne devient
  admissible qu'à la première image de cette génération acquise par l'écran. L'ancienne interface n'offrait
  aucun moyen d'écrire un RED runtime sur la frontière ; preuve statique ancienne, GREEN intégré restant.
- Contrats Catch2 `[grade_domain]` : le changement de grade après A, dans les deux sens, a produit sept
  assertions rouges ; le garde de paire atteint 52/52 assertions vertes sur le build groupé. Le contrôle
  initial des clés GMFSS était déjà vert ; le témoin ciblé `[grade_key_domain]` (grade de clé retournant
  `false` malgré sources PQ) échoue 16/18 et `[grade_readback]` (refus non récupérable B) échoue 4/5 avant
  leurs corrections. Correctifs préparés : domaine réel/grade différé des clés tant que B n'est pas prête,
  pas de lecture incohérente ; refus non récupérable/DeviceLost propagé, format de relecture refusé sans
  mutation ou autre refus de grade prouvant la matière intacte garde le repli écran. GREEN2 : 4 cas / 79
  assertions vertes, build `87998` exit0. Le garde de couleur du ring PQ BT.2020 vers cible SDR est préparé
  avec `[grade_provenance]` ; les métadonnées exactes par image, les versions de recette et la qualification
  des changements de cible restent distinctes. Les faux backends prouvent les contrats et branches,
  pas les pixels GPU.
- Rebuild groupé seulement hors campagne SPAN/mesures GPU. Rendu vidéo continue des épisodes réels, mêmes
  PTS/source pair et fraction, contrôle OFF/OFF puis OFF/ON, pulse utile sans traîne, coupes/seek/fondu/poses,
  HDR/SDR et changement de contexte. Interordre avec trace carte/calques/plaque réellement identique ;
  aucune promotion d'une route si la qualité intégrée reste rouge. Mesurer ensuite seulement le Release
  combiné en ABBA avec présentations réelles, p95/p99 et VRAM. Aucun besoin de nouvelle option utilisateur.

## Critère de décision

Accepter le contrat de domaine après preuves de branches, repli et absence de contenu mixte. Ne décider
l'ordre par défaut qu'après qualification d'image intégrée et comparaison réelle des échéances. Si l'ordre
préwarp demeure plus rapide mais visiblement incorrect ou si le grade final ne tient pas les délais de la
chaîne, faire remonter ce compromis ; ne pas affirmer que les fonctions NVOF sont fiabilisées à cause de la
seule porte synthétique du guide.
