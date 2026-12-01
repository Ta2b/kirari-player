# Audit CPU des consommateurs NVOF — 28 novembre 2026

Périmètre : tri des paires, tenues/Smooth, choix par plan et liaison carte → éclats HDR.
Aucun test GPU ; aucun changement supplémentaire de SceneMap ou des options dans ce passage.
Les constructions et journaux isolés sont dans `/tmp/kirari-lights-qualification/`.

## Doute ancien ressuscité après absence de carte — corrigé

`RifeTriage::sort` rendait Today dès que la carte manquait ou que le tri était désactivé,
mais gardait son masque précédent. Cette branche ne faisait pas progresser `unrun_` : même après
plus de `kKeepAcross` paires sans preuve, la reconnexion appliquait l'ancien doute à une carte calme.
C'est différent de la conservation documentée à travers une courte tenue connue.

Correction : oublier l'état du doute seulement dans la branche « pas de carte / tri désactivé ».
Aucun seuil, aucune décision de tenue valide ni règle de conservation entre cartes présentes n'est modifié.
Le test vérifie aussi qu'après reconnexion un nouvel effet agit normalement, puis transmet une seule
fois son demi-doute à la paire suivante.

Preuve avant : `triage-audit-red.log`, deux échecs (carte absente ; désactivation/réactivation).
Après : `triage-audit-tests.log`, **3 cas, 136 assertions réussies**, compilation stricte.
La commande complète est archivée dans `triage-audit-command.json`.
Fichiers : `src/app/play/rife_triage.cpp`, `tests/unit/app/rife_triage_test.cpp`.

## Coupe sans carte qui laissait vivre un éclat — corrigé

`note_effects` abandonnait avant de fabriquer la note de coupe si aucune carte exacte ni voisine
n'était disponible. En outre, `scene_pair` ne passait plus par cette publication après refus NVOF.
Le grade source pouvait donc retrouver une note de l'ancien plan pendant sa fenêtre de 250 ms,
puis le masque ne revenait que lentement au neutre (constante de 700 ms).

La construction pure `effect_tiles_for_pair` distingue maintenant :

- absence sans coupe : aucune note, retour habituel vers le neutre ;
- coupe connue, même sans carte : note vide `cut=true`, remise immédiate au neutre ;
- carte présente : adaptateur et règles existants conservés.

`scene_pair` garde ses contrôles previous/époque et pair_cut. Après un refus de carte, seules les
notes de coupe restent possibles ; aucun appel NVOF n'est lancé. Les branches de lancement, la
correspondance avec la paire précédente et les corrections cut/retard antérieures restent conservées.

TDD : extraction d'abord équivalente au comportement ancien (null sans carte), test rouge
`effect-cut-red.log` sur la coupe sans carte ; correction puis **20 cas, 188 assertions réussies**
(`effect-cut-tests.log`). Le test remonte jusqu'à EffectBook::for_source et EffectFollower : le grade
source actif est bien remis au neutre. La syntaxe de `upscale_ahead.cpp` a été compilée avec les
commandes réelles du lecteur (`effect-cut-wiring-syntax.log`). Pas de rendu HDR matériel mesuré.
Fichiers : `effect_book.{h,cpp}`, `upscale_ahead.cpp`, `effect_book_test.cpp`.

## Autres contrôles examinés

- **Époques/coupes du tri** : l'étage appelle déjà `forget_motion()` sur nouvelle époque et coupe
  mesurée ; celui-ci réinitialise le tri. Les tests de reconnexion ci-dessus traitent la branche qui
  échappait à ce contrôle, sans remplacer ces protections.
- **Smooth** : la recherche de b vérifie les coupes mesurées sur le trajet ; les paires intermédiaires
  s'arrêtent hors grille, à une coupe ou une nouvelle époque. La paire terminale repasse par
  `rife_runs`, qui refuse une coupe, même si `smooth_second_` devient vrai. Ne pas qualifier cette
  branche terminale de défaut sur la seule absence du test de coupe dans son expression locale.
  Aucun changement effectué ni nouveau gain revendiqué ; suite Smooth complète non exécutée ici.
- **Plan par plan** : le choix utilise le rythme normalisé à la hauteur de la sonde (144 lignes),
  sans réutiliser les cartes en vol du lecteur. Les signaux non finis sont refusés par `with_flow` ;
  les plans contigus sans coupe héritent du choix précédent. Aucun défaut nouveau établi par inspection.
  Suites existantes `shot_plan_test.cpp` et `shot_rhythm_test.cpp` compilées et exécutées sur CPU :
  **3 cas, 56 assertions réussies** (`shot-audit-build.log`, `shot-audit-tests.log`).
- **Éclats et classes** : la couche d'effets conserve intentionnellement la classe Effet indépendamment
  de sa confiance, conformément au contrat documenté ; ce n'est pas un nouveau seuil qualifié.
  Les lueurs fixes et les plans rigides locaux ne sont pas transformés en effets par ces correctifs.

Format et diff vérifiés. Les garanties de qualité finale restent celles d'une validation à PTS identiques,
en SDR/HDR, sur les sources et le GPU cibles ; ces tests CPU ne la remplacent pas.
