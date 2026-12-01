# TemporalFix N2 — Diagnostic de la lecture RC11

La tête N2 reproduit les sorties exactes de N6 et réduit la médiane de la fenêtre isolée de 13,71 % et 16,88 % sur les deux passages. Lors des anciens essais en lecture, le premier passage N2 ajoute 4,12 % à la médiane et 5,58 % au p95. Le second économise 11,15 % et 2,16 %. La règle de gain de 5 % sur les deux mesures reste rouge et N6 reste le choix du lecteur. La nouvelle paire de traces localise un gain pendant le calcul effectif de la tête. Une comparaison courte sans profileur vérifie sa répétabilité.

Les profils temporaires de l'essai historique ont disparu. Le prévol a reconstitué A à onze plans et B à douze plans depuis le cache stock, le plan N2 **local effectivement mesuré** `c1ef63345e43…`, son reçu et son Inspector. Le cache B contient aussi l'ONNX dérivé exact `32cb91ee9b11…` sous le nom que calcule le lecteur. Cette présence est indispensable en cache seul. Les exécutables, modules, plans et source vidéo sont vérifiés par SHA. Le profil de lecture est celui de la campagne N2 historique, SPAN Balanced + RIFE 4.25 ×7 + TemporalFix Light demi-taille, grade désactivé et sortie SDR. Ce périmètre permet de vérifier l'écart observé sur ce profil.

## Résultat de la trace sur 620.73.04

La paire A/B a conservé le chemin de lecture, la garde exacte et les plans. Les deux bras ont confirmé 881 présentations sur 882 fraîches, soit 99,89 %. Les rapports bruts et les statistiques sont dans [`tfix-n2-nsys-6207304-v1`](../../../../build/chantier-nvidia/upgrade-11.5-20261130/tfix-n2-nsys-6207304-v1).

| Nsight Systems | A · N6 | B · N2 série |
|---|---:|---:|
| Fenêtres complètes | 130 | 133 |
| Nœuds enregistrés par fenêtre | 52 | 68 |
| Durée de la tête p50 / p95 | 918 / 1 690 µs | 631 / 1 486 µs |
| Reformats nommés de la tête p50 | 207 µs | 8 µs |
| Durée de fenêtre p50 / p95 | 2 342 / 3 118 µs | 2 061 / 2 923 µs |
| Temps sans noyau de la tête p50 | 0 µs | 0,96 µs |

La somme des noyaux de la tête recule de 918 à 630 µs en p50. La baisse de 199 µs des reformats nommés est la plus grande différence identifiée. Les trois appels N2 ajoutent des nœuds, mais moins d’une microseconde de temps sans noyau en médiane. Les deux bras ont un seul flux CUDA par fenêtre et les intervalles recouverts par d'autres flux du même contexte ont un p95 nul. Le gain observé est donc dans l'exécution des noyaux. Cette paire ne permet pas de retrouver la cause de la variabilité des anciens passages à elle seule. La durée de fenêtre diminue de 12,0 % en p50 et de 6,2 % en p95 sous profileur.

## Exécution et décision sans profileur

La nouvelle séquence A/B/B/A sans profileur conserve 11 plans pour N6 et 12 pour N2. Les médianes de la fenêtre passent de 2,343 à 2,066 ms et de 2,374 à 2,050 ms pour les deux comparaisons adjacentes. Le p95 passe de 3,086 à 3,123 ms puis de 3,334 à 2,823 ms. Le témoin A dérive de 7,72 % au p95 et de 2,54 % en cadence visible entre ses deux passages. Le gain médian est reproductible dans ce test. Le p95 et la répétabilité d'affichage ne passent pas la règle de promotion, donc N6 reste le défaut. La VRAM propre au processus, échantillonnée toutes les 250 ms, culmine entre 3 230 et 3 246 Mio. [Reçu ABBA](../../../../build/chantier-nvidia/upgrade-11.5-20261130/tfix-n2-reader-abba-6207304-v1/summary.json)

```bash
job=reports/portabilite-kirari-20261130/diagnostic-nvidia-x4/tfix-n2-reader-attribution
python -B "$job/run.py"
python -B "$job/run.py" --local-authorized \
  --out "$PWD/build/chantier-nvidia/upgrade-11.5-20261130/tfix-n2-nsys-6207304-v1"
python -B "$job/run.py" --mode abba --local-authorized \
  --out "$PWD/build/chantier-nvidia/upgrade-11.5-20261130/tfix-n2-reader-abba-6207304-v1"
```

La première commande reconstruit les deux caches en espace temporaire et se termine avant tout accès GPU. La commande Nsight reproduit la paire avec un nouveau dossier de sortie. L'ABBA prépare un dossier de réglages par lecture et exécute quatre fois le même extrait de 6 s. Les modes GPU prennent les deux verrous existants sur le pilote 620.73.04, exigent le même chemin SPAN/RIFE, la garde N2 exacte sur B, l'absence de constructeur et des plans inchangés. Chaque lecture ABBA conserve le p50 et le p95 de la fenêtre TemporalFix, le retard p95 du lecteur, les images sautées/manquées et les présentations confirmées. La VRAM est un maximum échantillonné toutes les 250 ms pour le PID du lecteur lorsqu'il est visible par NVML.

La décision est fixée avant la mesure. La dérive entre A1 et A2 doit rester à 5 % ou moins pour les deux quantiles de fenêtre et à 2 % ou moins pour le débit visible. B1 doit gagner au moins 5 % face à A1 et B2 face à A2 sur chacun des deux quantiles de fenêtre. La médiane de débit visible de B doit atteindre 98 % de celle d'A. Les médianes de sautées, manquées, retard p95 et intervalle visible p99 doivent être au plus celles d'A. La couverture d'affichage doit dépasser la garde existante de 90 % à chaque passage. Une erreur de route ou de validation clôt l'essai avec un reçu. Un succès reste une présélection sur la source historique.

## Lecture des traces

- `stages.json` attribue les graphes de fenêtre à partir de leurs ancres CUDA, découpe B0, B1, B2, confiance, tête et mélange, puis décrit les distributions de durée par étage.
- `head-overlap.json` mesure entre la fin de la préparation de confiance et le début du mélange. Il sépare l'enveloppe, les intervalles sans noyau de la tête et la part de ces intervalles recouverte par un noyau d'un autre flux du même contexte. Un recouvrement décrit une simultanéité. Les attentes CPU, le compositeur et les goulets SM ou mémoire exigent leurs propres preuves.

Si la somme des noyaux de la tête diminue dans B tandis que son enveloppe s'allonge, les intervalles et leur recouvrement indiquent où chercher. Si la somme des noyaux devient elle-même instable, examiner les tactiques et la concurrence au niveau des noyaux avant de modifier la colle. Si la trace ne distingue pas ces causes, conserver N6 et clôturer cette expérience.

Le prévol CPU, la relecture hors GPU d'une ancienne trace et la nouvelle paire N6/N2 ont passé. L'export SQLite reste temporaire. Chaque fichier créé par Nsight est plafonné à 128 Mio. La séquence ABBA non profilée est archivée ci-dessus.
