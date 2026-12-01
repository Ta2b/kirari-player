# Retune plein après rejet FP16 — diagnostic privé RC11

## Résultat terminal — 30 novembre 2026

**L'autotune full-only améliore bien la lecture face au repli stock local, mais n'est pas le meilleur résultat historique disponible.** Aucune modification produit et aucune promotion. Tous les GPU sont terminaux.

Le [reçu tuning v3](full-precision-retune-result-v3.json) mesure exactement trois signatures, 22 réemplois, zéro rejet de concordance couche, 120 variantes éliminées au sondage, aucun preset ni cache/import antérieur. Les choix sont désormais C1/C2 `4,8,0,1,1`, C3 `2,4,0,0,1`, to_pixel `2,8,0,0,1`. Les 25 choix changent, l'IR et les poids, les 12 autres choix, les 36 dispatchs et le catalogue des shaders sont conservés (les arguments de dispatch des 25 couches changent). L'artefact local privé SHA256 `14bba8f6d09abd4de57460038bd955ca5a5e7bcba83458ad383e6ed7daccdade`, distinct du témoin, a franchi la porte produit strict `kGateLossDb=0,5` : plancher 75,571079, témoin 75,693633, candidat 75,456780 dB ; perte 0,237 dB face au témoin et 0,114 dB face au plancher. Les chronos des choix individuels sont encore bruités (écarts types ~27–36 %) : on ne les prend pas pour des preuves de gain.

Le [harnais qualité adapté](../rife-fused-diagnostic/wide-private/motion-b2-private/span-private/retune-full-only-private/prepare-v1.json) dérive mécaniquement le témoin précédent avec les mêmes gardes indépendantes. La condition expérimentale particulière du témoin 4×8 fixe (candidat ≥ plancher pour ce test censé être exact) est distinguée de la vraie porte produit (≥ plancher −0,5 dB). L'essai full-only a explicitement cette dernière règle et **réexécute** les oracles complets indépendants lorsque les captures diffèrent. Qualité RTX : 140 assertions ; oracle CPU : 5 captures non bit-exactes, réévaluées complètement et gardes inchangées PASS. Fixture historique 84,85/85,38/82,70 dB par canal, max 0,000931 et p99 0,000197 ; Nia A 84,13/84,71/84,63 et C 84,15/84,74/84,64 dB, combiné RGB 83,32759 dB (témoin 83,32809), max 0,00102675, warp et ring exacts contre leur consommateur. [Résultat qualité brut](../rife-fused-diagnostic/wide-private/motion-b2-private/span-private/retune-full-only-private/quality/result.json).

| ABBA, médiane des deux passages par variante | Repli stock local | Retune full-only |
|---|---:|---:|
| Service résident p50 | 23,345 ms | 24,543 ms (+5,1 %) |
| Service résident p95 | 24,391 ms | 26,607 ms (+9,1 %) |
| Lecteur GPU SPAN p50 | 41,455 ms | 33,730 ms (−18,6 %) |
| Confirmations fraîches/s | 23,519 Hz | 29,385 Hz (+24,9 %) |
| Échéances manquées | 183 | 135 (−26,2 %) |
| Images RIFE calculées | 3 | 44,5 |
| p95 intervalle visible | 48,49 ms | 66,66 ms (plus de travail RIFE réel) |

Les quatre cellules de chaque ABBA sont terminées, aucune reconstruction/repli, pas de perte de présentation, EOF réel. La couverture cadence rouge→verte signifie qu'interpolations et coupe redeviennent effectivement couvertes ; elle ne signifie pas 48 i/s tenues. Reçus : [service](../rife-fused-diagnostic/wide-private/motion-b2-private/span-private/retune-full-only-private/service-abba/summary.json), [lecteur](../rife-fused-diagnostic/wide-private/motion-b2-private/span-private/retune-full-only-private/reader-abba/summary.json). Le témoin fixe 4×8 antérieur, mesuré dans un ABBA séparé sur la même recette nominale, donnait 29,185 ms / 31,002 Hz / 108,5 manques et captures bit-exactes : c'est un meilleur challenger historique en lecture. L'autotune isolé full-only ne garantit pas la vitesse optimale avec le consommateur ; choisir une géométrie universelle d'après ce seul microbanc serait une erreur. La décision produit reste à différer jusqu'à une comparaison de chaîne contrôlée des bonnes recettes (et autres GPU), ou à un meilleur levier contextualisé.

### Conservation et espace

Le prévol initial `/dev/shm` a rencontré le quota utilisateur après 40 Mio de copies ; celles-ci seules ont été retirées. La préparation réussie utilise deux profils Btrfs à copies `--reflink=always` (inodes distincts, mêmes SHA, aucune mutation du témoin), 55,43 Mio exclusifs à l'issue de la lecture, et captures uniques temporairement dans `/tmp`. Les cinq captures (265 420 800 o) sont archivées par XOR octet à octet contre leurs témoins aux SHA authentifiés, puis zstd, 26 428 228 o au total (−90 %). Chaque reconstruction a été décodée et hashée jusqu'à égalité SHA256 exacte, base/archives/captures revérifiées avant suppression des cinq copies temporaires, aucune preuve unique perdue. [Manifeste archive](../rife-fused-diagnostic/wide-private/motion-b2-private/span-private/retune-full-only-private/quality/capture-archive.json). Pour les relire : créer un dossier vide disposant de 254 Mio, puis `python -B full_precision_capture_archive.py --restore DOSSIER` avec le venv modèle. Le script contrôle de nouveau tous les SHA avant/après reconstruction.

## Hypothèse et constat CPU

Le choix autotune `coopmat_acc16` est transporté vers `coopmat` par `net::full_precision` en conservant exactement sa géométrie. Un réglage efficace pour première variante n'est pas nécessairement optimal pour la deuxième. Le témoin fixe 4×8 avait modifié les 24 nœuds du corps. Le plan lecteur strict original et les signatures exactes du TSV prouvent **25** nœuds repliés, dont le dernier `to_pixel` :

| Signature `net::layer_signature` | Nombre | Nœuds |
|---|---:|---|
| `c691f496d4529aec` | 16 | C1/C2 |
| `885049a445dcb42d` | 8 | C3 |
| `b939d2d8960fa8a0` | 1 | to_pixel |

Les trois signatures étaient `coopmat_acc16 4,4,0,0,1` et le plan strict porte exactement `coopmat 4,4,0,0,1`. La première sonde (`full-precision-retune-prepare-v1.json`) a refusé la prémisse 24 ; la version 2 a corrigé cette seule prédiction, sans modifier la règle d'identification. CPU PASS (`full-precision-retune-prepare-v3.json`) : 25 nœuds / 3 signatures, 6 entrées TSV consommées, 37 nœuds et 36 dispatchs, profil NVIDIA 10de:2782, pilote 620.70.06:9b118180, candidats c9 et hachages de l'ensemble des shaders du plan SPAN exactement égaux au catalogue embarqué effectivement lié par la sonde. Cette étape initiale n'avait ouvert aucun appareil GPU.

## Protocole initial

Sonde C++23 Release du code RC11 exact, cache neuf et scope `:precision-full-v1`, tables prédéfinies vides, candidats uniquement sans `low_precision`, trois mesures attendues et 22 réemplois de signature dans une seule session. Ni géométrie 4×8 préférentielle ni choix d'un autre réseau. SHA du plan/TSV et du modèle contrôlés avant et après. Profil réel, UUID RTX 4070 Ti, `verify_artifact`. Les sorties de `network_fidelity` pour référence, témoin et candidat subissent le verdict strict exact existant, aucun repli sur drift ; refus si non finies ou si témoin/candidat ne passent pas. Si choix inchangés on arrête sans plan ; si les géométries diffèrent et seulement si la porte passe, nouvel artefact privé revalidé avant écriture. Journaux bruts et reçu dédiés. Scratch CPU ~17 Mio, pas de copie des poids inutiles.

Commande GPU **seulement après attribution exclusive par le responsable** (les deux verrous sont acquis par le wrapper, durée maximale 480 s) :

```bash
/home/ta2b/.local/share/kirari-modelopt/venv/bin/python -B reports/portabilite-kirari-20261130/span-full-vulkan/full_precision_retune.py --phase tune --local-authorized
```

Un résultat GPU distinct/strict n'est pas une promotion : refaire l'expérience réelle avec le harnais antérieur `rife-fused-diagnostic/span_full_tile_retune_{prepare,run}.py`, dérivé avec le nouveau chemin d'artefact local et le nombre de différences observé. Vérifier graphe et tous les choix hors liste identiques, catalogue des shaders réellement embarqué dans le backend de lecture, sorties natives contre les captures déjà qualifiées sur le cas fixe et Nia réel, même garde indépendante si un octet diffère. Réemployer les sorties témoins existantes ; ne pas relancer ou importer de cache public. ABBA service isolé puis ABBA lecteur même source, module RIFE, mode interpolation, grade OFF, config/profile et règles de cadence. Ne retenir que si qualité préservée et bénéfice lecteur reproduit. Les différences de service/lecteur observées au témoin fixe interdisent une promotion sur le seul microbanc des couches. Ce protocole est accompli dans les reçus ci-dessus ; pas de reroll.
