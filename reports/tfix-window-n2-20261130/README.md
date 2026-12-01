# TemporalFix S1 : fenêtre réelle N6 contre tête N2 série (30/11/2026)

Projet expérimental **isolé**, pas un changement du lecteur. Le banc tête seule N2 avait signalé deux gains p50 de 24 % sous bureau actif, à sortie exacte ; le parallèle avait perdu 46–50 %. Ici les vraies colles et le consommateur de la tête sont exercés. Les sources RC115 et les plans déjà qualifiés restent inchangés. Voir [`reports/tfix-libaji033-20261130/partitions-head-n2/n6-fixed/README.md`](../tfix-libaji033-20261130/partitions-head-n2/n6-fixed/README.md) pour le signal et les limites du banc tête.

## Contrat et preuves CPU

- 7 images source 1080p, S1 demi-taille réseau 540×960, BT.709 limitée vers RGB48 natif (FFmpeg), puis RGB FP16 CHW. encodeur/pool/pyramides vrais CUDA RC11 ; cache 7 sources et traits résidents ; vraie chaîne `first → B0 → glue → B1 → glue → B2 → conf → head → blend → half_out`.
- Mêmes moteurs encodeur/B0/B1/B2 du cache RC115 combinaison b63 ; SHA des ONNX de cinq morceaux S1 v1.1 fusion1 identiques à ceux du banc N2. Tableau de plans (SHA256 dans `run-under-lock.sh`) : encode `7bba9887…`, B0 `6598ae5d…`, B1 `d872ce07…`, B2 `123d8500…`, tête historique N6 `ee788dc1…`, tête fixe N2 `a0ecae79…`. Le N6 rebâti divergent n'est jamais chargé.
- N6 : `[6,25,270,480]→[6,1,270,480]` ; N2 : trois contextes statiques `[2,25,270,480]→[2,1,270,480]` sur un seul stream, vues contiguës décalées de 12 960 000 et 518 400 octets, 256-octets alignées, **pas** de copie de tête/gather/scatter. Espace de travail commun entre contextes séquentiels, un seul arena fenêtre (98 528 000 octets), layout de cache encodeur 9 640 192 octets/image. Aucun stream de concurrence ajouté (seuls aux déjà déclarés par chaque plan sont reproduits).
- Fixtures reconstruits à partir de la source du banc N2 et manifests historiques `first002`, `first013` : tous les SHA des sept pools et du tenseur fenêtre reproduits ; first002 noir sur les sept images (test nul), first013 réel variable, centre PTS 0,667 s. Oracle indépendant graphe entier S1 promu FP32 ORT 1.32 CPU, puis RGB centre + resize demi-pixel du delta, sans réentraînement ni référence GPU ; voir `fixtures.py` et `fixture-manifest.json`. Le résumé de preuve persiste ici ; les six gros fichiers (225 Mio) en `/tmp/kirari-tfix-window-n2.lA0mNq/fixtures` sont scratch reproductible, pas une dépendance production et ne doivent pas être dupliqués. FFmpeg RGB48 ne reproduit **pas** exactement toute l'ingestion YUV/HDR/presentation du lecteur.

## Qualification RTX réelle — PASS

[`gpu-quality-20261130-rtx/`](gpu-quality-20261130-rtx/) : pilote 620.70.06, RTX 4070 Ti UUID `GPU-734b8f77-0247-bd1e-82eb-5a94bb031e31`, TensorRT 11.5 b63 exact, deux verrous. 2 fenêtres × direct N6/N2, puis 8 replays de graphes (alternance des fenêtres/tables et slots de destination), 10 comparaisons ×4 champs = **40/40 comparaisons FP16 exactes**, zéro différence, sortie complète et intermédiaires finis. Zone et sorties empoisonnées avant chaque exécution, slot inactif gardé, empreintes de cache encodeur/source inchangées. Tous les mots : entrée tête 19 440 000, sortie tête 777 600, net 1 555 200, RGB final 6 220 800. `workspace_bytes=99532800`. Inspector JSON de six moteurs archivés avec logs, plans/SHA, sorties directes brutes et télémétrie. Processeur graphique bureau 22 % avant, 9 % après, aucun chrono dans cette passe.

Oracle CPU fenêtre noire first002 exact ; first013 net **85,02 dB**, |écart|max 0,003640 ; RGB final **84,14 dB**, |écart|max 0,002705. Porte prédéfinie 52 dB passée ; cette porte s'ajoute à l'exactitude N6/N2, ne la remplace pas. PSNR exact 3000 dB convention numérique du script (MSE protégée), équivaut à un MSE nul. Cette épreuve valide le consommateur véritable et le replay avec pointeurs tournants dans le probe ; ne couvre pas seek, erreurs et ring de présentation réel, ni la cadence de lecture. Le répertoire vide `gpu-quality-20261130` est le prévol refusé faute d'accès NVML dans l'environnement restreint, pas une mesure GPU ; reprise matérielle autorisée sous mêmes verrous dans le répertoire `-rtx`.

## Protocole performance, bureau actif (non promotionnel)

`--desktop-diagnostic` répète intégralement la qualité direct+capture avant **tout** chrono, ajoute vérification de l'oracle indépendant dans le C++ même processus, puis mesure la fenêtre non triviale first013 identique, cache encodeur résident, même arena, même table et destination. Événements CUDA autour du replay complet (tous les vrais consommateurs, pas de transferts CPU/table ni encodage source froid). Deux passages ABBA puis BAAB ; 8 warm-ups alternés par bras/passage, 4 avant chaque bras de 60 mesures, 8 runs = 480 échantillons corrélés, 120 par bras/passage. Pour toute décision diagnostique, p50 et p95 ≥5 % meilleurs aux deux passages et p99 non dégradé, identité des processus compute pré/post stable ; aucun résultat de production sous bureau actif. Vérification post-chrono de la sortie/caches/slot. Fond global NVML toutes les 250 ms, snapshots avant/après et processus compute ; les valeurs pendant la série incluent le test, pas une estimation indépendante du bureau. Le moindre échec de parité, oracle, CUDA, structure des échantillons ou télémétrie invalide le passage. Ce protocole n'inclut pas le coût d'encoder (identique), les copies de table ni le consommateur du lecteur après RGB.

```bash
job="$PWD/reports/tfix-window-n2-20261130"
bash "$job/build.sh"                           # compilation CPU uniquement
bash "$job/run-under-lock.sh" --dry-run         # SHA/contrats CPU, pas de GPU
# Après créneau exclusif explicitement autorisé, depuis l'hôte ayant accès à la RTX :
bash "$job/run-under-lock.sh" --local-authorized "$job/gpu-quality-nouvelle"
bash "$job/run-under-lock.sh" --local-authorized "$job/gpu-desktop-20261130" --desktop-diagnostic
```

Pour régénérer le scratch absent, avant créneau, appeler `fixtures.py` avec la venv NVIDIA, `CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2`, destination neuve de 225 Mio ; ajuster une seule fois `fixture` dans `run-under-lock.sh` en gardant les mêmes SHA (celui du manifest aussi). Préférer `/dev/shm` hôte si `/tmp` saturé. Ne pas écraser les traces anciennes ; `window-quality-20261130` conserve le binaire de qualification initiale, SHA `b66314f5…`. Compilation à froid sm89 sans modification des noyaux `tfix_fused_kernels.cu` / `tfix_blend_kernels.cu` : ptxas 0 spill load/store, 20–104 registres, stacks 0–24 octets, logs joints. Le probe utilise API TensorRT `enqueueV3` strictement dimensionnée/strides linéaires, mémoire `kUSER_MANAGED`, capture des contextes à bindings fixes. La course GPU reste sous deux verrous et timeout 150s ; jamais d'auto-retry.

## Diagnostic GPU fenêtre entière (30/11, bureau actif)

Le cache réellement utilisé par RC11 contient **un autre plan N6**, `aji-v3-bcaf…`, SHA `c7e0a946…` ; ne pas remplacer ce plan par le N6 historique `ee788dc…` sans le dire. Les deux témoins ont été testés séparément : même graphe source et 5/3, le N6 stock garde le choix d'E/S par défaut tandis que les plans N2 et N6 historique fixent CHW explicitement. [`gpu-stock-quality-20261130`](gpu-stock-quality-20261130/) : stock N6 vs N2, 40/40 parités exactes, 0 code différent entre les bras, ORT first013 réseau 85,02 dB, RGB 84,14 dB aux deux bras ; first002 noir exact. Les deux séries suivantes requalifient les parités avant et après le chrono, chacune 480 événements CUDA ; fond graphique actif, aucun plafond au repos revendiqué.

| Témoin / passage | N6 p50 / p95 / p99 ms | N2 p50 / p95 / p99 ms | gain p50 | gain p95 |
|---|---:|---:|---:|---:|
| historique ABBA | 2,422 / 2,923 / 9,105 | 2,020 / 2,079 / 2,099 | 16,61 % | 28,87 % |
| historique BAAB | 2,433 / 3,354 / 3,421 | 2,018 / 2,078 / 2,260 | 17,06 % | 38,04 % |
| stock ABBA | 2,346 / 5,874 / 8,122 | 2,024 / 2,071 / 2,088 | 13,71 % | 64,75 % |
| stock BAAB | 2,429 / 3,015 / 3,385 | 2,019 / 2,064 / 2,083 | 16,88 % | 31,53 % |

Reçus [`gpu-desktop-20261130/summary.json`](gpu-desktop-20261130/summary.json) et [`gpu-stock-desktop-20261130/summary.json`](gpu-stock-desktop-20261130/summary.json), données brutes, PTS de fixture, Inspector et hashes. Fond global avant/après 16→4 % puis 21→9 %, processus compute stables ; les 14 relevés à 250 ms pendant chaque campagne incluent le travail de notre banc et ne caractérisent pas le seul bureau. Les p99 élevés N6 ne sont pas attribués à un noyau sans trace. Les deux diagnostics passent les critères ≥5 % p50/p95, p99 non dégradé, mais ne qualifient pas la chaîne lecteur ni un plan N2 rebâti froid. `window-historical-timed-20261130` préserve le binaire de la série historique. Les modes CPU `--dry-run --stock`, GPU `--stock-quality` (si différence elle est rapportée contre oracle des deux bras), `--stock-desktop-diagnostic` (bit-exact obligatoire) utilisent le vrai plan de cache RC11 et n'affectent pas la référence historique.

La prochaine étape est la voie **autonome** dans `TfixWindowEngine`, pas l'import d'un plan de laboratoire. Voir [`candidate/README.md`](candidate/README.md) pour le patch et les stages A/B isolés.
