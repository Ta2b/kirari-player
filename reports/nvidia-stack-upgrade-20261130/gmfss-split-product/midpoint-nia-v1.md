# GMFSS — triplet réel en mouvement, Nia Liston

Préparation CPU du 30/11/2026, sans nouvelle variante moteur, sans NVOF et sans sortie GPU. Les deux autres triplets presque statiques restent des témoins distincts. Cette expérience pose la question de la fidélité réelle sur un plan latéral avec parallaxe, non celle d'un nouveau seuil M3.

## Choix avant comparaison des moteurs

Le fichier remux `/tmp/nia-clean-20261128/nia7-video-only.mkv` n'est plus présent ; le fichier AMZN original cité par `build/chantier-nvidia/nvof-nia7-grillage-lateral-20261128/source-endpoints-20261128/off.command.json` est lisible et authentifié (`d55286ac6edd54be0ca008401a9ad5801da6f32c941da4f481c4efbd4e0ba338`). Il n'a pas été copié ni modifié. Le plan f013–f120 (1 265,556–1 270,019 s) sans coupe intérieure a été mesuré indépendamment le 28/11 (`reports/nvof-decor-20261128/lateral/motion.tsv` et `README.md`). Le point d'ancrage historique de la vidéo continue est 1 266,557 s. Le choix fixé est la **première** triplette consécutive au point d'ancrage : f037, f038, f039 du dump (indices relatifs, et non dans l'épisode). Les deux paires adjacentes doivent présenter le déplacement horizontal résolu du grillage 2,8–3,2 px, du tableau 1,5–1,95 px, écart >0,9 px et déplacement vertical du grillage <0,05 px à la demi-échelle historique.

| Paire | Grillage dx | Tableau dx | Grillage dy | Fraction maxRGB ≥ .05 à 1080p |
|---|---:|---:|---:|---:|
| A→B | 2,952573 | 1,674529 | −0,000983 | 20,6874 % |
| B→C | 2,949247 | 1,736783 | +0,003168 | 20,5910 % |
| A→C | — | — | — | 21,8692 % |

Les déplacements des deux ROI viennent de la mesure CPU historique, pas du futur résultat GMFSS. La fraction RGB mesurée après sélection confirme une image réellement mobile, sans changer le choix ni les gardes. FFprobe confirme trois PTS source consécutifs 1 266 557, 1 266 599, 1 266 640 (timebase 1/1000, PTS = best_effort_timestamp). FFmpeg CPU n9.0.2 a confirmé les mêmes trois PTS dans son propre `showinfo` après seek borné, sans sous-titres, sans piste audio, sans redimensionnement, sans grade. Source SDR 1920×1080, BT.709 plage tv, conversion `gbrpf32le` vers NCHW RGB FP16 `[0,1]`, comme le banc précédent ; ce n'est pas un oracle de colorimétrie du lecteur. Les A/B/C ont trois empreintes distinctes. B est **withheld**, uniquement pour les métriques descriptives, jamais fourni à la paire ni à la fusion. Instant exact `t=42/83` (les mêmes conversions internes de temps que le banc précédent restent en vigueur). Le modèle conserve padding de 36 lignes répliquées en haut/bas à 1152 puis crop 1080 exact.

## Prévol CPU et prochaine commande autorisée uniquement sur réservation

`run_midpoint_nia.py` est un adaptateur mince du harnais `run_midpoint.py` et `midpoint_cpu.py` existants, qui substitue seulement la fixture (source, PTS, hashes) et l'entrée du sous-processus CPU qui doit la valider. Il réutilise le même probe, les deux modules 11.3/11.5, les caches authentifiés, le même plan de fusion 11.5 `03ef8385e64178f1129a19a2591089306fc8d539cde055f18c40d1e8fbf6804d`, le modèle pair/Fusion ONNX indépendant promu FP32 et le vrai softsplat CPU. Les métriques restent inchangées : RGB PSNR/max/p99/SSIM et erreurs régions mouvement/traits, chacun contre le vrai B, puis contre oracle complet FP32 et oracle fusion seul. Aucun seuil M3 modifié.

Prévol terminé : `midpoint-nia-input-v1.json` et `midpoint-nia-preflight-v1.json`. Images brutes conservées exclusivement en RAM `/dev/shm/kirari-gmfss-midpoint-nia-input-v1` (3×12 441 600 octets) et pas dans le dépôt ; aucun pixel distribué. Les SHA de module, probe, softsplat, modèles FP32 source, plans 11.3/11.5 et runtimes ont été vérifiés. Pas de recalcul d'oracle entier ni de construction de plan durant ce prévol.

```sh
D=reports/nvidia-stack-upgrade-20261130/gmfss-split-product
O=build/chantier-nvidia/upgrade-11.5-20261130/gmfss-midpoint-nia-v1
# CPU préparé (pas de reroll):
/home/ta2b/ajp-nvof-venv/bin/python -B "$D/run_midpoint_nia.py" --prepare
/home/ta2b/ajp-nvof-venv/bin/python -B "$D/run_midpoint_nia.py" --preflight
# GPU : seulement après autorisation explicite et deux verrous communs.
python -B "$D/run_midpoint_nia.py" --gpu-local-authorized --allow-graphics-load --out "$O"
# Après libération RTX : oracles CPU séparés et comparaison.
python -B "$D/run_midpoint_nia.py" --cpu --out "$O"
```

Le harnais préserve les échecs, deadlines, logs, caches avant/après. Un unique triplet, pas de sélection a posteriori d'une autre image ni relance pour obtenir de meilleurs scores. Les deux routes peuvent être comparées avec cohérence de produit ; la qualité réelle du stock, de son approximation et de l'oracle FP32 ne sont pas synonymes de qualité perçue universelle.

## Captures et oracle CPU : résultats

La réservation unique GPU a terminé exit 0 (quatre opérations capture/fusion 11.3/11.5), 8 plans 11.3 et 3 plans 11.5 **inchangés**, fusion commune `03ef…`. RTX libérée avant démarrage CPU. Les deux oracles CPU de fusion sur les payloads réellement produits sont verts. Résultats bruts sous `build/chantier-nvidia/upgrade-11.5-20261130/gmfss-midpoint-nia-v1/real37/comparison-fusion-only/metrics.json` :

| Comparaison | PSNR RGB dB | Max abs | p99 abs | SSIM local RGB |
|---|---|---:|---:|---:|
| 11.3 vs B réel | 20,105 / 20,205 / 21,406 | .95876 | .43127 | .77050 |
| 11.5 vs B réel | 20,110 / 20,213 / 21,408 | .95241 | .43066 | .77021 |
| 11.3 vs 11.5 | 43,452 / 43,300 / 44,010 | .25830 | .03131 | .99811 |
| 11.3 vs son oracle fusion CPU | 73,738 / 73,751 / 74,354 | .00747 | .0008604 | — |
| 11.5 vs son oracle fusion CPU | 73,725 / 73,732 / 74,342 | .00670 | .0008638 | — |

La différence entre les routes est substantielle localement malgré le score moyen presque inchangé contre le vrai B ; la fusion commune est cohérente avec ses deux oracles conditionnés. Cela n'établit pas quelle paire est la plus proche du FP32 intégral. Le plan est très difficile (PSNR contre B réel autour de 20 dB et mouvement large) ; le modèle et les conditions de génération de B restent des explications distinctes d'une approximation de précision.

L'oracle CPU complet a rencontré deux refus d'écriture du softsplat indépendant, après calcul ORT paire réussi. Premier `ref-splat exit2`, `écriture oracle` ; le scratch historique était automatiquement purgé. Une reprise mécanique CPU seule explicitement autorisée (`--resume-cpu-oracle`), même entrée, modèles et binaire, confirme les **14/14 SHA** sorties de paire bit-identiques à la première exécution. La seconde écriture échoue de nouveau exit2 au dernier `warped1_3.f32`, 6 168 576 octets sur 26 542 080, tandis que les sept autres sorties complètes sont présentes. `cpu-oracle-reprise-v2.json` conserve la taille de tous les fichiers et le moniteur de capacité `capacity-v2.jsonl` : minimum 5 113 081 856 octets libres sur le tmpfs, donc aucune saturation globale observée ; fichier partiel bien inférieur à la limite 192 Mio/fichier. Le binaire exact n'expose pas l'errno et `strace` est absent, la cause précise reste inconnue. Le fragment partiel SHA `f2bb5e99fa51ea0ff9fc89c1130415ebbfa022205754a7f77c31c5b25a2c448d` a été attesté, puis le scratch privé de 947 Mio de cette seule reprise a été libéré sur instruction ; les deux reçus de paire, rapports et captures fusion demeurent. Aucun nouveau jeu de données ni nouvelle exécution GPU. Il ne faut pas classer le résultat fusion-only comme un oracle complet ; au présent arrêt, **comparaison à l'oracle FP32 intégral indisponible**, route GMFSS toujours non qualifiée par M3.
