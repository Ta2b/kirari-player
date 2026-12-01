# Candidat stable NVIDIA : complexité et qualification — 29/11/2026

Base `d83c3d257fcb780c090e885582ab18261937d4af`, candidat local `ab498d0a413b5235577a6ef0cd91cd955123b417`, onze fichiers, branche propre. Les huit derniers écarts à la règle de complexité sont corrigés, sans élargir la liste des exceptions. Une exception obsolète (voie ONNX unshuffle retirée) est supprimée. Il reste 66 exceptions historiques inchangées. Les deux patches exacts et leurs journaux sont dans le dossier homonyme.

| Fonction | CCN avant → après | Lignes après |
|---|---:|---:|
| `GmfssFusedEngine::try_native` | 31 → 23 | 94 |
| `RifeFusedEngine::try_native` | 28 → 23 | 120 |
| `Net::tune` (CUDA) | 35 → 22 | 67 |
| `rife_verdict::parse` | 49 → 7 | 15 |
| `TensorRtBackend::create` | 27 → 23 | 94 |
| `build_drba_fused` | 31 → 21 | 66 |
| `build_rife_fused` | 28 → 18 | 72 |
| `TfixWindowEngine::try_native` | 29 → 24 | 96 |

Le découpage conserve l'ordre des essais, les marges et les refus GPU, la vérification des formes et du format des moteurs signés, ainsi que la validation des verdicts et la durée de vie des événements. Aucun poids, seuil, calcul ni tactique n'est modifié. La compilation Release Werror passe ; pour `rife_native_net.cu`, ptxas indique 0 octet global et les sorties `cuobjdump` ELF, ressources et SASS (pas de fonction device dans cet objet) sont identiques avant/après. Tous les fichiers sources compilés sont comparés octet à octet à ceux du commit.

## Contrôles et parcours réels

- Les **23 contrôles statiques** de `rules.yml` passent (Lizard épinglé, PowerShell 7.6.6 ; shader compilé avec le compilateur local, pas GCC 13 de la CI). CTest ordinaire : 2 635 réussites, 7 sauts, 0 échec, 138,55 s. Tests NVIDIA RIFE/TemporalFix supplémentaires : 1 365 + 4 183 assertions, 2/2 réussis.
- DistilDRBA : quatre vrais plans neufs attestés par Engine Inspector puis réimportés hors constructeur ; 444 images fraîches. Plan incorrect signé sous clé encodeur : aucun import ; contre-exemple HWC8 refusé et repli planaire effectif (quatre imports, 493 fraîches). RIFE : cinq vrais plans signés réimportés au format HWC8, 27 fraîches, première visible 1,245 s ; cache chaud 0,999 s, zéro import. Mauvais format, absence et plan planaire signé sous identité HWC8 : refus et repli effectifs. Les audits du producteur et les logs sont archivés, aucune clé privée ne l'est.
- RIFE 4.22 Lite 1920×1088 avec SPAN et TemporalFix, SDR sans grade, ×7 sur écran 165 Hz : nouveau verdict gardé après passage froid, première image 7,659 s (434 fraîches) ; reprise validée à 2,932 s (433 fraîches), anciens verdicts intacts, aucun constructeur ni modification de plans. Route mixte 46,6 dB contre TensorRT (seuil 45), passe ×2 de 4,02 à 2,75 ms dans l'essai local. Ce n'est pas un gain attribué à la remise en forme ; le banc réexerce la décision existante.
- GMFSS : deux nouveaux verdicts de mélange du candidat, anciens intacts, 34,805 s première image froide / 22,991 s chaude, 109/108 fraîches, zéro construction/import. Les deux verdicts sont revalidés. Le coût résiduel du réglage des formes n'est pas résolu ; ne pas extrapoler un gain de débit.
- TemporalFix optionnel natif sur la même lecture : encodeur retenu à 65,3 dB, ~0,11 ms contre 0,12 ms ; fenêtre refusée à 41,9/44,2/44,5 dB (seuil 45), donc TensorRT reste en charge. 432 fraîches ; le parcours de rejet qualité a été exécuté, pas le chronométrage de fenêtre native admissible à cette taille. Le comportement stable par défaut n'est pas modifié.

GPU RTX 4070 Ti, pilote 620.70.06, TensorRT 11.3.0 build 99, CUDA 13.5.37 ; aucun autre matériel n'est qualifié par ce banc. Les données de test et les profils sont privés, pas de changement des caches du lecteur habituel.

## Conservation

Archive locale `build/chantier-nvidia/release-stable-ab498d0a` : lecteur `13794e7b068e80af0a1098f77f80d6a018d007f53723f9988c9402b2b8a9d32e`, module NVIDIA `c4ff827f13a0a169099245bc0c6224e3afad57c43a03cf60edf1b9233ad018cf`, Vulkan `47829cb4b2f991ae95f63b2d4daa238ca777bf4cbe7c855d2e9896c5da71336a`, trtexec `5dc30d83cddf13cf09d1b3093e1912f2edbed77930bf00a78002f5617f7f49f8`. Bundle vérifié `release-nvidia-stable-ab498d0a.bundle`, SHA256 `483e21e03089342d02f87eda3347dd6844fafcfc370ede62fe6698dace08d805`, base `17b30e459c6c21dae806b76c848284ba077ebbb7`. 374,9 Mio de duplicats octet-identiques de plans/ONNX générés par les bancs dédupliqués sans supprimer leurs chemins.

Ni publication ni merge. CUDA 13.4 officiel, Windows, autres SM et flux OAuth GitHub restent des prérequis externes. Prochain lot : réduire le réglage GMFSS chaud en reprenant exclusivement des formes exactes validées, avec repli complet et mesure indépendante.
