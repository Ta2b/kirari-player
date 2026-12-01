# Import signé des cinq plans TemporalFix fusionnés — 29/11/2026

## Périmètre

Candidat de départ `64af5782509565157ef261428672fee6a8a4ee6c` (branche de release intacte), copie de qualification `/tmp/kirari-rife-verdict-v3.9Xrwaa/src`. RTX 4070 Ti, SM 8.9, TensorRT 11.3.0 build 99, lecteur Release, constructeur absent dans chaque consommateur. Les cinq plans préexistants sont attestés par leur SHA, les journaux de construction et les rapports Engine Inspector (empreintes dans `tfix-split-import-64af-20261129/prebuilt-tfix.provenance.json`). Aucun changement de noyau, poids, précision ni tactique. La clé utilisée est exclusivement une clé de test privée isolée sous `/tmp`.

### Diagnostic et décision

Sur 64af exact, le test avec les cinq plans signés disponibles échoue : le constructeur est désactivé, le graphe fusionné est refusé et la lecture continue sans TemporalFix. Le code n'autorise pas les plans fractionnés à l'import, car le simple chargement TensorRT ne prouve pas leur contrat de forme.

Le patch `tfix-split-import-64af-20261129.patch` établit un contrat unique pour chaque pièce (construction, import et chargeur) : une entrée, une sortie, FP16, rang 4, dimensions exactes, rangement planaire, entrées réellement statiques (pas seulement OPT), noms d'entrée et de sortie conformes au ONNX. La même vérification est appliquée à une nouvelle construction avant publication de son identité portable. Les autres réseaux fractionnés restent volontairement non importables. Le patch a passé `git apply --check` sur 64af, SHA-256 `242366821b992241d723fbfad018f07c87231f262f31a5d27644c66ad67a3319`.

## Résultats de lecture réelle

Source identique 1920×1080, clip lot 2, une seconde, 24 images, TemporalFix Strong demi (réseau 960×540), sans SPAN ni interpolation. Les preuves de présentation sont exigées dans le pilote existant `tools/bench/nvidia_prebuilt_reuse.py` ; les profils sont vierges sauf le passage chaud. Le binaire normal reste intact et seul le module expérimental est utilisé (`d6382c32710903177e9fd7ae26c30f29ca01583fb47402dd6f8507a9f17554b1`).

| Essai | Plans locaux valides | Images fraîches | Première présentation |
|---|---:|---:|---:|
| Signé froid | 5 importés | 23 | 1 146,805 ms |
| Chaud | 5 réutilisés sans réimport | 24 | 914,902 ms |
| Dernière pièce altérée | 4 seulement | 24 | 1 098,099 ms |
| Signature fausse | 0 | 24 | 1 018,695 ms |
| Clé révoquée | 0 | 24 | 1 025,874 ms |
| Paquet absent | 0 | 23 | 1 021,180 ms |
| Mauvaise résolution | 0 | 24 | 1 002,628 ms |
| Plan valide de bloc 0 signé sous la clé d'encodeur | 0 | 24 | 1 011,978 ms |

Les deux passages positifs ont réellement exécuté les stages encodeur et fenêtre TemporalFix. Les six refus ont effectivement repris la lecture sans TemporalFix, sans publication d'un plan invalide ni recours au constructeur. L'ultime contrôle négatif utilise de vrais octets TensorRT, une signature valide et la bonne identité de recette : seul le contrat de liaison permet de le refuser. Il ne faut pas confondre le cas de mauvaise résolution (absence d'identité correspondante) et ce cas d'incompatibilité de plan. Ces temps de démarrage sont des observations de qualification, pas des benchmarks comparatifs.

Reproduction : préparer un lecteur de test avec `tools/bench/nvidia_prebuilt_e2e.py prepare`, fabriquer les cinq plans depuis `reports/nvidia-prebuilt-tfix-s3-producer-20261129.log` et le cache source avec `bundle --strict-provenance`, signer le manifeste avec la clé de ce lecteur seulement, exécuter `nvidia_prebuilt_reuse.py --recipe tfix-strong-half --seconds 1 --present wayland --require-feedback`, puis le contrôle `check_wrong_binding.py` dans le dossier de travail privé. Journaux et résultats bruts dans `tfix-split-import-64af-20261129/` ; aucune clé privée archivée.

## Limites

Le test numérique GPU `[.tfix_fused]` passe (4 183 assertions, un cas, exit 0). Il compare graphe entier et fenêtres fusionnées, pleine et demi-résolution, avec adresses tournantes, changement de contenu et de voie. Il a construit sept plans froids (dont les cinq morceaux), tous inspectés et publiés, et réutilisé les morceaux identiques dans la variante pleine. Suite de non-régression avec accès au pilote : **2 632 réussites, 7 sauts, 0 échec** (2 639 tests, 132,49 s, exit 0). La tentative en environnement restreint avait échoué sur `VK_ERROR_INCOMPATIBLE_DRIVER`, sans que ce défaut de contexte se reproduise avec le pilote.

Le patch exact (cinq fichiers comparés octet pour octet) est intégré dans le successeur local `2377775578ead84c756b7e705079d66d34e23af1`, branche `codex/release-nvidia-stable`. Binaries et bundle vérifiés : `build/chantier-nvidia/release-stable-23777755` et `release-nvidia-stable-23777755.bundle` (SHA-256 `c01e1bbeb8d0e27c5a7671cc2eb9869bcfbd03ba03f99ef1f9b56ae49656ed9e`). L'ancien 64af est préservé. Aucun changement dans main ou publication distante. La qualification du packaging officiel CUDA 13.4 et des autres plateformes reste indépendante et obligatoire. Ne pas élargir à RIFE, GMFSS, DistilDRBA fusionnés sans leur contrat spécifique.
