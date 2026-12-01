# Lot 2 — graphes RIFE partitionnés, 29/11/2026

## Contrats et tests

Le même module TensorRT (`523097a9f147edfe1482ade3ba1a129db0ffec1f38d4082ed0ba5c08e92bb9a4`) et le même app (`37aaf3f3244305e05675655c48031679e3308459cdc5df58671be39261fafa9c`) servent les deux bras. B active uniquement `--rife-partitioned-graphs` sur le chemin blocs TensorRT ; A reste monolithique. Archive des binaires : `build/chantier-nvidia/release-b2-partition-20261129/`.

Tests GPU cachés : 4 394 assertions/4 cas verts (registre et partition, notamment égalité octet par octet des sorties image et flot/masque avec banques rotatives, changement de temps, appuis et SPAN), puis 2 106 assertions/3 cas verts et un 4K DistilDRBA sauté faute d'image 4K de fixture. Cache copie privée, original restauré, lien trtexec retiré. Log `build/chantier-nvidia/lot2-trt-capsules-20261129/B2-partition-product-gpu.log` ; archive des plans et Inspector du cache privé `B2-partition-private-cache.tar.zst`.

## ABBA en lecture réelle

RTX 4070 Ti/Linux, 165 Hz, RIFE 4.22 Lite 1920×1088, TemporalFix Light, SPAN natif, SDR/grade OFF, même vidéo et plans, deux chauffes puis quatre passes de 20 s. Six comparaisons de PTS ont 98,09–98,27 % de couverture commune sans erreur de validation. Manifestes et télémétrie dans `build/chantier-nvidia/rife422-partition-abba-20261129/` (profils-caches copiés exclus de cette archive, empreintes conservées).

| Mesure | A (monolithique) | B (partitionné) |
|---|---:|---:|
| Clés de chaîne, par passe | 18 / 18 | 2 / 2 |
| Rejeux de graphe | 376 / 375 | 720 / 719 |
| Refus de préparation | 213 / 213 | 0 / 0 |
| RIFE p50 | 4,086 / 4,101 ms | 4,024 / 4,068 ms |
| RIFE p95 | 6,688 / 6,648 ms | 4,834 / 5,048 ms |
| Images visibles par seconde | 147,17 / 146,77 | 147,07 / 147,36 |

La partition atteint son objectif de stabilité des clés, sans préparation refusée et avec p95 nettement amélioré. Le gain de débit visible n'est pas supérieur au bruit : 0,245 i/s contre ~0,400 i/s de variation. La qualification visuelle indépendante sur chaîne n'est pas incluse (`quality_qualified: false`).

## Décision

Garder l'essai opt-in, aucun changement au profil de release. La qualification GPU sur petites entrées et l'ABBA sont verts au périmètre décrit, mais il reste à vérifier l'équivalence vidéo sur chaîne, les seeks/coupes et les autres routes/modes avant promotion. Priorité actuelle à la stabilité des réseaux dans le candidat nettoyé.
