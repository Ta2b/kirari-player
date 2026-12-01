# TemporalFix Vulkan privé : niveaux S1 / S2 / S3

Portage CPU ciblé au-dessus du correctif S1 déjà qualifié isolément (patch base
`1683e0c0b5bc9474004f207f0b911992b391be843e353bb88d8c081c1215d68b`). Aucun code
de production, aucun GPU, pas de promotion. Même réseau à demi-taille 960×540 pour
image de travail 1920×1080 ; mode pleine taille et autres résolutions restent refusés.

## Preuve structurelle

`audit_levels.py` → `level-audit.json` (ONNX 1.23.2) : les trois sources SHA stock ont
chacune 1761 nœuds identiques octet pour octet, mêmes opsets, I/O, 84 initializers de
mêmes noms/types/formes. Les 84 valeurs apprises changent entre S1 et S2/S3, mais la
partition en cinq graphes en consomme chacune une fois avec **octets exacts** de la
source correspondante. Les cinq morceaux ont la même topologie entre niveaux. Les
30 importations Vulkan historiques direct/cooperative ont passé les mêmes frontières :

| Pièce | Entrée FP16 | Sortie FP16 |
|---|---|---|
| Encodeur | 1×3×540×960 | 1×4×540×960 |
| Bloc0 | 6×15×68×120 | 6×11×17×30 |
| Bloc1 | 6×26×135×240 | 6×11×34×60 |
| Bloc2 | 6×26×270×480 | 6×11×68×120 |
| Confiance | 6×25×270×480 | 6×1×270×480 |

Donc mêmes shaders de colle, forme, layout, cap et garde de propriété/plage que S1.
Cela prouve la compatibilité structurelle, **pas** la qualité des trois niveaux.

## Delta et gardes

Trois fichiers seulement : table SHA des 15 graphes répartie sur trois lignes, chargeur
qui exige une ligne homogène et le suffixe du modèle source dans le manifeste dérivé,
et suppression du refus `Light` seul dans la route app privée. Les rôles dérivent
du même ONNX dans `load_fused`; le stem SHA16 et les noms de tous les morceaux exacts
empêchent de réutiliser une fenêtre S1 renommée sous S2 ou de mélanger ses poids. Le
digest intégral des octets de chaque morceau est vérifié comme avant. S1 conserve
ses clés `private3-{fixed,tuned}` ; pour S2/S3, les stems et SHA distincts donnent
des clés déjà distinctes. Le refus runtime désactive prudemment le TemporalFix privé
dans la même séance comme auparavant ; aucun changement NVIDIA ou UI publique.

- RED original : `red/run.log` refuse le premier S2 authentique.
- GREEN final : `green-v2/run.log` passe les six manifestes et quinze pièces,
  24 substitutions de morceau inter-niveaux et les renommages inter-niveaux sont refusés.
- 4 TU Release -O3 -Werror compilées dans `objects-v2`, détails `compile-receipt-v2.json`.
  Le premier essai de compilation a révélé `-Wrestrict` dans la concaténation de stem,
  corrigée sans allocation ; preuve rouge conservée dans `objects`.
- `tfix-private-levels-delta.patch` testé `git apply --check` puis appliqué dans une
  copie temporaire, SHA des trois résultats exacts (`patch-receipt.json`).

## Relink et oracles CPU

`relink-receipt.json` : module, lecteur, lecteur diagnostic et harnais isolé relinkés
en Release, 162 128 802 octets dans le disque privé. Les 44 membres backend, 222 app et
222 app diagnostic sont vérifiés individuellement ; tous non remplacés restent
byte-exacts. ABI66/layout `b7be1118b57903de`, archive compute/shaders corrigés réutilisés
exactement. Le harnais est recompilé explicitement avec le nouveau header.

`oracle-s2.json`, `oracle-s3.json` : deux fenêtres historiques first013/002 par modèle,
whole ONNX promu FP32 par le même outil de référence. Réutilisation des RGB FP16
archivés exacts : l'algorithme historique convertit RGB48→FP16 avant le pool ; les sept
SHA de pool et celui de concat sont vérifiés égaux aux captures originales pour chaque
fenêtre. ORT CPU uniquement, deux threads, nice10, deux processus séquentiels, limite
5 Gio d'espace virtuel et pic mesuré 1,31 Gio RSS. Quatre références net + RGB propres
aux nouveaux modèles, 124 416 000 octets dans un scratch disque privé, pas de copie des
RGB historiques. Ne jamais comparer S2/S3 à S1 ni réutiliser les plans S1.

`preflight-s2.json`, `preflight-s3.json` donnent les chemins et SHA exacts avant épreuve.
Ordre par modèle : vrai froid first013, chaud first013 (sortie et plans byte-exacts),
chaud first002 (même cache, autre fenêtre). Garde 52 dB et tests de refus, propriété,
offsets, alias, namespace et bord répété du harnais S1 inchangés. Deux verrous, aucun
chrono de débit, 150 Mio par scratch vérifiés à chaque phase, délai 180s par phase.
Arrêt au premier rouge, pas de relance pour sélectionner un résultat.

```sh
d="$PWD/reports/portabilite-kirari-20261130/slang-cubecl/tfix-glue/backend-private-levels-v1"
# CPU uniquement, nouveau reçu
python -B "$d/qualify_levels.py" --level s2 --out "$d/preflight-s2-new.json"
# GPU seulement après réservation, un niveau à la fois
# python -B "$d/qualify_levels.py" --level s2 --local-authorized --out "$d/gpu-s2-v1"
# python -B "$d/qualify_levels.py" --level s3 --local-authorized --out "$d/gpu-s3-v1"
```

## Qualification isolée réelle

Les deux passages autorisés sur la RTX 4070 Ti / 620.70.06 sont terminés **6/6 verts**,
`gpu-s2-v1/summary.json` et `gpu-s3-v1/summary.json` (pas de mesure de débit, bureau actif).

| Niveau | first013 froid/chaud PSNR | Max erreur | P99 erreur | first002 chaud |
|---|---:|---:|---:|---|
| Normal S2 | 84,361411 dB | 0,000627875 | 0,000236332 | résidu zéro |
| Strong S3 | 84,315843 dB | 0,001049429 | 0,000237703 | résidu zéro |

Le SHA RGB de first013 reste identique froid/chaud par niveau, et leurs cinq artefacts
distincts (2 018 340 octets chacun en total) restent identiques pendant les trois passes.
Les deux first002 ne reconstruisent rien ; le résidu zéro est un résultat de cet oracle,
pas un nouveau seuil. Tous les contrôles propriétaire/offsets/alias, opt-in fermé et
clés fixed/tuned, bords répétés passent. Scratch terminal <41 MB/niveau. Garde52 dB
inchangée ; pas de généralisation aux autres GPU ni aux autres formes.

Restent lecteur réel no-SPAN S2/S3 et qualification de performances (y compris tuned).
Le test combiné SPAN/RIFE de S1 est encore en échec de préparation OFF, distinct de cette
preuve. Aucun mode de production modifié ni activé.

## Stage compatible bibliothèques publiques RC11

L'application publique RC11 byte-exacte **ne peut pas** lancer TemporalFix Vulkan :
`rc115-stack-only-candidate/src/app/play/chain_temporal.cpp:186` refuse les backends
autres que TensorRT, et n'a pas le trial privé. Substituer seulement le module laisse
ce refus intact malgré l'ABI compatible ; public exact + module privé reste témoin OFF.

`stage_public_libs.py` vérifie l'archive publique SHA `8db4095b…6217`, chaque membre
extrait (15 bibliothèques, 16 modèles et autres ressources), puis crée deux stages disque
privés à partir de copies exécutables et liens vers les actifs publics, sans modification
des actifs (SHA avant/après). `public-libs-stage-receipt.json` : `ldd -r` sans symbole
manquant sur le diagnostic levels et le module ; AV/SDL/libplacebo/libshaderc résolus
dans le paquet RC11 authentifié, ABI66/layout `b7be1118b57903de`, version CPU passée.
Seul le diagnostic privé reconnaît `KIRARI_AB_TFIX_VK_PRIVATE` sans modifier l'app publique.

`preflight-public-libs-combined-s1.json` prépare un vrai test OFF→S1 chaud avec le même
diagnostic privé et les mêmes libs publiques, deux plans stock et cinq plans S1 tuned,
trois caches compilation stock authentifiés, deux bras `--no-shot-cuts` (pas de pré-analyse
indépendante contrairement au test précédent), grade OFF, aucun `--bench-out` (repli
normal), 2×6s PTS220, même garde de présentation et cap90s, scratch disque 150 Mio.
Le test est conditionnel : aucune phase ON si OFF ne démarre pas. Normal et Strong
tuned n'ont pas de cache chaud attesté ; ils nécessiteront des constructions distinctes
après le témoin, jamais réutiliser leurs artefacts fixed isolés comme tuned.

```sh
# CPU prévol, nouveau reçu ; GPU uniquement après réservation.
python -B "$d/qualify_publiclibs_combined.py" --out "$d/preflight-public-libs-new.json"
# python -B "$d/qualify_publiclibs_combined.py" --local-authorized --out "$d/gpu-publiclibs-combined-s1-v1"
```
