# SPAN 1080p — suite de M1, bloc 4 et C64 (pilote prêt)

## Justification

M1 11.5 : 5/5 routes, deux bit-identiques mais plus lentes, trois refus sur la mire à la garde relative ; aucune extension. Nouveau profil `build/chantier-nvidia/lot3-span-m1-1080-fast-20261129/base.profile.json` : 24 C64 **8,014 ms**, huit portes **3,872 ms**, copies concat **0,658 ms**, move Myelin **0,566 ms**, projection conv_cat **0,788 ms**. Ces temps profilés ne sont pas des chronos ABBA et ne s'additionnent pas à une prévision de cadence. Ils motivent désormais un vrai bloc de calcul et les deux ablations ciblées, pas une nouvelle recherche concat. Les limites théoriques et les autres anciens résultats sont dans [`span-balanced-trt115-next-20261129.md`](span-balanced-trt115-next-20261129.md).

`tools/bench/span_native/span_c64_followup.py` ajoute un pilote indépendant à trois phases, réutilisant les fonctions d'E/S HWC8, les gardes relatives et RGB existantes. Ni source lecteur ni scripts M1/qualify_trt_linear ne sont modifiés.

## Phase A — préparation du vrai bloc 4 (CPU seul, hors builder/chronos)

Le script vérifie l'identité M1 (1080p, builder 5/3, SHA du graphe `static.onnx`, vraie entrée déjà identifiée, décision clôturée), et utilise les deux fichiers M1 **déjà existants** : mire `pair-0/input.f16` et vraie image `pair-1/input.f16`. Il refuse les preuves absentes au lieu de générer d'autres données. Préserver le dossier `/tmp/kirari-span-m1-1080-fast-20261129` jusqu'à la fin ; l'archive compacte dans `build/` ne contient pas ces bruts.

Il extrait les sous-graphes ONNX par dépendances exactes, noms inchangés, formes statiques, poids et nœuds vérifiés octet pour octet avec le source :

| Pièce | Entrée(s) | Sortie(s) |
|---|---|---|
| préfixe FP32 CPU | `input` | `x = /block_3/Mul_output_0` |
| bloc entier | x | `g = /block_4/Mul_output_0` |
| tête | x | `h = /block_4/act1_1/Relu_output_0` |
| queue | x, h | g |
| oracle du bloc | x | h, g |

Formes intermédiaires NCHW `1×64×540×960`. Bloc entier = C1/ReLU/C2/ReLU/C3/attention 1×1/Add/Tanh/Mul ; tête = C1/ReLU/C2/ReLU ; queue = C3/attention 1×1/Add/Tanh/Mul. L'extracteur contrôle nombre de nœuds (9,4,5), noms du bloc, poids, inputs/outputs et ONNX checker.

Sur les deux entrées M1 arrondies FP16, le **même préfixe promu FP32** par `fp32.promote` et exécuté par ONNX Runtime **CPUExecutionProvider** donne x3. On l'arrondit **une fois** en FP16, le range en HWC8 physique C64 contigu (aucun padding C64 supplémentaire), puis exécute l'oracle bloc entier en FP32 sur cette entrée demi-précision élargie exactement en f32. Ce n'est pas une capture des activations internes TRT, mais une activation réelle du graphe source, indépendante et identique entre variantes. Conserver tête et porte oracle en F32, x HWC8 en F16, deux cas et SHA. Pas de copies RGB ni d'oracle pleine image réévalué : M1 garde ses propres preuves.

```bash
py=/home/ta2b/ajp-nvof-venv/bin/python
m1=/tmp/kirari-span-m1-1080-fast-20261129
model="$PWD/build/chantier-nvidia/lot0-span-tactics/static.onnx"
trt="$PWD/build/chantier-nvidia/trt-11.5-candidat/oss-build/trtexec"
trial="$(mktemp -d /tmp/kirari-span-c64-followup.XXXXXX)"
"$py" tools/bench/span_native/span_c64_followup.py prepare-block \
  --model "$model" --m1 "$m1" --out "$trial/cpu" --threads 4
```

Ordre de grandeur stockage CPU : 63,28 Mio par activation HWC8, 126,56 Mio par oracle tête et par oracle porte ; **633 Mio pour les deux cas**. Préfixe et oracle CPU en deux sessions ORT, quatre threads, arène désactivée ; mémoire plusieurs Gio et temps à mesurer, aucun ORT exécuté pendant le GPU M3.

## Phase B — bloc réel HWC8 (GPU exclusif)

```bash
"$py" tools/bench/span_native/span_c64_followup.py block \
  --model "$model" --m1 "$m1" --prepared "$trial/cpu" --trtexec "$trt" \
  --out "$trial/block" --iterations 300
```

- Témoin bloc entier 11.5, 5/3, bindings physiques FP16 HWC8 exacts. Deux challengers **one-shot** (pas de reconstruire un témoin route 00) : `-cask_fusion:cost=off` et `-cask_fusion:num_tactics=40`. La porte est déjà fusionnée dans CaskJitConv sur le réseau complet ; aucun engagement de fusion C3+porte. Inspector intégral, noms, I/O, formes, profils min/opt/max, format, tactiques, copie/strides de frontières, pas de conversion cachée.
- Validation CPU indépendante avant tout chrono de candidat : deux cas, **chacun des 64 canaux**, seuil ≥55 dB relatif à `max(1,max(abs(oracle)))`, zéro non-fini, garde Kirari du témoin (perte ≤0,5 dB, max et p99 ≤+10 % avec planchers 0,002/0,0002) globale et par canal. Si le témoin entier est rouge, aucun essai de vitesse. Les bruts des variantes sont lus une seule fois puis leur empreinte conservée ; supprimer seulement les copies temporaires du banc, pas le plan ni les oracles. Le test n'abaisse pas la garde du réseau RGB.
- Présélection 100 mesures des seuls candidats admissibles. Seulement si meilleur p50 ≥5 % devant le témoin : ABBA **sur chacun** des deux cas, 300 mesures, p50/p95/p99, mêmes E/S, capture et absence de transferts (TRT 11.5 utilise déjà CUDA Graph et no DMA par défaut). Verdict robuste si chaque cas gagne ≥5 %, sans recouvrement des p50 de passage et queues p95/p99 médianes ≤ pire témoin. Un gain local ne qualifie pas le réseau complet.
- Témoin de découpe **deux moteurs TRT** C1+C2 et C3/porte. Le fichier HWC8 `head.hwc8.f16` contient la vraie sortie du moteur tête, donnée directement au moteur queue en plus de x3, jamais remplacée par l'oracle arrondi. Gardes : tête contre oracle tête FP32, sortie de la chaîne split contre oracle porte FP32 et témoin bloc entier. Les deux cas doivent passer avant tout chrono split. Chronos tête seule, queue seule, bloc entier séparés, **pas de somme déclarée latence d'une chaîne**. Ce test ne mesure pas encore le vrai consommateur CUDA C3/porte ; si la tête TRT est compétitive, prochain témoin sera cette même tête HWC8 + C3/porte CUDA existant dans un stream et graphe commun. Ne pas développer cet hybride si la tête est déjà plus lente.

`--split-only` permet de mesurer seulement cette découpe (un bloc entier plus deux pièces), sans les deux routes fusion. Default : cinq constructions courtes à quatre conv ou moins ; coût inconnu, ordre de grandeur quelques minutes, pas un résultat. Sortie split conservée par cas (~127 Mio au total), scratch maximum ~190 Mio temporaire. En cumulé avec phase A prévoir **~1 Gio**, avec réserve libre minimale 1,5 Gio. Rapport `decision.json` = recherche de fusion, `split.json` = garde et timings séparés. Les deux doivent être interprétés dans leur propre périmètre.

## Phase C — deux ablations 24×C64 sur le réseau entier (GPU exclusif)

```bash
"$py" tools/bench/span_native/span_c64_followup.py c64 \
  --model "$model" --m1 "$m1" --trtexec "$trt" --out "$trial/c64" --iterations 300
```

Deux constructions directes, `-tactic:global_tactics=off` et `-tactic:tiled_layout=off`, même modèle, même 11.5 binaire et 5/3, même IO RGB linéaire, cache de tactique propre par candidat. Aucun nouvel oracle ni copie du témoin : comparer bruts de M1 et recalculer les métriques publiées **exactement**, refuser si elles divergent, lire ses deux oracles F32 sur place. Parité indépendante GPU par canal RGB **crête 1**, ≥55 dB + garde relative M1 exacte, mêmes critères de présélection/ABBA que le bloc 4. Deux builds ~6–7 minutes d'après 198,85 s baseline M1 (ordre de grandeur), quelques Mio plans et ~60 Mio scratch de dumps séquentiels. Aucune route full autorisée automatiquement.

Archiver GPU/SM/pilote, SDK 11.5 exact, températures/puissance/fréquences avant/après et paires ABBA sans profileur. Le pilote archive commandes, journaux, Inspector, identités, métriques et temps bruts ; aucun `nvidia-smi` concurrent démarré dans ce script pour laisser l'instrumentation de campagne au propriétaire du verrou. Ni cette étude ni une fusion locale verte ne qualifient le lecteur. En cas de gain, faire la chaîne complète et le meilleur natif à E/S et qualité égales, vérifier PTS, retours Wayland, cadence, gain réel du service, VRAM, coupes, seeks, bords et repli. Si deux challengers neutres, garder les résultats négatifs et ne pas balayer plus loin.

Statut : pilote et tests synthétiques CPU légers (7/7) prêts ; aucune extraction réelle, activation ORT, compilation TRT ni exécution GPU effectuée pendant M3. Les modèles et licences restent locaux.

## Résultat matériel bloc 4 (29/11, 01:07)

Préparation réelle CPU des deux cas M1 exit0 (635 Mio, `/tmp/kirari-span-c64-followup.YJrMlC/cpu`). Phase B GPU exit0, cinq plans construits. Archive compacte des commandes/identités/Inspectors/plans et métriques `build/chantier-nvidia/lot3-span-c64-block4-20261129/` ; oracles et activations bruts dans `/tmp`.

| Variante | PSNR minimum 64 canaux mire / réel | Garde | p50 présélection (ms) |
|---|---:|---|---:|
| Bloc entier | 67,494 / 67,836 dB | admissible | 2,06641 |
| `cask_fusion:cost=off` | 67,776 / 67,880 dB | mire relative refusée | — |
| `cask_fusion:num_tactics=40` | 67,494 / 67,836 dB | bit-identique | 2,02759 |
| Tête C1+C2 TRT | 64,533 / 66,545 dB | admissible | — |
| Sortie queue TRT après tête réelle | 67,776 / 67,880 dB | mire relative refusée | — |

Le meilleur candidat est bit-identique, mais gain de présélection ~1,9 %, sous le seuil prospectif 5 %, p99 2,823 contre 2,796 ms ; aucune modification de frontière attestée, pas d'ABBA ni promotion. La découpe tête/queue est numériquement verte sur la vraie image, mais échoue la garde relative sur la mire, donc aucun chrono séparé ni conclusion sur la compétitivité d'un hybride avec CUDA. Ne pas abaisser la garde parce que le min PSNR global semble meilleur : critères par canal, max et p99 demeurent. Phase C, deux ablations C64 entières, est distincte ; aucune route supplémentaire de fusion bloc4 justifiée.

## Résultat matériel C64 entier (29/11, 01:15)

Les deux moteurs 11.5, `global_tactics=off` et `tiled_layout=off`, ont été construits et inspectés ; les tactiques et frontières changent dans les deux cas. Les deux passent sur la vraie image mais sont refusés sur la mire relative : respectivement PSNR min 61,865/62,952 dB, max absolu 0,01803/0,01641 contre 0,01135 pour le témoin M1. Pas de chrono candidat, pas de prétexte pour une extension. Présélection du témoin de ce passage 15,528 ms (ne pas assimiler à une comparaison ABBA entre versions). Phase C exit0 et décision négative ; archive commandes, plans et mesures `build/chantier-nvidia/lot3-span-c64-whole-20261129/`. **Clôturer ce balayage SPAN 11.5** : il a testé concat, coût/nombre de tactiques de porte, découpe, puis deux axes globaux, sans gain admissible robuste. Cela ne prouve pas un plafond atteint. Prochain levier doit être architectural ou une autre partie TensorRT (GMFlow avec garde précision, RIFE batch2), pas une répétition d'axes voisins sans preuve.
