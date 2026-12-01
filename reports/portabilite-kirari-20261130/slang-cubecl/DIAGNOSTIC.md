# Diagnostic FP32 540p sous bureau actif

L'utilisateur a précisé que le bureau restera actif. Cette campagne n'est donc **pas** la qualification de débit sur GPU calme de `PERFORMANCE.md`, mais un diagnostic alterné dans un fond observé. Ne pas promouvoir un backend ni publier un classement à partir de ses chiffres.

`diagnostic_perf.py` ne lance rien par défaut ; le plan à sec a été vérifié. Le mode `--execute` requiert un créneau explicite du coordinateur et acquiert lui-même les deux verrous existants (`/run/user/1000/kirari-banc-zml-1000.lock`, puis `build/chantier-nvidia/rtx.lock`) sans attente. Ne pas l'encapsuler dans un second flock. Il vérifie SHA des fixtures, shaders, binaires et pack Vulkan, identité GPU exacte, puis intégralité de chaque sortie avant d'accepter ses temps (seuils FP32 inchangés : `1e-5 + 2e-5*abs(ref)`, zéro non-fini). Les 14 bras concernés ont déjà été qualifiés à 540p.

Plan court par défaut : lot 4 opérations logiques entre timestamps matériels, 2 passages ×8 fenêtres par run, 4 lots de préchauffage. Pour conv, ordre palindrome `Slang / CubeCL / Vulkan-Q4 WG128 PIX2 / Vulkan / CubeCL / Slang`; pour warp/fused/split ABBA Slang/CubeCL. Vulkan est une variante production fixée à l'avance parmi six conformes, **pas** le meilleur choix calibré sous charge. Total 18 runs, 32 échantillons par backend/op, corrélés à l'intérieur d'un run : rapporter p50/p95 et médianes par run, ne pas prétendre n=32 mesures indépendantes. Une deuxième répétition optionnelle `--rounds 2` inverse l'ordre de départ. Les valeurs sont en µs/travail logique (split = 3 dispatchs), pas en µs par noyau individuel.

Fond : `nvidia-smi` trois relevés avant et après chaque bras (nom, UUID, PCI, état écran, util GPU/mémoire, température, puissance, SM/mem clocks, pstate, mémoire), listes processus de calcul avec PID, nom, mémoire, et CSV brut toutes les 250 ms pendant le run (ces derniers relevés incluent préparation et contrôle du run, pas seulement ses fenêtres). Le script n'attribue pas au bureau l'utilisation mesurée pendant le benchmark, ni ne soustrait arbitrairement un fond. Il marque un bloc homogène *diagnostique seulement* si l'amplitude de la médiane d'utilisation avant les bras ≤10 points, température ≤5°C et identités de processus calcul constantes ; il rapporte aussi plage post et horloges pendant, sans inventer de mesure si non disponible. Toute parité manquée, commande en échec, identité différente ou changement d'identités des processus de calcul pré/post arrête le cycle, sans retry automatique. Les logs, SHA de sorties, p50/p95 et télémétries sont archivés sous le répertoire demandé ; les gros tableaux temporaires vérifiés sont supprimés de leur répertoire de scratch créé pour le bras.

```bash
d="$PWD/reports/portabilite-kirari-20261130/slang-cubecl"
s=/dev/shm/kirari-cubecl.m5uCuD
# Plan seul (CPU) :
python3 "$d/diagnostic_perf.py" "$d/perf-plan-540p.json" "$s/perf-vulkan-witness" \
  "$s/diag-output" "$d/perf-diagnostic-active-20261130"
# Après créneau explicite, les deux locks sont pris par le script :
env VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  PYTHONDONTWRITEBYTECODE=1 python3 "$d/diagnostic_perf.py" "$d/perf-plan-540p.json" \
  "$s/perf-vulkan-witness" "$s/diag-output" "$d/perf-diagnostic-active-20261130" --execute
```

Préparation effectuée CPU : ordre/commandes/empreintes à sec validés, extraction p50 et indicateur de fond testés sur une courte donnée synthétique. Les appels télémétrie et timings sont à exécuter par le coordinateur lors du créneau. Aucune décision de performance possible avant ces reçus.

## Exécution du coordinateur, 30 novembre (bureau actif)

Reçu [`perf-diagnostic-active-20261130/summary.json`](perf-diagnostic-active-20261130/summary.json) : cycle complet, 18/18 commandes exit 0, toutes les parités vertes. p50/p95 GPU en millisecondes par travail logique, 32 mesures/bras, séries imbriquées :

| Opération | Slang p50/p95 | CubeCL p50/p95 | GLSL production Q4 WG128 PIX2 p50/p95 |
|---|---:|---:|---:|
| convolution | 2,450 / 2,987 | 2,485 / 2,873 | 0,819 / 0,947 |
| warp | 0,163 / 0,292 | 0,157 / 0,205 | — |
| chaîne fusionnée | 2,456 / 2,867 | 2,494 / 2,749 | — |
| chaîne séparée | 2,789 / 3,126 | 2,825 / 3,420 | — |

Fond convolution **non homogène** (pré-bras : 30 points d'amplitude, contre seuil 10) ; aucun classement production. Warp/fusion/split passent l'indicateur pré-bras, mais amplitudes post de 28/61/93 points et fréquences variables (mesure globale, calcul du banc compris). Le diagnostic signale un intérêt à garder GLSL réellement optimisé comme témoin convolution et à tester une voie optimisée Slang/CubeCL, pas un défaut intrinsèque des langages. Différences Slang/CubeCL faibles au regard de cette variation ; pas de choix backend. L'alternance sur bureau réellement calme et deux passages retournés restent nécessaires pour une conclusion de débit.
