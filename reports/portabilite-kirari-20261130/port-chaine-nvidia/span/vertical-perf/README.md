# SPAN C64 a32 résident à 960 × 540

Le banc utilise les poids réels B3 C1 d’AnimeJaNai et les activations périodiques FP16 de la qualification Winograd précédente. Les six fichiers de la fixture doivent retrouver leurs empreintes historiques. Les deux Winograd partagent les mêmes poids transformés. Le prévol a vérifié que le packing du 32 × 4 les reproduit au bit près.

| Bras | Tuile de sortie | Fils par groupe | Grille |
|---|---:|---:|---:|
| HALO stock 4×8 | 16 × 32 | 256 | 60 × 17 |
| Winograd N4 | 16 × 8 | 128 | 60 × 68 |
| Winograd 32 × 4 | 32 × 4 | 128 | 30 × 135 |

Le nom HALO 4×8 désigne le sélecteur stock `TM=4, subgroups=8, halo=1`, avec KC16 et un lancement autonome obtenu par spécialisation du GLSL de production. L’empreinte du binaire est celle de la qualification précédente. Les trois bras passent par le même harnais `Network` et gardent entrée, sortie et poids sur le GPU durant les mesures. Le 32 × 4 utilise le shader source du rejeu en un dispatch pleine hauteur avec ABI Vulkan 1.2. La mesure porte sur la convolution suivie de ReLU.

La garde compare les sorties HALO et N4 au bit près aux sorties GPU historiques. Pour le 32 × 4, elle vérifie deux exécutions indépendantes sur les 33 177 600 codes avec l’oracle CPU Winograd et sa borne numérique par élément. Chaque mesure doit ensuite retrouver la sortie de qualité du bras. Les logs se conservent et un seul fichier brut est utilisé. Les quatre phases ABBA et les quatre phases BAAB sont refaites contre chacun des deux témoins. Chaque cellule effectue deux passes de quatre préchauffages puis douze dispatchs mesurés. Une avance p50 d’au moins 5 % à chaque cycle et une hausse de p95 agrégée d’au plus 2 % sont requises contre chaque témoin avant d’essayer le bloc C1/C2 et le lecteur.

```bash
d=reports/portabilite-kirari-20261130/port-chaine-nvidia/span/vertical-perf
s=build/chantier-nvidia/upgrade-11.5-20261130/span-vertical-perf-v1
py=/home/ta2b/.local/share/kirari-modelopt/venv/bin/python
export OPENBLAS_NUM_THREADS=1

# Préparer une seule fois dans un nouveau dossier de travail.
"$py" -B "$d/compare.py" prepare --work "$s"
"$py" -B "$d/compare.py" preflight --work "$s"

# Sous réservation du GPU, dans un nouveau dossier de résultats.
"$py" -B "$d/compare.py" run --work "$s" --out "$d/gpu-v1" --local-authorized
```

Compilation Release avec avertissements bloquants, trois validations SPIR-V, contrôle des grilles et prévol intégral de fixture réussis sur CPU. Les résultats GPU se lisent dans `gpu-v1/summary.json` après exécution.
## Résultat sur RTX 4070 Ti

Les quatre contrôles de qualité passent, dont deux sorties 32×4 identiques entre elles et dans les bornes CPU sur 33 177 600 codes. En ABBA puis BAAB, le 32×4 reste à **1,339 ms** de médiane. Le HALO 4×8 mesure **0,804 ms** et l'ancien vertical N4 **0,834 ms**. Le nouveau 32×4 ne franchit pas la porte de performance. Pour accélérer un rejeu par bandes, la priorité revient au HALO 4×8 avec des liaisons et plages adaptées. [Reçus de parité et timings](gpu-v1/summary.json)

### Plage de lignes avec le HALO stock

La sonde privée conserve le noyau C64, ses poids FP16, sa tuile et ses sommes FP32, avec deux constantes de spécialisation pour la plage NHWC. Elle borne les lectures de halo aux lignes requises. Sur la RTX, la plage non alignée `[127,258[` retourne **8 048 640 codes identiques bit à bit** au HALO pleine hauteur. Les **25 128 960 codes** hors plage conservent leur sentinelle. Le témoin retrouve l'empreinte historique. Le harnais conserve la grille pleine hauteur et les groupes au-delà de la bande sortent immédiatement. Ce passage valide la géométrie et les écritures. L'intégration des frontières FP16 et les mesures dans le rejeu entier restent à faire. [Préparation et vérification](halo_band.py) · [Reçu GPU](../../../../build/chantier-nvidia/upgrade-11.5-20261130/span-vertical-perf-v1/halo-band-v1/quality.json)
