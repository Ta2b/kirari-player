# RC11 — SPAN B avant l'attente de slot

Le banc compare l'ordonnancement de référence avec `--span-b-ahead`. L'option soumet le corps SPAN de l'image source B dès que la paire est prête, avant de chercher un slot de sortie. Le grade et le premier usage de la sortie suivent la voie existante. Le mode est conditionné à RIFE mouvement, aux instants intermédiaires et à la cadence fixe, avec TemporalFix désactivé. Les journaux du RC11 exact possèdent le compteur `SPAN B : … lancés … parvenus à une soumission d'écriture`, qui atteste l'utilisation effective dans B. Aucun passage de cette ablation sur la recette HDR ×4 n'a été retrouvé.

Le prévol reprend le lecteur public et le module TensorRT 11.5.0.63 déjà authentifiés, les onze plans, les poids, le profil et la LUT du témoin RC11. Il réutilise la commande A de la campagne L2 avec des chemins privés pour les sorties et les réglages. La copie du profil d'essai ne change que le dossier d'installation isolé. Les dossiers de la campagne L2 restent intacts. Le vieux journal RC11 ne contient pas la bannière de démarrage du harnais d'ablation générique actuel. Le banc vérifie l'argv exact et le compteur de soumissions pour identifier les bras.

## Exécution

```bash
job=reports/portabilite-kirari-20261130/diagnostic-nvidia-x4/span-b-ahead
python_rc11=/home/ta2b/.local/share/kirari-nvidia-tools/venv/bin/python
"$python_rc11" -B "$job/run.py"
"$python_rc11" -B "$job/run.py" --local-authorized
```

La première commande prépare exclusivement sur CPU `build/chantier-nvidia/upgrade-11.5-20261130/rc11-user-profile-x4-span-b-ahead-v1`. La seconde prend les deux verrous existants et relève deux chauffes, puis A1/B1/B2/A2. Chaque passage lit six secondes du même PTS 220, SPAN Balanced + RIFE 4.25 ×4, grade HDR avant warp, Show FPS actif et plans en cache seul. Elle applique les mêmes gardes de GPU, de route, de cache et de présentation Wayland que la qualification RC11 de cette recette. Un refus est archivé dans `span-b-ahead-abba/refusal.json`.

## Décision de présélection

- B doit soumettre au moins une écriture provenant de SPAN anticipé avec une avance hôte cumulée positive. A doit suivre la route de référence.
- A1 et A2 doivent rester à 5 % ou moins de dérive pour les p95 de retard et d'intervalle visible, et à 2 % ou moins pour le débit visible.
- B doit réduire d'au moins 5 % le retard p95 face au témoin adjacent dans les deux comparaisons. Les p95/p99 d'intervalle visible peuvent augmenter de 5 % au plus. Les confirmations doivent atteindre 98 % du témoin, et les pertes et échéances manquées rester au plus à son niveau.

Les compteurs d'attente de slot, de SPAN anticipé, les mesures GPU et les confirmations sont conservés par passage. Les GPU stages imbriqués ne sont pas cumulés. La garde de cadence et la qualité numérique indépendantes restent des preuves distinctes.

## Résultat sur RTX 4070 Ti, pilote 620.73.04

Les deux chauffes et les quatre mesures ont passé les gardes fonctionnelles. Les onze plans, le profil, le grade HDR et la grille ×4 étaient conformes. Chaque B a lancé et utilisé **125 SPAN B anticipés**, avec 1 310,9 puis 1 310,4 ms d'avance hôte cumulée jusqu'à la soumission des écritures.

| Mesure | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Instants confirmés sur 576 | 517 | 518 | 518 | 518 |
| Cadence confirmée, i/s | 87,20 | 87,46 | 87,46 | 87,34 |
| Intervalle visible p50 / p95 / p99, ms | 6,070 / 24,251 / 42,427 | 12,118 / 18,183 / 42,425 | 12,119 / 18,180 / 42,426 | 6,067 / 24,251 / 42,455 |
| Retard p95 du lecteur, µs | 611 | 574 | 636 | 577 |
| SPAN natif p50 / p95 GPU, ms | 8,942 / 10,526 | 9,076 / 11,295 | 8,980 / 10,482 | 9,026 / 10,933 |
| Attentes de slot, nombre / temps total en ms | 521 / 5 850,5 | 520 / 5 865,0 | 520 / 5 873,9 | 520 / 5 869,0 |
| Images sautées / manquées | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 |

Les deux B resserrent le milieu de la distribution des intervalles affichés et améliorent le p95 d'environ un rafraîchissement à 165 Hz. Le p99 et le débit restent proches. Le retard p95 change de −6,1 % puis +10,2 %, et les deux témoins divergent de 5,56 %. Le verdict fixé à l’avance est donc rouge. La voie de référence est conservée.

Le [résumé ABBA](../../../../build/chantier-nvidia/upgrade-11.5-20261130/rc11-user-profile-x4-span-b-ahead-v1/span-b-ahead-abba/summary.json) et les relevés bruts sont archivés. Le [premier refus NVML](../../../../build/chantier-nvidia/upgrade-11.5-20261130/rc11-user-profile-x4-span-b-ahead-v1/span-b-ahead-abba-refused-nvml/refusal.json) concernait l'accès à la télémétrie du bac à sable avant tout lancement du lecteur. L'essai matériel sous les mêmes gardes a ensuite terminé sans écarter de mesure.
