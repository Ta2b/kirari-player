# Arène partial split-K GMFSS — verdict négatif, 30/11/2026

**Arrêt de la piste pour les formes retenues aujourd'hui.** Ni changement produit, ni GPU lancé. Le bénéfice upper bound en mémoire logique de `partial_` est seulement 512 octets cumulés pour la paire et la fusion (deux minima d'allocation de 256 octets) ; pas de preuve d'un gain d'allocation physique ou de débit.

## Évidence

Arbre stable `6a7fe551`, candidat 11.5 `198ac94c`. `gmfss_conv_plan.cu` et `gmfss_pair_native_net.cu` identiques entre les deux (`cmp`, succès). `ConvNet::build` prend le maximum de `partial_of` sur les trois précisions par couche, toutes les jumelles reprennent la configuration ; `tune_fixed` fixe aussi `ksplit=1`. `partial_of` vaut exactement zéro lorsque `ksplit=1`, sinon align256(split × oh × ow × phases × cout × 4). `params_of` donne un pointeur nul si split=1. Les choix `.formes` sont des indications locales correspondant aux réglages testés, pas des décisions de confiance indépendantes.

| Cache | Réseau | Configurations | ksplit = 1 | SHA256 (préfixe) |
|---|---|---:|---:|---|
| `13b3413d` | paire | 27 | 27 | `2bc88b46e6765844` |
| `502204fe` | fusion | 66 | 66 | `27fac549e9392c42` |
| `59789361` | paire | 27 | 27 | `c00a12217a26c911` |
| `d0a1e7ea` | fusion | 66 | 66 | `6b6180c5941b4316` |
| `96510c2d` | paire, candidat 11.5 | 27 | 27 | `7e33b814e17212c6` |
| `6e49f441` | fusion, candidat 11.5 | 66 | 66 | `4732f89f606da377` |
| **Total** | | **279** | **279** | |

Commande de reproduction (sans CUDA, sans poids) depuis la racine :

```sh
python -B reports/tfix-libaji033-20261130/gmfss-arena/arena.py \
  /home/ta2b/.cache/kirari/engines/gmfss-mix-*.formes \
  build/chantier-nvidia/upgrade-11.5-20261130/gmfss-signed-reader/profil/.cache/kirari/engines/*.formes
```

Pour 11.5, `reports/nvidia-stack-upgrade-20261130/gmfss-reader-proof/warm.log` confirme les caches repris, les réseaux natifs retenus, 960×576 interne / 1920×1152 paddé, et l'exécution vraie. La paire a 11 convolutions (2 jumelles), la fusion 45 (23 jumelles) : (11−2)×3=27 et (45−23)×3=66. Tous les indices distincts sont donc couverts dans les fichiers persistants, mais les choix exacts d'un futur re-tuning ou d'un autre SM restent inconnus. Les six mesures supplémentaires de fusion notées lors du warm-up ne sont pas une preuve supplémentaire de forme choisie ; les 66 choix persistés sont attestés. La sortie mémoire n'est pas la VRAM réellement mesurée.

**Contre-exemple conditionnel (pas un choix observé)** : une conv de niveau 0 à 576×960, C64, split=2 demanderait 283115520 octets (270 MiB), ou 1080 MiB pour quatre phases sur les mêmes dimensions de lecture. Ce dernier calcul correspond à une géométrie de PixelShuffle 2, pas au scratch réellement alloué. Un placement ne vaut la peine que sur une route qui choisit split>1 et pour laquelle un trou effectif existe.

## Frontières et risques

- `ConvNet::lifetimes`, `place`, `pack` dans `gmfss_conv_plan.cu` : intervalles inclusifs, tenseurs externes exclus du placement, `io.written` commencent à −1, `io.kept` prolongés jusqu'au nombre de steps. Inutile de répéter cette optimisation déjà en production.
- `run` construit les paramètres à chaque couche. `enqueue` lance le noyau producteur puis `launch_reduce` sur le même stream ; le partial doit vivre jusqu'à la fin du second. La sortie et les entrées doivent être réservées à cette même étape, y compris skip. On ne doit pas simplement choisir un trou à partir des seuls pointeurs des arguments (des tenseurs non lus au step courant peuvent l'être au suivant).
- `plan_join_rings` dans `gmfss_conv_tune.cu` repacke un second jeu d'adresses avec vies prolongées, puis `use_join` échange les plans. Les appels fusionnés utilisent parfois `b.to` comme stockage élargi sur quatre étapes. Le placement d'un scratch doit respecter le **plan actif** et l'union des régions touchées sur tout le dispatch ; à défaut voie séparée. Le plan de la tête planaire, queue pliée, résiduel et queue fusionnée exige le même examen. Les appels `piece>=0` sautent des étapes : inéligibles à une première version tant que leurs ordonnancements ne sont pas certifiés.
- `gmfss_pair_native_net.cu` partage déjà zone et partial entre FeatureNet et MetricNet, séquentiels ; les caractéristiques `io.kept` restent nécessaires jusqu'au dernier noyau unpack, les logits jusqu'à `launch_metric_motion`. Les sorties réutilisées de paire sont d'autres allocations et peuvent survivre jusqu'à une fusion ou une paire suivante. Ne pas les confondre avec une zone morte.
- `gmfss_native_net.cu` possède son propre couple zone/partial ; comparaison limitée à ces deux propriétaires, sans partage proposé entre paire et fusion. `gmfss_pair_engine.cpp` et `gmfss_fused_engine.cpp` lancent l'exécution native sur le stream envoyé par leur appelant. Le plan doit rester immuable tant qu'une capture ou un rejeu CUDA Graph peut le référencer. Rechargement de modèle/recette, fallback, seek, arrêt : attendre le dernier consommateur avant de libérer ou replanifier. Pas de changement interop/ring ni partage concurrent sans preuve.

## Prototype CPU déjà isolé

Le prototype écrit avant le verdict définitif `arena.py` ne constitue pas un changement produit. C'est un modèle de vérification de trous, non un portage : offset aligné, vies inclusives, adresses fixes, fenêtre fusionnée conservatrice, fallback unique du max des demandes non placées. `test_arena.py` teste poison CPU des octets vivants, bornes inclusives, appels fusionnés, zéro split, taille et rejet d'une incohérence. Les cinq tests passent :

```sh
python -B reports/tfix-libaji033-20261130/gmfss-arena/test_arena.py
```

Pas de preuve de gain réutilisation d'activations au-delà du `pack` existant : ni borne ≥10 MiB attestée, ni export complet des plans de vies. Ne pas ajouter de gestionnaire de scratch au lecteur ou poursuivre sur le GPU pour les choix actuels.

## Condition de réouverture

Réouvrir seulement si un export de `ConvNet` sur SM/runtime/profil réellement retenu montre un split>1 avec économies **≥10 MiB**. Export CPU (une ligne région `tensor_id, first, last, offset, bytes, external, kept` ; une ligne dispatch `layer, piece, sums, kind, shape, split, phases, oh, ow, cout, requested_partial, plan_id` ; ajouter toutes adresses touchées et identités de graphes). Comparer `zone+max(partial)` actuel contre `zone+max(fallback)` avec placement indépendant et validation de non-recouvrement ; aucune reconfiguration pendant la capture. Le meilleur contre-argument est que le fallback du plus gros scratch peut rester incontournable même si plusieurs petits tombent dans des trous, donc économie nulle.

Si le seuil est franchi : test A/B baseline vs même kernels/adresses scratch seules changées, bit-identité indépendante, zéro poison/corruption sur bords et formes irrégulières, memcheck/initcheck/racecheck/synccheck, captures/rejeux, pièces ordinaires et fallback, seek/coupe/EOF/changement de recette/export/arrêt, saturation des slots. Release SM exact, preuves ptxas et Engine Inspector si concernés, ABBA verrou GPU, économies de VRAM effectivement observées ≥10 MiB et p95 non dégradé (marge 1 % ou intervalle d'incertitude mesuré, à fixer avant banc). Si un liveness check échoue, économie VRAM inférieure ou p95 rouge, garder l'allocation actuelle. Débit, races GPU et VRAM physique **non mesurés** ici.
