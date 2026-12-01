# Micro-parité RIFE D1 étroit, A0 11.5 / SM89

Lance `glue_staged<4,true,true,1,Acc::kF16>` via `pick_staged_glue`, avec la tuile 16×4, les 128 fils et les 19 824 octets partagés du lecteur. Les deux exécutables ne diffèrent que par l'objet de colle (`A` témoin A0, `B` `staged_grouped`), dont le SHA est épinglé. Pas de poids modèle, moteur TensorRT, reconstruction du lecteur, chronométrage ni changement de route.

**Mesuré sur RTX 4070 Ti (SM89, pilote 620.70.06), 30/11/2026 :** zéro écart contre l'oracle pour chaque bras, sur 27 788 mots FP16 de flot et 22 016 de convolution clairsemée. Les 6 912 mots de convolution dense sont aussi identiques entre A/B. Les deux dumps de 56 716 mots ont le SHA-256 `a71a8c0a5d9c69ea0432f0819721dab061ea3e87b7a89de0f71c97fd0eb02340` (`cmp` = 0). Sur B, zéro erreur `memcheck`, `synccheck`, `initcheck` et zéro alerte `racecheck`. Preuves : `build/chantier-nvidia/upgrade-11.5-20261130/rife-D1-staged-micro-gpu-20261130/`.

- **Oracle CPU indépendant** : grille Z logique, relèvement demi-pixel des quatre Y (8/8/4/2), accumulation FP16, warp bilinéaire des six plans RGB et deux encodages HWC4, instant, masque, attributs. Les données dyadiques évitent les écarts dus aux opérations flottantes contractées. On compare tout le flot compact, y compris autour des jointures de tuiles et sur le dernier pixel impair.
- **Première convolution** : deux banques à un produit exactement représentable par sortie, qui sondent ensemble les 32 canaux (dont le padding) et les 9 prises. Poids ±1, biais non nuls, épilogue sans/après PReLU selon la taille. Le calcul CPU ne dépend pas de l'ordre de réduction du MMA. On teste 64×16 → 32×8 et 71×23 → 36×12 ; la forme impaire est un test du noyau et non une forme modèle supportée par tout le lecteur.
- **Cas dense** : 71×23 avec les deux tranches actives à la fois ; flot contre l'oracle, convolution finie et bit-exacte A/B, pas d'oracle indépendant de la réduction dense FP16. Les sorties sont préempoisonnées et bordées de gardes. Un premier écart CPU/GPU indique le tenseur et `(x,y,c)`.

Depuis la racine, compiler le petit lanceur (sans GPU), puis exécuter sous le verrou GPU du chantier. La construction réserve environ 6 Mio. Chaque dump, sans en-tête, fait exactement 113 432 octets (flot puis convolution par cas dans l'ordre affiché).

```bash
p=reports/tfix-libaji033-20261130/rife-staged-phases/micro-parite
out=$(bash "$p/build.sh")
"$out/A" --cpu && "$out/B" --cpu
```

```bash
timeout 30s "$out/A" "$out/A.bin"; a=$?
timeout 30s "$out/B" "$out/B.bin"; b=$?
cmp -- "$out/A.bin" "$out/B.bin"; c=$?
printf 'A=%s B=%s cmp=%s\n' "$a" "$b" "$c"
test "$a:$b:$c" = 0:0:0
```

Après parité A/B, contrôles du candidat, successivement sous le même verrou :

```bash
status=0
for tool in memcheck racecheck synccheck initcheck; do
  extra=()
  if [[ $tool == initcheck ]]; then extra=(--initcheck-address-space all); fi
  timeout 90s /opt/cuda/bin/compute-sanitizer --error-exitcode 23 --tool "$tool" "${extra[@]}" \
    "$out/B" "$out/B-$tool.bin" >"$out/B-$tool.log" 2>&1 || { status=$?; break; }
done
test "$status" = 0
```

Vérifié séparément sans GPU : oracle CPU seul (GCC 16.2.1), compilation du lanceur (CUDA 13.5.37), petits liens A/B et mêmes empreintes des cinq cas via `--cpu`. Objets de lancement : SM89, 80 → 122 registres, aucun spill ni stack pour le noyau cible ; journaux dans `crd-targeted-build/crd-rife_native_glue.ptxas.log` et `rife-D1-staged-reader-20261130/nvcc.log` sous la racine de la campagne. La parité de la sonde ne qualifie ni les images vidéo, ni la sélection de route du lecteur, ni la performance.

Voir aussi le [banc 1080p](benchmark.md) à noyau isolé et avec consommateurs natifs, sans modifier la recette du lecteur.
