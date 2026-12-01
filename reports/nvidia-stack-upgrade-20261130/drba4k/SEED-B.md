# DRBA 4K — rejouer le seed 11.5 B sans recherche de tactiques

B et C utilisent les mêmes huit fichiers NVIDIA 11.5 officiels et le même ONNX fixe. Le B froid puis chaud donne 12 015 780 octets, 143 couches, Inspector contextualisé `8e051b8d…`, trois mires vertes. Le C indépendant donne 11 928 876 octets, 138 couches ; sur la mire structurée, le canal bleu atteint une erreur maximale 0,01379128 contre 0,01117063 pour le témoin, plafond historique 0,01317063. Refus malgré une bonne PSNR. La variabilité du timing cache est donc reproduite sur le runtime neuf. Un nouveau SHA de plan seul ne constitue pas un certificat.

L'expérience `seeded.py` valide au préalable chaque preuve B et les huit membres exacts du runtime Ada. Aucun seed 11.3. Elle copie le seed B SHA `3d5fe8181783d7651e8b315f56bba6caac1ee782af237eff6a8dacaff8d59d0d` dans un nouveau cache privé et utilise `--errorOnTimingCacheMiss` aux deux étapes 3/0. Le rapport détaillé du builder et l'Inspector contextualisé doivent être les mêmes que B. Les trois sorties doivent passer de nouveau l'oracle CPU FP32 indépendant **et** être bit-identiques à B (SHA déposés dans `numerical-proof.json`). Le fichier source B n'est jamais modifié. `verify` est CPU uniquement et a réussi (SHA des huit fichiers et preuves vérifiés). Les phases `build` et `qualify` ne sont pas lancées ici.

```sh
root=/home/ta2b/Documents/Ultimate-Anime-VideoPlayer
script="$root/reports/nvidia-stack-upgrade-20261130/drba4k/seeded.py"
py=/home/ta2b/.animejanai-tools/venv-gpu/bin/python
runtime="$root/build/chantier-nvidia/upgrade-11.5-20261130/runtime-exact"
work="$root/build/chantier-nvidia/upgrade-11.5-20261130/drba4k-raw-compact-wheel-seed-b"
common=(--trtexec "$runtime/trtexec" --runtime-dir "$runtime" \
    --model /tmp/kirari-drba4k-prewarm-20261129/model.onnx --work "$work" \
    --inspector /tmp/kirari-drba4k-115-runbook/inspect --mire /tmp/kirari-drba4k-115-runbook/mire)
"$py" "$script" verify "${common[@]}"       # CPU, sûr sans créneau GPU
# Sous les deux verrous habituels et GPU disponible, après accord humain :
"$py" "$script" build "${common[@]}"
"$py" "$script" qualify "${common[@]}"
```

En cas de cache miss, de différence de rapport ou de sortie, arrêter ; ne pas retirer la garde et ne pas remplacer le seed. Si vert, mesurer le plan reconstruit en ABBA contre le compact certifié 11.3 (chacun avec son runtime et constructeur, même triplet). Le seed contient un cache de compilation NVIDIA : sa redistribution n'est pas autorisée par cette expérience. Le producteur peut l'utiliser dans un cache privé pour qualifier un plan, puis proposer un bundle signé distinct 11.5 sous réserve du droit de distribution. Un récepteur doit vérifier le certificat 11.5 (modèle/forme/version/constructeur/Inspector/mires) et ne jamais assimiler une variante 11.3. Sans plan autorisé ou seed exact disponible, conserver le refus, ne pas lancer une recherche froide qui pourrait produire C. Aucun changement produit ni promotion automatique.
