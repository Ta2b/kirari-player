# Suite matérielle historique sur le candidat TensorRT 11.5 exact

Statut : préparation CPU compilée et vérifiée, **aucun groupe GPU lancé lors de cette préparation**.
Les 17 groupes historiques sont conservés par nom, ordre, filtre Catch2, label, timeout et code de saut.
Les sources des tests, les oracles et leurs seuils ne sont pas modifiés.

## Isolation minimale

Les six groupes `kirari_backend_tensorrt_tests` ont sept unités de traduction historiques (fixture incluse).
Le script les recompile en Release avec les commandes exactes du candidat, en remplaçant uniquement les
deux définitions `KIRARI_BACKEND_TENSORRT` (stage `bf9eff…`) et `KIRARI_TEST_CACHE_DIR` (cache neuf). Il
relie les mêmes aides et bibliothèques déjà compilées ; aucune compilation CUDA ni copie de runtime.
Les onze autres groupes utilisent leurs binaires historiques du candidat, dont le module référencé est
réauthentifié octet pour octet par rapport au stage, avec `LD_LIBRARY_PATH` sur les huit membres vendor
exacts. Les 17 répertoires de travail et `TMPDIR`, XDG sont privés. Le cache TRT préexistant du build
d'origine est vérifié avant/après sans y écrire.

Mesure CPU : 7 TU, lien et caller ABI, environ 15 s avec parallélisme maximal 2, artefacts 9 047 664 octets
(dossier 8,8 Mio). Le CLI Catch2 du binaire original et du privé a confirmé les listes de noms identiques
pour chacun des six groupes, et CTest `-N` les 17 groupes exacts.

## Certificat DRBA 4K

Le graphe s05 2176×3840 dérivé historiquement par `drba_fused_test.cpp` est bien celui de SHA
`33943bec3fbaf2624673a7311e2ec52a300f2d5dd6e24c2a8ca0e0cee9764648`. Au démarrage de la suite, le
caller privé du **véritable point ABI** `kirari_backend_create_prebuilt_v1` importe le plan compact B,
12 015 780 octets, SHA `17d405f5e76b44230be004cf35e8d0a61c11d4f3ed356d849ec391fe6ef4104d`, sous son
véritable basename portable `kirari-prebuilt-v1-e0fcb9ce3e81e64c2bd9a76f6790749999bf71db0162bc6aaf75b95beca5d45d.engine`.
La garde tactiques + deux mires, contrat I/O et reçu fort doivent être verts. Cette entrée locale est
produite par le module lui-même, aucun fichier de timing ni reçu historique transplanté. Le test inchangé
doit reprendre cette clé pendant sa comparaison 4K au moteur entier, tout en construisant normalement
les autres dimensions et les morceaux fusionnés. La vérification finale exige la preuve de reprise dans
le log CTest, l'empreinte du plan et du reçu inchangées, aucun build sous la clé certifiée.

La liste directement fournie au module est autorisée par ce banc privé (le parcours signé du lecteur a
été testé séparément) et ne constitue pas une signature de release. Le groupe GMFSS fusion 1080T2 exact
n'existe pas parmi ces 17 groupes historiques ; les tests ordinaires GMFSS concernent les noyaux/splats
de petite forme, et l'import certifié + lecture signée GMFSS ont leurs preuves séparées. Aucun seuil ajouté,
supprimé ou modifié pour faire entrer GMFSS dans ce décompte.

## Commandes

Préparation CPU, déjà effectuée pour `hardware-certified-isolated` :

```bash
root=/home/ta2b/Documents/Ultimate-Anime-VideoPlayer
scripts="$root/reports/nvidia-stack-upgrade-20261130"
out="$root/build/chantier-nvidia/upgrade-11.5-20261130/hardware-certified-isolated"
# Seulement pour un nouveau dossier :
# python3 -B "$scripts/prepare-hardware-exact.py" "$out"
python3 -B "$scripts/prepare-hardware-exact.py" --verify "$out"
```

Sur créneau GPU explicitement autorisé seulement, avec au moins 3 Gio disponibles au départ, le script
acquiert les deux verrous existants (ne pas le lancer en les tenant déjà) :

```bash
bash "$scripts/run-hardware-exact.sh" --local-authorized "$out"
```

Sorties : `import-drba.log`, `certified-before.sha256`, `hardware.log`, `hardware.xml`,
`Testing/Temporary/LastTest.log`, `drba-historical-reuse.log`, `hardware-summary.json`, vérification
de l'inventaire stage et cache d'origine avant/après. Les deux seuls skips admis sont les historiques
`nvidia: kirari_app_tests span_compat` et `models: kirari_gpu_span_fp8_tests span_compat`. Toute autre
absence, erreur, fuite de cache ou dérive du plan certifié doit rendre la campagne rouge. Un nouveau
lancement nécessite un autre dossier préparé neuf, pas l'effacement du premier rapport.
