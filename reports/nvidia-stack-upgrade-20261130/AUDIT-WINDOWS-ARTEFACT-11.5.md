# Windows 11.5 : le premier artefact reste à construire

**11.3 stable : artefacts effectivement présents.** Le [run 46325274678](https://github.com/Ta2b/kirari-player/actions/runs/46325274678) est vert sur `main` à `6a7fe551b8b9d149272efc0d48335818050f08fb` (TensorRT `11.3.0.99`, empreinte Windows `4f03561e7f7e`). L’API GitHub confirme le moteur [15335763913](https://github.com/Ta2b/kirari-player/actions/runs/46325274678/artifacts/15335763913) et le lecteur [15338019427](https://github.com/Ta2b/kirari-player/actions/runs/46325274678/artifacts/15338019427), en plus des PDB. La fumée et les tests Windows sans GPU ont réussi ; les étapes d’attachement/publication ont été sautées. Les archives n’ont pas été téléchargées de nouveau pour cet audit. La RC10 sur ce stable ne qualifie pas le 11.5.

**11.5 candidat : les octets des dépendances et les règles ont été vérifiés, pas le binaire Windows.** L’arbre privé `build/chantier-nvidia/upgrade-11.5-20261130/release-src` épingle CUDA 13.5 / TensorRT `11.5.0.63`. Ses 14 blocs `vendor_file` Windows sont identiques au verrou mesuré, hors ordre et commentaires. Le workflow Windows de cet arbre est identique à celui de `6a7fe551`, pas à celui de l’autre branche ouverte dans le dépôt. Comme au stable, l’archive du moteur ne livre aucun binaire NVIDIA ; le `trtexec.exe` du constructeur est vérifié, déclaré dans l’index et acquis séparément. Les 11 cas PowerShell sur archives factices sous Linux ne sont pas une construction MSVC. `32388ddbdb3d` ne désigne que le patch pile minimal `rebased-src`, pas l’intégration finale. Aucune référence distante du candidat exact n’a été identifiée.

## Premier passage, après autorisation d’une référence distante exacte

Sur la branche de qualification **déjà autorisée et déposée**, vérifier que `expected` est le SHA intégral du commit candidat audité. Ne créer ni tag ni release. Le choix `tensorrt=true` est l’opt-in de compilation déjà accepté pour un artefact CI, sans nouvelle conclusion sur la redistribution. Laisser les deux variantes SPAN expérimentales désactivées pour le premier passage.

```sh
test "$(git ls-remote --exit-code origin "refs/heads/$ref" | cut -f1)" = "$expected" &&
  gh workflow run release-windows.yml -R Ta2b/kirari-player --ref "$ref" \
    -f tag= -F tensorrt=true -F span_fp8=false -F span_fp16=false
```

Retenir l’identifiant du nouveau run (`gh run list -R Ta2b/kirari-player -w release-windows.yml -b "$ref" -c "$expected" -e workflow_dispatch`), vérifier son SHA exact, les jobs garde/empreinte/moteur/lecteur et l’existence des deux artefacts : les étapes d’envoi peuvent échouer sans rendre le run rouge. Archiver l’empreinte effectivement calculée, les SHA des archives et le verrou généré. Si une autre variante du workflow est retenue, vérifier ses entrées sur le commit avant de lancer.

**Ce que prouve un passage vert :** téléchargement SDK verrouillé et compilation réelle Windows MSVC/nvcc ; module PE et constructeur contrôlés (`dumpbin`, dépendances déclarées, provenance spdlog, SHA du constructeur gravé dans le module) ; archive et index contrôlés, ZIP et installeur inventoriés/exécutés avec `--help`, désinstallation et CTest sans GPU. Le mode sans tag ne fusionne pas l’`Index TensorRT` dans le paquet lecteur : les deux artefacts sont indépendants, et ce passage ne vérifie ni installation du moteur depuis une URL signée ni lecture TensorRT.

**Porte suivante sur vraie RTX Windows :** poste autorisé et profil isolé, assembler les deux artefacts en local, installer/charger les dépendances exactes avec le consentement fournisseur, puis vérifier le runtime et le constructeur, première lecture à cache vide et reprise à chaud, échecs et repli Vulkan, cadence/seek/HDR/export selon périmètre. Comparer sur la même carte au témoin 11.3 avec le [protocole Windows/Linux](../../docs/parite-windows-linux.md). Aucun runner Windows GPU du dépôt ni accès à ce poste n’a été établi. Aucun build, déclenchement, dépôt de branche ou publication n’a été effectué ici.
