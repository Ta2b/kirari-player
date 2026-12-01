# Séquence RTX réservée — qualification TemporalFix Vulkan

Prévol CPU refait le 30/11 après autorisation propriétaire, pendant le banc NVIDIA parent :
les trois harnais de colle, les deux fenêtres S1, le backend privé révisé et le lecteur diagnostic
sont tous passés sans accès GPU. Le scratch privé d'origine est présent (188 Mio), les références
indépendantes en `/tmp/kirari-tfix-window-n2.lA0mNq/fixtures` sont présentes (226 Mio), l'ABI 66,
8 shaders et binaires du reçu relink sont inchangés. Patch lié : SHA256
`608a38e88d9d47edb85a4794084a70cddda3cc4364dc8864e8fe20eca94f3d07`.

Le parent réserve seul la RTX. Aucun de ces lancements n'est permis en concurrence avec un autre
banc. Ils prennent chacun les deux verrous Kirari et vérifient les binaires/oracles/identité RTX ;
le parent est informé de la libération finale. Le résultat est exclusivement fonctionnel, pas un
classement de performances sous bureau graphique actif. Arrêt au premier résultat rouge, aucun
reroll ni modification de garde, logs et sorties brutes disponibles conservés.

## Espace de travail

Au prévol CPU : `/dev/shm` global 4,8 Gio libres, `/tmp` seulement 268 Mio, disque 1,7 Gio. Le quota
effectivement accessible peut être inférieur à `df` ; avant le premier GPU et seulement après
réservation, faire une petite allocation temporaire réelle et la libérer immédiatement, vérifier
que les chemins de sortie sont neufs, conserver uniquement reçus texte sur disque. La colle
960×540 demande au plus 35 869 184 octets de fixture+sortie à la fois (hors petit cache shader) ;
les deux fenêtres indépendantes gardent 15 552 000 octets de brut chacune en RAM, cache éphémère
séparé. Chaque fenêtre privée cold/warm garde ~25 Mo de RGB et impose cache <200 Mio. Le lecteur
diagnostic exige >2 Gio globalement libres avant stage et ne copie que deux binaires/modules ;
poids/luts sont des liens read-only vers le paquet. Ne pas recopier la vidéo ou les oracles.

## Commandes dans l'ordre

Chaque chemin `gpu-*-authorized-v1` était absent au prévol. Une commande qui refuse clôture le
créneau sans lancer les suivantes. Les micro-cas et vraies fenêtres utilisent leurs seuils déjà
figés ; les tests de propriétés, cache et repli font partie des verdicts.

```sh
d="$PWD/reports/portabilite-kirari-20261130/slang-cubecl/tfix-glue"
OPENBLAS_NUM_THREADS=1 python -B "$d/run_quality.py" --local-authorized --real --out "$d/gpu-quality-authorized-v1" &&
OPENBLAS_NUM_THREADS=1 python -B "$d/run_blocks_quality.py" --local-authorized --out "$d/gpu-blocks-authorized-v1" &&
OPENBLAS_NUM_THREADS=1 python -B "$d/run_final_quality.py" --local-authorized --out "$d/gpu-final-authorized-v1" &&
OPENBLAS_NUM_THREADS=1 python -B "$d/window-vulkan/qualify.py" --local-authorized --first 13 --out "$d/window-vulkan/gpu-first013-authorized-v1" &&
OPENBLAS_NUM_THREADS=1 python -B "$d/window-vulkan/qualify.py" --local-authorized --first 2 --out "$d/window-vulkan/gpu-first002-authorized-v1" &&
OPENBLAS_NUM_THREADS=1 python -B "$d/backend-private-reviewed/qualify_private.py" --local-authorized --first 13 --out "$d/backend-private-reviewed/gpu-private-first013-authorized-v1" &&
OPENBLAS_NUM_THREADS=1 python -B "$d/backend-private-reviewed/qualify_private.py" --local-authorized --first 2 --out "$d/backend-private-reviewed/gpu-private-first002-authorized-v1" &&
OPENBLAS_NUM_THREADS=1 python -B "$d/backend-private-reviewed/qualify_reader.py" --local-authorized --out "$d/backend-private-reviewed/gpu-reader-no-span-authorized-v1"
```

Porte 1 : 8 cas pool/pyramides bit-exacts dont 2 réels en forme ; porte 2 : 6 cas blocs X0/X1/X2
parité zone et padding ; porte 3 : 6 cas confiance/mélange bit-exacts. Portes 4–5 : deux oracles
CPU FP32 réels S1 demi-1080p, net et RGB ≥52 dB, pas de non-finis. Portes 6–7 : vrai backend avec
vues validées, offsets, ownership, alias, opt-in fermé, bords répétés, RGB ≥52 dB et cache froid/chaud
5 artefacts de mêmes empreintes. Porte 8 : vrai lecteur no-SPAN, désactivé puis froid tuned puis
injection après vraie fenêtre, réouverture sans TFix au même PTS, nouvelles présentations et cache
inchangé ; pas de `--bench-out` pour préserver le repli. Ces preuves ne valent pas qualification
multi-GPU ni promotion produit.
