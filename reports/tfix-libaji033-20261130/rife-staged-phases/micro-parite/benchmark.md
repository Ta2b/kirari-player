# Banc 1080p : noyau D1 et consommateurs natifs

Le banc garde exactement le lancement D1 étroit comparé par la micro-parité : 1920×1088, 8/8/4/2, HWC4, FP16, grille 60×136, 128 fils et 19 824 octets partagés. A et B diffèrent uniquement par l'objet de colle ; les objets des deux consommateurs et de l'emballeur sont communs et épinglés par SHA.

- `glue` : premier noyau, sortie HWC16 et flot compact HWC4.
- `joined` : le vrai noyau convolution 16→32 de pas 2 consomme HWC16 et produit HWC32 en 480×272 ; le vrai noyau `finish_four` consomme cette activation et le flot compact pour écrire l'image FP16. Aucun ResConv, entrée/poids synthétiques, fenêtre entière, warp bilinéaire : c'est un montage réduit de noyaux natifs, pas le dernier bloc RIFE entraîné ni le lecteur.

Lancer depuis la racine. Construction sans GPU : environ 15 Mio de fichiers. Les sorties GPU ne sont pas mises sur disque ; la vérification contrôle chaque mot (préinitialisé à NaN), puis compare quatre SHA-256 de tenseurs entiers. La plus grande copie temporaire hôte fait 16 711 680 octets. Le banc réserve environ 147 Mio d'allocations CUDA, hors contexte et graphes.

```bash
p=reports/tfix-libaji033-20261130/rife-staged-phases/micro-parite
out=$(bash "$p/build.sh" /tmp banc)
"$out/A" --plan && "$out/B" --plan
```

Sous le verrou unique du GPU, sans profilage ni autres essais concurrents :

```bash
set -e
timeout 30s "$out/A" --verify >"$out/A.sig"
timeout 30s "$out/B" --verify >"$out/B.sig"
cmp -- "$out/A.sig" "$out/B.sig"
for pass in A1 B1 B2 A2; do
  timeout 30s "$out/${pass:0:1}" --time >"$out/$pass.csv"
done
python3 -B "$p/resume_banc.py" "$out"
```

Chaque passage enregistre douze mesures en microsecondes par image, pour `glue` puis `joined`. Un CUDA Graph rejoue huit images sur un seul stream, avec quatre rejeux de chauffe avant les événements. Même fixture, buffers et états chauds par bras ; allocations, transferts et empreintes hors chrono. Noter les fréquences, la température et la puissance au niveau du chantier. A1/B1 et B2/A2 sont les paires chronologiques ; pas d'agrégation qui les masque. p95 et p99 interpolés sur ces douze mesures restent descriptifs.

Pour la RTX de référence, [`run-banc-local.sh`](run-banc-local.sh) prend les deux verrous, vérifie les exécutables avec un fichier `sha256sum` préparé avant le banc et refuse la charge de fond au prévol. Il ne stocke que les compteurs GPU, jamais les lignes de commande des applications ouvertes. La sortie doit être neuve, sous `build/chantier-nvidia/upgrade-11.5-20261130/rife-D1-staged-1080-abba-*`. Prévol du 30/11 : refus réel avant tout lancement CUDA, pas de mesure à interpréter.

**30/11, créneau fonctionnel distinct :** les deux exécutables authentifiés ont été rejoués sous les deux verrous en mode `--verify`, sans chronométrage puisque le bureau était actif. Les quatre signatures A/B sont identiques pour flow, conv0, conv1 et image (27 156 480 mots FP16 ; SHA de la liste `43b4e67a327a94f6169bb9c968469fc6812bbc23c3e33d1799a21ecab063e0b5`). Preuves dans `build/chantier-nvidia/upgrade-11.5-20261130/rife-D1-staged-1080-parity-only-20261130/`. Le banc complet garde son prévol strict et répète la parité juste avant le chrono ; aucun verdict de performance.

Seuil fixé avant toute exécution : poursuivre seulement si la médiane de B gagne **au moins 1 % et 5 µs** face à A dans chacune des deux paires, pour `glue` comme pour `joined`. Perte nette et répétée d'un mode : arrêt. Autre résultat sous le seuil, discordance ou dérive des conditions : inconcluant, pas de promotion. Même un passage vert ne remplace pas une comparaison réelle à route inchangée.

**Bureau actif, autorisé par Tatoub.** Série diagnostique distincte, mêmes quatre signatures, signal pratique préfixé max(5 %, 10 µs) et p95 au plus +3 %. Premier ABBA (`rife-D1-staged-1080-abba-desktop-20261130`) inconcluant ; A1 commençait à 495 MHz, après 2835 MHz, donc comparaison initiale fortement biaisée. Seule reprise justifiée : préchauffage préalable des deux binaires puis BAAB inverse (`rife-D1-staged-1080-abba-desktop-warm-20261130`), exit 0. Glue A1/B1 356,602→341,120 µs (+4,34 %), A2/B2 407,104→361,262 (+11,26 %). Joint 630,528→566,564 (+10,14 %) puis 670,208→671,360 (−0,17 %), p95/p99 également non meilleurs sur la deuxième paire. Inconcluant, ne pas poursuivre le tuning de cette variante sous le bureau avec des rerolls. Conserver le noyau témoin ; aucune preuve de gain lecteur.
