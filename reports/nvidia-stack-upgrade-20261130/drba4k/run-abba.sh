#!/usr/bin/env bash
# ABBA/BAAB du vrai compact 11.3 certifié et du vrai compact 11.5 reconstruit par seed strict.
set -euo pipefail
[[ $# == 2 && $1 == --local-authorized ]] || exit 64
root=/home/ta2b/Documents/Ultimate-Anime-VideoPlayer
up="$root/build/chantier-nvidia/upgrade-11.5-20261130"
old="$root/build/chantier-nvidia/pinned-runtime-fixture-20261130/runtime"
new="$up/runtime-exact"
a="$root/build/chantier-nvidia/drba4k-raw-seed-20261129/aji-v3-84a2ffe9e3be28796e16856c01e0be2b6450058a8491115d981d32aac50c3512.engine"
b="$up/drba4k-raw-compact-wheel-seed-b/candidate.engine"
proof="$up/drba4k-raw-compact-wheel-seed-b/seed-exact-proof.json"
inputs=/tmp/kirari-drba4k-prewarm-20261129/real-oracle
out=$(realpath -m -- "$2")
[[ $out == "$up/"* && ! -e $out ]]
[[ $(sha256sum "$a" | cut -d' ' -f1) == 6fe39bbb385f40b58d7afd191100a079c770e240cd0a8f45a41dee3883d9a271 ]]
[[ $(jq -r '.all_eligible and .exact_B_outputs' "$proof") == true ]]
[[ $(sha256sum "$b" | cut -d' ' -f1) == $(jq -r '.plan_sha256' "$proof") ]]
[[ $(sha256sum "$inputs/pair01.f16" | cut -d' ' -f1) == 278c0db3caf3d5641034a67487390de831c6954d68ea6eed33436b0b598a9ee7 ]]
[[ $(sha256sum "$inputs/pair12.f16" | cut -d' ' -f1) == fe3be8548a83e84a4e1d1c9682d946d0ac36cda7273602b1fb8982ae7e63bc1a ]]
exec 9</run/user/1000/kirari-banc-zml-1000.lock; flock -n -x 9
exec 8<"$root/build/chantier-nvidia/rtx.lock"; flock -n -x 8
for name in kirari trtexec nvcc; do rc=0; pgrep -x "$name" >/dev/null || rc=$?; [[ $rc == 1 ]] || exit 75; done
mkdir "$out"
sha256sum -c "$up/gmfss-wheel-seeded-strict/runtime.sha256" > "$out/new-runtime.sha256-check"
while IFS=$'\t' read -r name hash; do [[ $(sha256sum "$old/$name" | cut -d' ' -f1) == "$hash" ]]; done < <(jq -r '.files[]|[.name,.sha256]|@tsv' "$old/../manifest.json")
sha256sum "$a" "$b" "$old/trtexec" "$new/trtexec" "$inputs/pair01.f16" "$inputs/pair12.f16" > "$out/identity.sha256"
i=0
for arm in A B B A B A A B; do
  i=$((i+1)); tag="$i-$arm"
  if [[ $arm == A ]]; then rt=$old; plan=$a; else rt=$new; plan=$b; fi
  nvidia-smi --query-gpu=temperature.gpu,power.draw,clocks.gr,clocks.mem,memory.used --format=csv,noheader > "$out/$tag.gpu-before.csv"
  argv=("$rt/trtexec" "--loadEngine=$plan" "--loadInputs=pair01:$inputs/pair01.f16,pair12:$inputs/pair12.f16" --useCudaGraph --noDataTransfers --warmUp=1000 --duration=0 --iterations=100 "--exportTimes=$out/$tag.json")
  printf '%q ' "${argv[@]}" > "$out/$tag.command.sh"; printf '\n' >> "$out/$tag.command.sh"
  LD_LIBRARY_PATH="$rt" "${argv[@]}" > "$out/$tag.log" 2>&1
  nvidia-smi --query-gpu=temperature.gpu,power.draw,clocks.gr,clocks.mem,memory.used --format=csv,noheader > "$out/$tag.gpu-after.csv"
done
python3 - "$out" <<'PY'
import json, pathlib, statistics, sys
p=pathlib.Path(sys.argv[1]); order='ABBABAAB'; rows=[]
def percentile(x,q):
    x=sorted(x); i=(len(x)-1)*q; lo=int(i); hi=min(lo+1,len(x)-1); return x[lo]+(i-lo)*(x[hi]-x[lo])
for i,arm in enumerate(order,1):
    x=[float(v['computeMs']) for v in json.loads((p/f'{i}-{arm}.json').read_text())]
    assert len(x)>=100 and min(x)>0
    rows.append(dict(arm=arm,n=len(x),p50=percentile(x,.5),p95=percentile(x,.95),p99=percentile(x,.99)))
cycles=[]
for begin in (0,4):
    group=rows[begin:begin+4]; sides={arm:{k:statistics.median(r[k] for r in group if r['arm']==arm) for k in ('p50','p95','p99')} for arm in 'AB'}
    delta={k:100*(sides['B'][k]/sides['A'][k]-1) for k in ('p50','p95','p99')}
    cycles.append(dict(**sides,delta_pct=delta,passed=delta['p50']<=5 and delta['p95']<=5))
ok=all(c['passed'] for c in cycles) and not all(c['delta_pct']['p99']>5 for c in cycles)
report=dict(arms={'A':'TRT11.3 raw compact','B':'TRT11.5 raw compact seed strict'},rows=rows,cycles=cycles,passed=ok)
(p/'report.json').write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report)); sys.exit(0 if ok else 1)
PY
