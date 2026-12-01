#!/usr/bin/env bash
# Side-channel ablations over the A2A stack (src/fpv/README.md, "Side-channel ablations").
# Same trial plan per condition (seed 42, 300 per arm, train split); each condition restarts the
# agents with its settings and writes its own labels file:
#   R0  no mitigation
#   R1  FPV_PAD_BYTES=8192                                (every HTTP body padded to 8 KiB blocks)
#   R2  FPV_PAD_BYTES=8192 FPV_MATCHER_MIN_LATENCY_MS=1000 (plus a 1 s floor on matcher responses)
# Then exports one features CSV per condition and writes the tracked report
# data/quality_reports/side_channel/ablation_report.md. Takes about 2.6 h. Run from the repo root.
set -euo pipefail

# Provenance: results must come from committed code, and the image must be stamped with that commit
# (src/ is bind-mounted, so the stamp is only true if the image was rebuilt after committing).
head=$(git rev-parse --short HEAD)
git diff --quiet HEAD -- src configs docker docker-compose.yml || { echo "uncommitted changes; commit first" >&2; exit 1; }
stamp=$(docker image inspect -f '{{range .Config.Env}}{{println .}}{{end}}' fpv-toolchain:phase1 | sed -n 's/^GIT_COMMIT=//p')
[[ "$stamp" == "$head" ]] || { echo "image GIT_COMMIT=$stamp, HEAD=$head; rebuild (src/fpv/README.md section 2)" >&2; exit 1; }

L=data/labels
mkdir -p "$L" data/quality_reports/side_channel  # as your user, before Docker creates them as root
run() {  # name pad_bytes matcher_min_ms
  export FPV_PAD_BYTES=$2 FPV_MATCHER_MIN_LATENCY_MS=$3
  echo "== $1 FPV_PAD_BYTES=$2 FPV_MATCHER_MIN_LATENCY_MS=$3 start $(date -u +%FT%TZ)"
  docker compose up -d --wait
  docker compose run --rm -T --no-deps harness fpv evaluate --backend a2a --split train --seed 42 --per-arm 300 \
    --labels "$L/ablation_$1.jsonl"
  echo "== $1 done $(date -u +%FT%TZ)"
}
for f in R0 R1 R2; do [[ ! -e "$L/ablation_$f.jsonl" ]] || { echo "$L/ablation_$f.jsonl exists; move it away" >&2; exit 1; }; done
run R0 0 0
run R1 8192 0
run R2 8192 1000
export FPV_PAD_BYTES=0 FPV_MATCHER_MIN_LATENCY_MS=0
docker compose up -d --wait
for f in R0 R1 R2; do
  docker compose run --rm -T --no-deps harness python -m fpv.telemetry_features export \
    --labels "$L/ablation_$f.jsonl" --out "$L/features_ablation_$f.csv"
done
docker compose run --rm -T --no-deps -v "$PWD/data/quality_reports/side_channel:/app/out" harness \
  python -m fpv.telemetry_features ablation --out /app/out/ablation_report.md \
  --condition "R0 none" "$L/features_ablation_R0.csv" \
  --condition "R1 pad 8192" "$L/features_ablation_R1.csv" \
  --condition "R2 pad 8192 + matcher 1000 ms" "$L/features_ablation_R2.csv"
echo "== all done $(date -u +%FT%TZ)"
