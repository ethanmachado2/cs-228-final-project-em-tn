#!/usr/bin/env bash
# Observer training data (.kiro/specs/observer-agent, Requirement 9). Per condition (same settings as
# scripts/side_channel_ablations.sh) it restarts the agents and runs:
#   a2a train for each of OBSERVER_EXTRA_SEEDS (default "43 44") and a2a validation seed 42,
#     all 300 per arm with --continue-rejected
#   llm_routed (OBSERVER_LLM_PER_ARM per arm, default 25) over data/labels/ablation_<C>.jsonl and over
#     the validation labels (costs Gemini tokens)
# Then exports one features CSV per labels file (12) and writes data/labels/observer/inputs.txt last.
# Writes only under data/labels/observer/ (plus the temporary data/labels/llm_routed.jsonl, moved away
# at once). Takes roughly 11-18 h. Run from the repo root.
set -euo pipefail
# Provenance: results must come from committed code, and the image must be stamped with that commit
# (src/ is bind-mounted, so the stamp is only true if the image was rebuilt after committing).
head=$(git rev-parse --short HEAD)
git diff --quiet HEAD -- src configs docker docker-compose.yml || { echo "uncommitted changes; commit first" >&2; exit 1; }
stamp=$(docker image inspect -f '{{range .Config.Env}}{{println .}}{{end}}' fpv-toolchain:phase1 | sed -n 's/^GIT_COMMIT=//p')
[[ "$stamp" == "$head" ]] || { echo "image GIT_COMMIT=$stamp, HEAD=$head; rebuild (src/fpv/README.md section 2)" >&2; exit 1; }
L=data/labels
O=$L/observer
SEEDS=${OBSERVER_EXTRA_SEEDS:-"43 44"}
LLM_PER_ARM=${OBSERVER_LLM_PER_ARM:-25}
CONDS="R0 R1 R2"
mkdir -p "$O"  # as your user, before Docker creates it as root
# Refuse to overwrite: every target labels file, the outputs, and both fixed llm_routed.jsonl paths
# (cmd_evaluate_a2a appends to <labels dir>/llm_routed.jsonl).
targets=("$L/llm_routed.jsonl" "$O/llm_routed.jsonl" "$O/inputs.txt")
for c in $CONDS; do
  [[ -e "$L/ablation_$c.jsonl" ]] || { echo "$L/ablation_$c.jsonl missing; run scripts/side_channel_ablations.sh first" >&2; exit 1; }
  for s in $SEEDS; do targets+=("$O/${c}_train_s$s.jsonl"); done
  targets+=("$O/${c}_validation_s42.jsonl" "$O/${c}_train_s42.llm_routed.jsonl" "$O/${c}_validation_s42.llm_routed.jsonl")
done
for f in "${targets[@]}"; do [[ ! -e "$f" ]] || { echo "$f exists; move it away" >&2; exit 1; }; done
ev() { docker compose run --rm -T --no-deps harness fpv evaluate "$@"; }
cond() {  # name pad_bytes matcher_min_ms
  export FPV_PAD_BYTES=$2 FPV_MATCHER_MIN_LATENCY_MS=$3
  echo "== $1 FPV_PAD_BYTES=$2 FPV_MATCHER_MIN_LATENCY_MS=$3 start $(date -u +%FT%TZ)"
  docker compose up -d --wait
  for s in $SEEDS; do
    ev --backend a2a --split train --seed "$s" --per-arm 300 --continue-rejected --labels "$O/$1_train_s$s.jsonl"
  done
  ev --backend a2a --split validation --seed 42 --per-arm 300 --continue-rejected --labels "$O/$1_validation_s42.jsonl"
  ev --backend llm_routed --split train --per-arm "$LLM_PER_ARM" --labels "$L/ablation_$1.jsonl"
  mv "$L/llm_routed.jsonl" "$O/$1_train_s42.llm_routed.jsonl"
  ev --backend llm_routed --split validation --per-arm "$LLM_PER_ARM" --labels "$O/$1_validation_s42.jsonl"
  mv "$O/llm_routed.jsonl" "$O/$1_validation_s42.llm_routed.jsonl"
  echo "== $1 done $(date -u +%FT%TZ)"
}
cond R0 0 0
cond R1 8192 0
cond R2 8192 1000
export FPV_PAD_BYTES=0 FPV_MATCHER_MIN_LATENCY_MS=0
docker compose up -d --wait
inputs=()
for c in $CONDS; do
  for plan in train_s42 $(for s in $SEEDS; do echo "train_s$s"; done) validation_s42; do
    labels=$O/${c}_$plan.jsonl
    [[ $plan == train_s42 ]] && labels=$L/ablation_$c.jsonl
    csv=$O/features_${c}_$plan.csv
    docker compose run --rm -T --no-deps harness python -m fpv.telemetry_features export \
      --labels "$labels" --out "$csv"
    inputs+=("$c $csv")
  done
done
# Last, so a crashed run leaves no inputs file and the trainer's default fails loudly.
printf '%s\n' "${inputs[@]}" > "$O/inputs.txt"
echo "== all done $(date -u +%FT%TZ)"
