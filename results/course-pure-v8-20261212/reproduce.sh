#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
root=$PWD
reference=results/course-pure-v8-20261212
if (( $# < 1 || $# > 3 )); then
    echo "Usage: $0 OUTPUT_DIR [BASE_CHECKPOINT] [ADAPTER_DIR]" >&2
    exit 2
fi
output=$1
checkpoint=${2:-downloads/openvla-7b}
adapter=${3:-$(cat "$reference/final.adapter")}
python=${PYTHON_BIN:-venv_openvla/bin/python}

sha256sum --quiet -c "$reference/locked_inputs.sha256"
(cd "$adapter" && sha256sum --quiet -c "$root/$reference/adapter.sha256")
mkdir -p -- "$(dirname "$output")"
mkdir -- "$output"
for model in base final; do
    extra=()
    if [[ "$model" == final ]]; then
        extra=(--adapter-path "$adapter")
    fi
    mkdir -- "$output/$model"
    "$python" -u scripts/evaluate_openvla.py \
        --checkpoint "$checkpoint" --model-label "$model" --blur-sigma 1.5 \
        --unnorm-key bridge_orig --stage-timing --split formal \
        --config "$reference/eval_states.json" --episodes-csv "$output/$model/episodes.csv" \
        --summary-csv "$output/$model/results.csv" --video-dir "$output/$model/videos" \
        "${extra[@]}" 2>&1 | tee "$output/$model/eval.log"
    "$python" "$reference/verify.py" "$reference/eval_states.json" heldout "$model" "$output/$model"
done
"$python" "$reference/summarize.py" "$output" --adapter "$adapter" > "$output/paired_report.json"
cat "$output/paired_report.json"
