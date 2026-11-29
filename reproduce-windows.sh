#!/usr/bin/env bash
# In Git Bash, run: bash reproduce-windows.sh
set -euo pipefail

usage() {
    echo "Usage: bash reproduce-windows.sh [--smoke]"
    echo "Default: train a ResNet on PathMNIST, evaluate all 7,180 test patches, render the report."
    echo "--smoke: check the environment and model on tiny synthetic inputs."
}

case "${1:-}" in
    "") mode=full ;;
    --smoke) mode=smoke ;;
    --help|-h) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac
if (( $# > 1 )); then usage >&2; exit 2; fi

if ! command -v pixi >/dev/null; then
    echo "Install Pixi in PowerShell: winget install --id prefix-dev.pixi -e" >&2
    echo "Then reopen Git Bash and rerun this script." >&2
    exit 1
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_url=https://github.com/hzzzzzhappy/cbio7501-mnist-resnet.git
if [[ -f "$script_dir/pixi.lock" && -f "$script_dir/scripts/train_resnet.py" && -f "$script_dir/scripts/download_data.py" ]]; then
    cd -- "$script_dir"
else
    # Also support a reviewer who downloads just this shell script.
    project_dir="$PWD/cbio7501-mnist-resnet"
    if [[ ! -e "$project_dir" ]]; then
        git clone --depth 1 "$repo_url" "$project_dir"
    elif [[ "$(git -C "$project_dir" remote get-url origin 2>/dev/null || true)" != "$repo_url" ]]; then
        echo "The destination already exists: $project_dir. Run from a different folder." >&2
        exit 1
    fi
    cd -- "$project_dir"
fi

if [[ "$mode" == smoke ]]; then
    echo "Running the synthetic smoke test."
    pixi run --locked smoke
    exit 0
fi

echo "Running the full PathMNIST experiment from the locked Pixi environment."
pixi run --locked reproduce
pixi run --locked python - <<'PY'
import json
from pathlib import Path

path = Path("results/metrics.json")
metrics = json.loads(path.read_text(encoding="utf-8"))
matrix = metrics["confusion_matrix_true_rows_predicted_columns"]
total = sum(sum(row) for row in matrix)
if not metrics["data"].startswith("PathMNIST") or len(matrix) != 9 or any(len(row) != 9 for row in matrix) or total != 7180:
    raise SystemExit("Expected a 9 by 9 confusion matrix for all 7,180 PathMNIST test patches.")
correct = sum(matrix[k][k] for k in range(9))
if abs(correct / total - metrics["test"]["accuracy"]) > 1e-9:
    raise SystemExit("The confusion matrix and reported accuracy disagree.")
print(f"Test accuracy: {correct:,}/{total:,} ({correct/total:.2%}), macro-F1 {metrics['test']['macro_f1']:.3f}")
for error in metrics["most_frequent_errors"][:1]:
    print(f"Most frequent error: {error['true']} predicted as {error['predicted']} ({error['count']} patches)")
print(f"Full results: {path.resolve()}")
print(f"Report: {Path('reports/pathmnist-report.html').resolve()}")
PY
