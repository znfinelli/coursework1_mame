from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import load_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate run summaries into a single CSV.")
    parser.add_argument("--runs-root", default=str(PROJECT_ROOT / "runs"))
    parser.add_argument("--output", default=str(PROJECT_ROOT / "runs_summary.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = []
    for summary_path in Path(args.runs_root).glob("*/summary.json"):
        summary = load_json(summary_path)
        row = {
            "config_name": summary["config_name"],
            "run_dir": summary["run_dir"],
            "best_epoch": summary["best_epoch"],
            "runtime_hms": summary["runtime_hms"],
            "parameters_total": summary["parameters"]["total"],
            "parameters_trainable": summary["parameters"]["trainable"],
        }
        for split in ("val_metrics", "test_metrics"):
            prefix = split.replace("_metrics", "")
            for key, value in summary[split].items():
                row[f"{prefix}_{key}"] = value
        rows.append(row)

    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame = frame.sort_values(["config_name", "test_macro_f1"], ascending=[True, False])
    frame.to_csv(args.output, index=False)
    print(f"Saved summary to {args.output}")


if __name__ == "__main__":
    main()
