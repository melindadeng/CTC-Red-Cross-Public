"""Compare level-specific exports with human retained lists (absence is a proxy)."""

import argparse
from pathlib import Path

import pandas as pd


def evaluate(table, id_column, retained, level):
    if table[id_column].eq("").any() or table[id_column].duplicated().any():
        raise ValueError(f"{level}: identifiers must be unique and populated")
    assessed = table.pipeline_status.isin(["flagged", "unflagged"])
    rows = table.copy()
    rows["human_retained"] = rows[id_column].isin(retained)
    rows["comparison"] = "not_fully_assessed"
    predicted = rows.pipeline_status.eq("flagged")
    removed = ~rows.human_retained
    for mask, label in [
        (predicted & removed, "both_flagged"),
        (predicted & ~removed, "pipeline_only_flagged"),
        (~predicted & removed, "human_only_removed"),
        (~predicted & ~removed, "both_kept"),
    ]:
        rows.loc[assessed & mask, "comparison"] = label
    counts = rows.comparison.value_counts()
    tp, fp, fn, tn = (
        int(counts.get(v, 0))
        for v in ["both_flagged", "pipeline_only_flagged", "human_only_removed", "both_kept"]
    )

    def pct(a, b):
        return round(100 * a / b, 2) if b else None

    summary = dict(
        level=level,
        total=len(rows),
        assessed=int(assessed.sum()),
        not_fully_assessed=int((~assessed).sum()),
        both_flagged=tp,
        pipeline_only_flagged=fp,
        human_only_removed=fn,
        both_kept=tn,
        precision_pct=pct(tp, tp + fp),
        recall_pct=pct(tp, tp + fn),
        unflagged_agreement_pct=pct(tn, tn + fn),
        human_ids_outside_pipeline=len(retained - set(rows[id_column])),
    )
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, required=True)
    parser.add_argument("--human-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must be a new directory")

    def read(p):
        return pd.read_csv(p, dtype="string", keep_default_na=False)

    hh = read(args.outputs / "Interview_1_household_benchmark.csv")
    child = read(args.outputs / "Interview_1_child_benchmark.csv")
    human_hh = read(args.human_dir / "hh_clean_final.csv")
    human_child = read(args.human_dir / "child_clean_final.csv")
    index = human_child.child_index.str.strip()
    if not index.str.fullmatch(r"[1-9]\d*").all():
        raise ValueError("Human child_index must preserve original positive repeat numbering")
    child_ids = human_child.KEY.str.strip() + "/child_repeat[" + index + "]"
    if child_ids.duplicated().any() or not child_ids.isin(child.child_KEY).all():
        raise ValueError(
            "Human child mapping must be unique and fully covered by pipeline child IDs"
        )
    outputs = [
        evaluate(hh, "KEY", set(human_hh.KEY.str.strip()) - {""}, "household"),
        evaluate(child, "child_KEY", set(child_ids), "child"),
    ]
    args.out.mkdir(parents=True)
    for rows, summary in outputs:
        rows.to_csv(args.out / f"{summary['level']}_comparison.csv", index=False)
    summary = pd.DataFrame([s for _, s in outputs])
    summary.to_csv(args.out / "benchmark_metrics.csv", index=False)
    print(summary.to_string(index=False))
    print(
        "Human-file absence is a removal proxy, not an explicit rejection label. Confirm scope and original child_index numbering before treating these metrics as ground truth."
    )


if __name__ == "__main__":
    main()
