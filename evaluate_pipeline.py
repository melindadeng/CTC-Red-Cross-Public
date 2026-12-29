"""Compare separate household/child pipeline outputs to human retained lists."""

import argparse
from pathlib import Path

import pandas as pd


def read(path, columns=None):
    return pd.read_csv(path, usecols=columns, dtype="string", keep_default_na=False)


def keys(data, column, label):
    if column not in data:
        raise ValueError(f"{label}: missing {column}")
    values = data[column].str.strip()
    if values.eq("").any() or values.duplicated().any():
        raise ValueError(f"{label}: {column} must be unique and populated")
    return set(values)


def evaluate(level, source_ids, human_ids, unflagged, flagged):
    parts = []
    for data, expected in [(unflagged, False), (flagged, True)]:
        label = f"{level} {'flagged' if expected else 'unflagged'}"
        keys(data, "KEY", label)
        if not data.record_source.eq(level).all():
            raise ValueError(f"{label}: record_source must be {level}")
        if not data.has_flags.str.lower().eq(str(expected).lower()).all():
            raise ValueError(f"{label}: has_flags disagrees with partition")
        allowed = ["flagged"] if expected else ["unflagged", "not_fully_assessed"]
        if not data.pipeline_status.isin(allowed).all():
            raise ValueError(f"{label}: unexpected pipeline_status")
        part = data.copy()
        part["source_output_csv"] = (
            f"Interview_1_{level}_{'flagged' if expected else 'unflagged'}.csv"
        )
        part["row_number_in_output_csv"] = range(2, len(part) + 2)
        parts.append(part)
    detail = pd.concat(parts, ignore_index=True)
    output_ids = keys(detail, "KEY", f"{level} combined partitions")
    if output_ids != source_ids:
        raise ValueError(
            f"{level}: partitions differ from original records: {len(source_ids - output_ids)} missing; {len(output_ids - source_ids)} extra"
        )
    outside = human_ids - source_ids
    if outside:
        raise ValueError(
            f"{level}: {len(outside)} human IDs absent from input; reconcile cohort/mapping first"
        )
    detail["human_retained"] = detail.KEY.isin(human_ids)
    assessed = detail.pipeline_status.ne("not_fully_assessed")
    prediction = detail.pipeline_status.eq("flagged")
    removed = ~detail.human_retained
    detail["comparison"] = "not_fully_assessed"
    for mask, name in [
        (prediction & removed, "true_positive"),
        (prediction & ~removed, "false_positive"),
        (~prediction & removed, "false_negative"),
        (~prediction & ~removed, "true_negative"),
    ]:
        detail.loc[assessed & mask, "comparison"] = name
    counts = detail.comparison.value_counts()
    tp, fp, fn, tn = [
        int(counts.get(k, 0))
        for k in ["true_positive", "false_positive", "false_negative", "true_negative"]
    ]

    def pct(a, b):
        return round(100 * a / b, 2) if b else None

    summary = dict(
        record_source=level,
        source_records=len(source_ids),
        human_retained=len(human_ids),
        human_removed_proxy=len(source_ids - human_ids),
        pipeline_flagged=len(flagged),
        pipeline_unflagged=int(detail.pipeline_status.eq("unflagged").sum()),
        not_fully_assessed=int((~assessed).sum()),
        true_positive=tp,
        false_positive=fp,
        false_negative=fn,
        true_negative=tn,
        precision_pct=pct(tp, tp + fp),
        recall_pct=pct(tp, tp + fn),
        unflagged_agreement_pct=pct(tn, tn + fn),
    )
    return detail, summary


def human_child_ids(human, raw):
    keys(human, "CHILD_KEY", "Human child IDs")
    index = human.child_index.str.strip()
    if not index.str.fullmatch(r"[1-9]\d*").all():
        raise ValueError("Human child_index must be a positive original repeat number")
    mapping = human[["CHILD_KEY", "KEY", "child_index"]].copy()
    mapping["source_child_KEY"] = human.KEY.str.strip() + "/child_repeat[" + index + "]"
    ids = keys(mapping, "source_child_KEY", "Reconstructed human child IDs")
    parents = raw.set_index("KEY").PARENT_KEY
    if not ids.issubset(set(parents.index)):
        raise ValueError("Reconstructed human child IDs are not fully covered by source records")
    if not mapping.source_child_KEY.map(parents).eq(human.KEY.str.strip()).all():
        raise ValueError("Human child parent linkage disagrees with source")
    return ids, mapping


def main():
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=base / "outputs/separate_entities")
    parser.add_argument("--input-dir", type=Path, default=base / "data/inputs")
    parser.add_argument("--human-dir", type=Path, default=base / "human_labeled")
    parser.add_argument("--out", type=Path, help="New report folder (default: OUTPUTS/statistics)")
    args = parser.parse_args()
    out = args.out or args.outputs / "statistics"
    if out.exists():
        parser.error("Report directory already exists; use --out with a new directory")
    try:
        hh_raw = read(args.input_dir / "Interview_1(in)_cleaned.csv", ["KEY"])
        child_raw = read(args.input_dir / "Interview_1-child_repeat(in).csv", ["KEY", "PARENT_KEY"])
        raw_hh_ids = keys(hh_raw, "KEY", "Source household")
        raw_child_ids = keys(child_raw, "KEY", "Source child")
        human_hh = read(args.human_dir / "hh_clean_final.csv", ["KEY"])
        hh_ids = keys(human_hh, "KEY", "Human household")
        human_child = read(
            args.human_dir / "child_clean_final.csv", ["CHILD_KEY", "KEY", "child_index"]
        )
        child_ids, mapping = human_child_ids(human_child, child_raw)
        results = []
        for level, source, human in [
            ("household", raw_hh_ids, hh_ids),
            ("child", raw_child_ids, child_ids),
        ]:
            kept = read(args.outputs / f"Interview_1_{level}_unflagged.csv")
            flagged = read(args.outputs / f"Interview_1_{level}_flagged.csv")
            if level == "child":
                for data in (kept, flagged):
                    if not data.child_KEY.eq(data.KEY).all():
                        raise ValueError("Child KEY must equal child_KEY, not household_KEY")
                    if not data.PARENT_KEY.eq(
                        data.KEY.map(child_raw.set_index("KEY").PARENT_KEY)
                    ).all():
                        raise ValueError("Child output parent linkage differs from source")
            results.append(evaluate(level, source, human, kept, flagged))
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(1, f"Comparison failed: {exc}\n")
    out.mkdir(parents=True)
    for detail, summary in results:
        level = summary["record_source"]
        detail.to_csv(out / f"{level}_comparison.csv", index=False)
        for category in ["false_positive", "false_negative", "not_fully_assessed"]:
            detail.loc[detail.comparison.eq(category)].to_csv(
                out / f"{level}_{category}.csv", index=False
            )
    summary = pd.DataFrame([s for _, s in results])
    summary.to_csv(out / "pipeline_statistics.csv", index=False)
    mapping.to_csv(out / "human_child_id_mapping.csv", index=False)
    print(
        summary[
            [
                "record_source",
                "precision_pct",
                "recall_pct",
                "unflagged_agreement_pct",
                "not_fully_assessed",
            ]
        ].to_string(index=False)
    )
    print(f"\nReports: {out}")
    print(
        "Positive = flagged for removal. Human-file absence is only a removal proxy; confirm shared eligibility and original child_index numbering before treating this as ground truth."
    )


if __name__ == "__main__":
    main()
