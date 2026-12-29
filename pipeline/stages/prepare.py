"""Clean nonoverlapping base/1 child columns and join children to interviews."""

import re

import pandas as pd

from ..checks.dob import add_dob_review_columns


def load_inputs(context):
    """Read source exports as strings, preserving blanks."""
    base_dir = context.input_dir
    interview_path = base_dir / "Interview_1(in)_cleaned.csv"
    child_path = base_dir / "Interview_1-child_repeat(in).csv"
    read_options = {"dtype": "string", "keep_default_na": False, "low_memory": False}
    interviews = pd.read_csv(interview_path, **read_options)
    children = pd.read_csv(child_path, **read_options)
    interviews["source_interview_file"] = interview_path.name
    interviews["source_interview_csv_row"] = range(2, len(interviews) + 2)
    children["source_child_file"] = child_path.name
    children["source_child_csv_row"] = range(2, len(children) + 2)
    return interviews, children


def flag_long_interviews(interviews):
    """Annotate durations over 24 hours; retain every interview and child."""
    interviews = interviews.copy()
    starts = pd.to_datetime(interviews["start"], format="ISO8601", utc=True, errors="coerce")
    ends = pd.to_datetime(interviews["end"], format="ISO8601", utc=True, errors="coerce")
    interviews["flag_duration_over_24h"] = (ends - starts).gt(pd.Timedelta(hours=24))
    print(
        f"Flagged {int(interviews.flag_duration_over_24h.sum()):,} interviews over 24 hours; all retained"
    )
    return interviews


def clean_child_columns(children):
    """Fill nonoverlapping base values; preserve all original columns and audit changes."""
    cleaned_children = children.copy()
    audit = []

    # Only merge a base with its trailing-1 variant; do not merge siblings or
    # other numbered columns. Even matching values count as overlapping entries.
    for variant in children.columns:
        match = re.fullmatch(r"(.+?)[._]?1", variant)
        if match is None or match[1] not in children.columns:
            continue
        base = match[1]
        left = children[base].str.strip()
        right = children[variant].str.strip()
        both = left.ne("") & right.ne("")
        overlap_count = int(both.sum())
        audit.append(
            {
                "base_column": base,
                "variant_column": variant,
                "base_populated_rows": int(left.ne("").sum()),
                "variant_populated_rows": int(right.ne("").sum()),
                "overlapping_rows": overlap_count,
                "conflicting_rows": int((both & left.ne(right)).sum()),
                "action": "merged" if overlap_count == 0 else "kept_separate",
            }
        )
        if overlap_count:
            continue
        merged = children[base].copy()
        fill = left.eq("") & right.ne("")
        merged.loc[fill] = children.loc[fill, variant]
        for column in (base, variant):
            populated = children[column].str.strip().ne("")
            assert merged[populated].equals(children.loc[populated, column])
        cleaned_children[base] = merged

    audit_df = pd.DataFrame(
        audit,
        columns=[
            "base_column",
            "variant_column",
            "base_populated_rows",
            "variant_populated_rows",
            "overlapping_rows",
            "conflicting_rows",
            "action",
        ],
    )
    assert len(cleaned_children) == len(children)
    for column in cleaned_children.columns:
        if column not in set(audit_df.loc[audit_df["action"].eq("merged"), "base_column"]):
            assert cleaned_children[column].equals(children[column])
    return add_dob_review_columns(cleaned_children), audit_df


def merge_records(interviews, cleaned_children):
    """Validate keys and retain all parent/child records in an outer join."""
    # Validate linkage before writing outputs; blank keys cannot identify a record.
    if interviews["KEY"].str.strip().eq("").any() or interviews["KEY"].duplicated().any():
        raise ValueError("Interview KEY must be populated and unique.")
    if cleaned_children["PARENT_KEY"].str.strip().eq("").any():
        raise ValueError("Child PARENT_KEY must be populated.")
    if (
        cleaned_children["KEY"].str.strip().eq("").any()
        or cleaned_children["KEY"].duplicated().any()
    ):
        raise ValueError("Child KEY must be populated and unique.")

    # Keep interview names intact and explicitly label colliding child columns.
    renames = {
        column: f"child_{column}"
        for column in cleaned_children.columns
        if column in interviews.columns
    }
    child_for_join = cleaned_children.rename(columns=renames)
    if not child_for_join.columns.is_unique or set(renames.values()) & set(interviews.columns):
        raise ValueError("Renaming shared child columns would create duplicate names.")

    # Full outer join retains interviews without children and any orphan children.
    # Each child remains one row; interview details repeat for multiple children.
    merged = interviews.merge(
        child_for_join,
        left_on="KEY",
        right_on="PARENT_KEY",
        how="outer",
        validate="one_to_many",
        indicator="record_link_status",
        sort=False,
    )
    merged["record_link_status"] = merged["record_link_status"].cat.rename_categories(
        {
            "left_only": "interview_without_child",
            "right_only": "child_without_interview",
            "both": "matched",
        }
    )
    child_key_column = renames.get("KEY", "KEY")
    child_rows = merged[child_key_column].notna()
    assert int(child_rows.sum()) == len(cleaned_children)
    assert set(merged.loc[child_rows, child_key_column]) == set(cleaned_children["KEY"])
    assert set(merged["KEY"].dropna()) == set(interviews["KEY"])
    assert not merged.loc[child_rows, child_key_column].duplicated().any()
    return merged


def run(context):
    """Preparation order; transformations are independently callable/testable."""
    interviews, children = load_inputs(context)
    context.reports["household_source"] = interviews.copy()
    interviews = flag_long_interviews(interviews)
    cleaned_children, audit = clean_child_columns(children)
    context.reports["child_source"] = cleaned_children.copy()
    merged = merge_records(interviews, cleaned_children)
    merged["pipeline_row_id"] = range(1, len(merged) + 1)
    context.reports["child_cleaning_audit"] = audit
    # Match the former CSV round trip: all downstream fields are strings/blanks.
    context.records = merged.astype("string").fillna("")
    print(
        f"Merged {len(interviews):,} interviews and {len(children):,} children into {len(merged):,} rows"
    )

    context.track_records()
    context.separate(
        context.records.flag_duration_over_24h.eq("True"), "preparation", "duration_over_24h"
    )
