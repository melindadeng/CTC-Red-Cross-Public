"""Identify conflicting DOB inputs without replacing the survey's final DOB."""

import pandas as pd


def add_dob_review_columns(records):
    records = records.copy()
    agreement = pd.to_numeric(records["dob1_and_dob2_agree"], errors="coerce")
    records["dob_agreement_status"] = agreement.map({0: "disagree", 1: "agree"}).fillna("unknown")
    differences = pd.DataFrame(index=records.index)
    for component, maximum in [("day", 31), ("month", 12), ("year", 9998)]:
        columns = [
            f"dob_{component}{suffix}"
            for suffix in ("", "_1", "_2")
            if f"dob_{component}{suffix}" in records.columns
        ]
        values = records[columns].apply(pd.to_numeric, errors="coerce")
        # Ignore missing/unknown sentinels; missing inputs are not disagreements.
        values = values.where(values.ge(1) & values.le(maximum) & values.ne(999))
        differences[component] = values.nunique(axis=1).gt(1)
    records["dob_input_disagreement"] = agreement.eq(0) | differences.any(axis=1)
    return records
