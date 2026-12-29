"""Write separate household and child partitions and benchmark tables."""

import pandas as pd

from ..entity_exports import entity_tables
from ..flag_levels import add_reason, benchmark_tables, initialize

EXPLANATIONS = {
    "duration_over_24h": "Interview lasted more than 24 hours.",
    "spatial_duplicate_candidate": "Nearby interviews matched at least two identity categories.",
    "duplicate_child_within_household": "The same child name, birthdate, and sex were entered twice in one interview.",
    "same_household_same_name_dob": "Two children in one interview have identical names and birthdates.",
    "same_household_same_dob_different_names_possible_multiples": "Children share a birthdate but have different names; check for twins/triplets.",
    "dob_entries_disagree": "Entered birthdate components disagree.",
    "same_device_different_days": "Matching child identity was recorded on the same device on different days.",
    "same_device_consecutive_interviews_same_day": "Matching child identity appears in consecutive interviews on the same device/day.",
    "different_devices_about_same_time": "Matching child identity was recorded on different devices within 30 minutes.",
    "different_devices_at_least_one_hour_apart": "Matching child identity was recorded on different devices at least one hour apart.",
    "short_complete_interview": "Interview lasted under two minutes despite meeting all completeness/GPS conditions.",
    "near_duplicate": "Child information has a fuzzy similarity score of at least 0.70 against another remaining record.",
}


def explain(reasons):
    return " ".join(
        EXPLANATIONS.get(reason, reason.replace("_", " "))
        for reason in str(reasons).split(";")
        if reason
    )


def run(context):
    context.verify_conservation()
    context.records["flag_stage"] = ""
    context.records["flag_reasons"] = ""
    context.records["has_flags"] = False
    all_flags = (
        pd.concat(list(context.separated.values()), ignore_index=True)
        if context.separated
        else context.records.iloc[:0].copy()
    )
    all_flags["flag_explanation"] = all_flags.flag_reasons.map(explain)
    context.records["flag_explanation"] = ""
    complete = pd.concat([context.records, all_flags], ignore_index=True)
    initialize(complete)
    # Household flags apply to all siblings, including rows archived earlier.
    hh_reasons = {}
    for key, reasons in zip(complete.KEY, complete.hh_flag_reasons):
        hh_reasons.setdefault(key, set()).update(filter(None, str(reasons).split(";")))
    for reason in sorted({reason for values in hh_reasons.values() for reason in values}):
        keys = {
            key
            for key, values in hh_reasons.items()
            if reason in values and pd.notna(key) and key != ""
        }
        add_reason(complete, complete.KEY.isin(keys), "hh", reason)
    hh, children = benchmark_tables(
        complete, context.reports.get("household_checks_complete", False)
    )
    context.save(hh, "Interview_1_household_benchmark.csv")
    context.save(children, "Interview_1_child_benchmark.csv")
    child_evidence = children.copy()
    by_id = complete.set_index("pipeline_row_id")
    for column in [
        "source_interview_file",
        "source_interview_csv_row",
        "flag_stage",
        "review_decision",
        "max_similarity_score",
        "similar_row_indices",
    ]:
        if column in complete:
            child_evidence[column] = child_evidence.pipeline_row_id.map(by_id[column])
    household_data, child_data = entity_tables(context, hh, child_evidence)
    for data, level in [(household_data, "household"), (child_data, "child")]:
        data["flag_explanation"] = data.flag_reasons.map(explain)
        front = [
            "record_source",
            "KEY",
            "PARENT_KEY",
            "child_KEY",
            "household_KEY",
            "has_flags",
            "pipeline_status",
            "flag_reasons",
            "flag_explanation",
            "hh_flagged",
            "child_flagged",
            "hh_flag_reasons",
            "child_flag_reasons",
        ]
        columns = [c for c in front if c in data] + [c for c in data if c not in front]
        for flagged, suffix in [(True, "flagged"), (False, "unflagged")]:
            partition = data.loc[data.has_flags.eq(flagged), columns]
            context.save(partition, f"Interview_1_{level}_{suffix}.csv")
        print(
            f"{level}: {len(data):,} original records; "
            f"{int(data.has_flags.sum()):,} flagged; {int((~data.has_flags).sum()):,} unflagged"
        )
    print("Final entity exports preserve each source household and child exactly once.")
