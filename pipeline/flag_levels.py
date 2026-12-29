"""Preserve the scope of flags independently of row partition membership."""

HOUSEHOLD_REASONS = {"duration_over_24h", "spatial_duplicate_candidate", "short_complete_interview"}


def initialize(data):
    for column in ("hh_flagged", "child_flagged"):
        if column not in data:
            data[column] = False
        data[column] = data[column].fillna(False).astype(bool)
    for column in ("hh_flag_reasons", "child_flag_reasons"):
        if column not in data:
            data[column] = ""
        data[column] = data[column].fillna("")


def add_reason(data, mask, level, reason):
    initialize(data)
    data.loc[mask, f"{level}_flagged"] = True
    data.loc[mask, f"{level}_flag_reasons"] = data.loc[mask, f"{level}_flag_reasons"].map(
        lambda old: ";".join(sorted(set(filter(None, str(old).split(";"))) | {reason}))
    )


def annotate(data):
    initialize(data)
    reasons = data.flag_reasons.fillna("").str.split(";")
    for reason in sorted({r for items in reasons for r in items if r}):
        mask = reasons.map(lambda items: reason in items)
        level = "hh" if reason in HOUSEHOLD_REASONS else "child"
        if level == "child":
            mask &= data.child_KEY.fillna("").ne("") if "child_KEY" in data else False
        add_reason(data, mask, level, reason)


def benchmark_tables(complete, household_checks_complete=False):
    data = complete.copy()
    initialize(data)

    def union(values):
        return ";".join(sorted({r for v in values for r in str(v).split(";") if r}))

    hh = (
        data.loc[data.KEY.fillna("").ne("")]
        .groupby("KEY", sort=True)
        .agg(hh_flagged=("hh_flagged", "any"), hh_flag_reasons=("hh_flag_reasons", union))
    )
    hh["assessment_complete"] = household_checks_complete
    hh["pipeline_status"] = hh.hh_flagged.map(
        {True: "flagged", False: "unflagged" if household_checks_complete else "not_fully_assessed"}
    )
    hh = hh.reset_index()
    hh.insert(0, "record_source", "household")
    children = data.loc[
        data.child_KEY.fillna("").ne(""),
        [
            "child_KEY",
            "KEY",
            "pipeline_row_id",
            "hh_flagged",
            "child_flagged",
            "hh_flag_reasons",
            "child_flag_reasons",
        ],
    ].copy()
    if children.child_KEY.duplicated().any():
        raise ValueError("Duplicate child identifiers in benchmark export")
    children.insert(0, "record_source", "child")
    children["pipeline_flagged"] = children.hh_flagged | children.child_flagged
    children["pipeline_status"] = children.pipeline_flagged.map(
        {True: "flagged", False: "unflagged"}
    )
    return hh, children
