"""Stage 2: collect independent checks and assemble the human-review queue."""

import pandas as pd

from ..checks.duplicates import stage2_candidates
from ..checks.supplemental import supplemental_flags


def run(context):
    mapping = None
    if context.team_map:
        teams = pd.read_csv(context.team_map, dtype="string", keep_default_na=False)
        if teams.KEY.duplicated().any() or teams.KEY.str.strip().eq("").any():
            raise ValueError("Team map KEY must be unique and populated")
        mapping = teams.set_index("KEY").team_catchment.str.strip().to_dict()

    flagged, pairs = supplemental_flags(context.records)
    spatial, children = stage2_candidates(context.records, mapping)
    context.reports.update(
        supplemental=flagged,
        supplemental_pairs=pairs,
        spatial_pairs=spatial,
        household_pairs=children,
    )
    context.candidate_keys = (
        set(flagged.KEY)
        | set(spatial.interview_KEY_1)
        | set(spatial.interview_KEY_2)
        | set(children.interview_KEY)
    )
    context.candidate_keys.discard("")
    spatial_keys = set(spatial.interview_KEY_1) | set(spatial.interview_KEY_2)
    row_reasons = {}
    for row in flagged.to_dict("records"):
        row_reasons.setdefault(row["child_KEY"], set()).update(row["flag_reasons"].split(";"))
    for row in children.to_dict("records"):
        for key in (row["child_KEY_1"], row["child_KEY_2"]):
            row_reasons.setdefault(key, set()).add(row["reason"])
    reasons = context.records.child_KEY.map(
        lambda key: ";".join(sorted(row_reasons.get(key, set())))
    )
    for index in context.records.index[context.records.KEY.isin(spatial_keys)]:
        reasons.loc[index] = ";".join(
            filter(None, [reasons.loc[index], "spatial_duplicate_candidate"])
        )
    context.records["stage2_review_status"] = "not_flagged"
    mask = reasons.ne("")
    context.records.loc[mask, "stage2_review_status"] = "pending"
    context.separate(mask, "stage2", reasons)
    print(
        f"Stage 2: {len(spatial):,} spatial pairs; {len(children):,} household child pairs; "
        f"{len(context.candidate_keys):,} interviews to review"
    )
    print(
        "Team/catchment check:",
        "enabled" if mapping else "unavailable: no verified mapping supplied",
    )
