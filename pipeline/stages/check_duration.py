"""Stage 3: check only records that passed earlier stages."""

import pandas as pd

from ..checks.duration import duration_checks
from ..flag_levels import add_reason


def run(context):
    # Use every original row so a child-specific earlier flag cannot hide
    # household completeness evidence or prevent its household assessment.
    complete = pd.concat([context.records, *context.separated.values()], ignore_index=True)
    checks = duration_checks(complete)
    short_keys = set(checks.loc[checks.stage3_short_complete_interview, "KEY"])
    for data in [context.records, *context.separated.values()]:
        add_reason(data, data.KEY.isin(short_keys), "hh", "short_complete_interview")
    context.reports["household_checks_complete"] = True
    checks["stage2_review_status"] = checks.KEY.map(
        lambda key: "reviewed"
        if context.review_complete and key in context.candidate_keys
        else "pending"
        if key in context.candidate_keys
        else "not_flagged"
    )
    spatial = context.reports["spatial_pairs"]
    checks["stage2_spatial_candidate"] = checks.KEY.isin(
        set(spatial.interview_KEY_1) | set(spatial.interview_KEY_2)
    )
    checks["stage2_household_child_candidate"] = checks.KEY.isin(
        set(context.reports["household_pairs"].interview_KEY)
    )
    checks["stage2_supplemental_candidate"] = checks.KEY.isin(
        set(context.reports["supplemental"].KEY)
    )
    context.reports["duration"] = checks
    for column in checks.columns:
        if column != "KEY":
            context.records[column] = context.records.KEY.map(checks.set_index("KEY")[column])
    short = context.records.stage3_short_complete_interview.fillna(False).astype(bool)
    context.separate(short, "stage3", "short_complete_interview")
