"""Attach human-review annotations; annotate stage 2 separated records; never silently restore them."""

import pandas as pd


def run(context):
    context.decisions_by_key = {}
    context.review_complete = not context.candidate_keys
    if context.review_decisions:
        decisions = pd.read_csv(context.review_decisions, dtype="string", keep_default_na=False)
        if (
            decisions.KEY.duplicated().any()
            or not decisions.decision.isin(["keep", "exclude"]).all()
            or set(decisions.KEY) != context.candidate_keys
        ):
            raise ValueError(
                "Decisions must cover every candidate KEY exactly once with keep/exclude"
            )
        context.decisions_by_key = decisions.set_index("KEY").decision.to_dict()
        context.review_complete = True
    context.records["review_decision"] = ""
    if "stage2" in context.separated:
        flagged = context.separated["stage2"]
        flagged["review_decision"] = flagged.KEY.map(context.decisions_by_key).fillna("")
        flagged["stage2_review_status"] = "reviewed" if context.review_complete else "pending"
