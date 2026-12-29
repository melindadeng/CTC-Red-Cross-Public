"""Stage 5: separate fuzzy child matches from the remaining working data."""

from ..checks.near_duplicates import near_duplicate_checks


def run(context):
    checks = near_duplicate_checks(context.records)
    context.reports["near_duplicates"] = checks
    evidence = checks.set_index("pipeline_row_id")
    for column in ["max_similarity_score", "similar_row_indices"]:
        context.records[column] = context.records.pipeline_row_id.map(evidence[column])
    context.separate(
        context.records.max_similarity_score.gt(0), "flag_near_duplicates", "near_duplicate"
    )
