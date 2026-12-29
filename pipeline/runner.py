"""The execution order lives here. Insert a named step between any two steps."""

from .stages import (
    apply_review,
    check_duration,
    export_results,
    flag_near_duplicates,
    identify_candidates,
    prepare,
)

STEPS = (
    ("Prepare and merge inputs", prepare.run),
    ("Stage 2: identify review candidates", identify_candidates.run),
    ("Apply human review decisions", apply_review.run),
    ("Stage 3: check interview duration", check_duration.run),
    ("Stage 5: flag possible duplicate children", flag_near_duplicates.run),
    ("Export remaining data and separated flags", export_results.run),
)


def run_pipeline(context, steps=None):
    """Each step receives the same explicit context and runs synchronously."""
    context.output_dir.mkdir(parents=True, exist_ok=True)
    steps = STEPS if steps is None else steps
    for number, (name, function) in enumerate(steps, 1):
        print(f"\n[{number}/{len(steps)}] {name}", flush=True)
        if context.source_identity.empty and not context.records.empty:
            context.track_records()
        function(context)
        if context.source_identity.empty and not context.records.empty:
            context.track_records()
        context.verify_conservation()
    return context
