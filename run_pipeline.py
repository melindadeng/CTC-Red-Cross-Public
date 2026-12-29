"""Command-line entry point. Pipeline order is defined in pipeline/runner.py."""

import argparse
from pathlib import Path

from pipeline.context import PipelineContext
from pipeline.paths import INPUT_DIR, OUTPUT_DIR
from pipeline.runner import run_pipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--team-map", type=Path, help="CSV: unique KEY and team_catchment")
    parser.add_argument(
        "--review-decisions", type=Path, help="CSV: candidate KEY and decision (keep/exclude)"
    )
    args = parser.parse_args()
    run_pipeline(PipelineContext(**vars(args)))


if __name__ == "__main__":
    main()
