"""Explicit data passed between pipeline steps; reports stay in memory."""

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .paths import INPUT_DIR, OUTPUT_DIR


@dataclass
class PipelineContext:
    input_dir: Path = INPUT_DIR
    output_dir: Path = OUTPUT_DIR
    team_map: Path | None = None
    review_decisions: Path | None = None
    records: pd.DataFrame = field(default_factory=pd.DataFrame)
    reports: dict[str, pd.DataFrame] = field(default_factory=dict)
    candidate_keys: set[str] = field(default_factory=set)
    decisions_by_key: dict[str, str] = field(default_factory=dict)
    review_complete: bool = False
    separated: dict[str, pd.DataFrame] = field(default_factory=dict)
    source_identity: pd.DataFrame = field(default_factory=pd.DataFrame)

    def track_records(self):
        if "pipeline_row_id" not in self.records:
            self.records["pipeline_row_id"] = range(1, len(self.records) + 1)
        columns = [c for c in ("pipeline_row_id", "KEY", "child_KEY") if c in self.records]
        self.source_identity = self.records[columns].copy()

    def verify_conservation(self):
        from pandas.testing import assert_frame_equal

        if self.source_identity.empty:
            return
        combined = pd.concat([self.records, *self.separated.values()], ignore_index=True)
        columns = list(self.source_identity.columns)
        expected = self.source_identity.sort_values("pipeline_row_id").reset_index(drop=True)
        actual = combined[columns].sort_values("pipeline_row_id").reset_index(drop=True)
        assert_frame_equal(expected, actual, check_dtype=False)
        assert combined.pipeline_row_id.is_unique, "A record was archived twice"

    def separate(self, mask, stage, reasons):
        """Move flagged rows to a saved partition; pass only unflagged rows on."""
        if self.source_identity.empty:
            self.track_records()
        if stage in self.separated:
            raise ValueError(f"Stage already separated: {stage}")
        flagged = self.records.loc[mask].copy()
        flagged["flag_stage"] = stage
        flagged["flag_reasons"] = (
            reasons.loc[flagged.index] if isinstance(reasons, pd.Series) else reasons
        )
        flagged["has_flags"] = True
        if flagged.flag_reasons.fillna("").eq("").any():
            raise ValueError("Every separated row must have a flag reason")
        from .flag_levels import annotate

        annotate(flagged)
        self.separated[stage] = flagged
        self.records = self.records.loc[~mask].copy()
        self.verify_conservation()
        print(
            f"{stage}: separated {len(flagged):,} flagged rows; {len(self.records):,} rows continue"
        )

    def save(self, report, filename):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        report.to_csv(self.output_dir / filename, index=False)
