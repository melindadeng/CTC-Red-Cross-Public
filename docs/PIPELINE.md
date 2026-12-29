# Survey pipeline

Each run writes four files of original records and two benchmark tables.

| File | Original entity and partition |
| --- | --- |
| `Interview_1_household_flagged.csv` | One row per household with a household-level flag. |
| `Interview_1_household_unflagged.csv` | One row per household without a household-level flag. |
| `Interview_1_child_flagged.csv` | One row per child with a child flag or inherited household flag. |
| `Interview_1_child_unflagged.csv` | One row per child with neither flag. |

`record_source` is always `household` or `child`. Each file retains only its
entity's source fields, plus pipeline flag/audit columns. Child `KEY` is the
original child identifier; `PARENT_KEY` is its original household link.
`household_KEY` identifies the matched interview and `child_KEY` is a child-ID
alias used for benchmarking. Household `KEY` is the household identifier.
Exact source filenames and CSV row numbers remain available for audit.

Source snapshots are retained during preparation, so shared column names cannot
silently substitute household answers for child answers or vice versa. Each
source record appears exactly once across its entity's two partitions, including
households without children and orphan children. Benchmark exports and the
comparison command below remain available and keep their explicit level schemas.

Use a fresh output directory. A status of `not_fully_assessed` means household checks were incomplete. Review those records before treating them as clean.

## 1. Prepare the inputs

Required files:

```text
data/inputs/
  Interview_1(in)_cleaned.csv       Household interviews
  Interview_1-child_repeat(in).csv Child records
```

If needed, set up Python once:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

If you only have the original household export, put `Interview_1(in).csv` in
`data/inputs/` and run `.venv/bin/python -m pipeline.prepare_input` once.
This optional preparation command can generate its own cleaning audit files;
they are not results of the main pipeline.

## 2. Run the pipeline

From the project folder:

```bash
.venv/bin/python run_pipeline.py --output-dir outputs/separate_entities
```

The runner performs these steps:

| Order | Step | What happens to flagged rows? |
| --- | --- | --- |
| 1 | Prepare and merge | Link household `KEY` to child `PARENT_KEY`; separate interviews over 24 hours and all their children. |
| 2 | Stage 2: duplicate/DOB checks | Separate all rows of spatially implicated interviews, or only implicated child rows for child-specific checks. |
| 3 | Optional human-review annotations | Attach supplied decisions to stage 2 flagged rows. Neither `keep` nor `exclude` automatically restores or deletes a row. |
| 4 | Stage 3: duration | Separate all remaining rows of qualifying short interviews. |
| 5 | Near-duplicate check | Separate fuzzy child matches that passed earlier stages. |
| 6 | Export | Write four entity partitions and two benchmark tables. |

A household with three children produces three merged rows, with household
information repeated beside each child. This is expected. Interviews without
children and children without matching interviews are retained.

## 3. Review the results

Open the four partitions listed above in `outputs/separate_entities/`.
Use `record_source` and `KEY` to identify a record. For children, use
`PARENT_KEY` to find the household. The source file and row columns count the
header as row 1. Prefer identifiers if the inputs have been reordered.

Read `pipeline_status`, `flag_reasons` and `flag_explanation` together.
Flags identify review candidates. Household flags also apply to linked children.
The runner tracks merged rows internally and checks that each appears once.

To compare these partitions to retained lists in `human_labeled/`, run
`.venv/bin/python evaluate_pipeline.py`. Use `--outputs PATH` for a different run
and `--out PATH` for a new report directory. The default report directory is
`outputs/separate_entities/statistics/`. This report includes record-level
comparisons. The benchmark command below uses the two benchmark tables.

## What each check means

### Preparation — interviews over 24 hours

`end − start > 24 hours` flags the interview and all its child rows with
`duration_over_24h`. Exactly 24 hours does not trigger it. This is a review flag,
not confirmation that the interview was a test.

### Stage 2 — duplicates and DOB discrepancies

| Check | Rule |
| --- | --- |
| Similar nearby interviews | Same 50m/100m grid cell or verified team catchment, **and** matches in at least two categories: child DOB, child name, caregiver name, household-head name, address. |
| Repeated child | Same interview, identical child name and DOB; matching sex is not required. |
| Possible twins/triplets | Same interview, identical DOB but different nonblank names; requires review. |
| Supplemental identity match | Matching child name, final DOB, and sex, plus a qualifying device/time pattern below. |
| DOB discrepancy | Conflicting valid day/month/year inputs or `dob1_and_dob2_agree=0`. Missing values alone do not trigger it. |

Supplemental timing patterns: same interview; same device on different days;
consecutive same-device interviews on one day; or different devices within
30 minutes or at least 60 minutes apart. Other timing combinations do not trigger
these supplemental rules. Device ID is only an interviewer proxy.

A later labeled follow-up can lower supplemental review priority. Same-interview
and near-simultaneous duplicates retain standard priority. Lower priority does
not prevent separation. A revisit label alone does not verify household linkage.
Spatial flags separate all interview rows; child-specific flags separate only
implicated children, allowing unrelated siblings to continue.

### Stage 3 — short complete interviews

The interview must last **at least zero but less than two minutes**, with all
five conditions true in records that reached this stage:

1. Adult home: `adult_presence=yes`.
2. A linked child confirmed under two: `confirm_child_over_2y=no`.
3. Caregiver/other adult respondent available: `motherPresent=yes`, or
   `inHome=yes` with adult presence.
4. Linked child data collected: populated `child_KEY`, `record_link_status=matched`.
5. Valid direct GPS (`not_mfd_best_gps` or `mfd1_best_gps`) plus a collection
   requirement/indicator. Inherited coordinates alone do not qualify.

The form derives `motherPresent` from caregiver presence, not only biological
mother presence. Exactly two minutes, missing/negative durations, or missing
conditions do not trigger the flag. Reason: `short_complete_interview`.

### Near-duplicate check — fuzzy child matches

Only remaining child rows participate. It uses resolved `NameB` (with alternative
name-entry fields as fallback), household head, caregiver, and calendar DOB.
Blank/placeholder names provide no evidence.

Candidate name cosine similarity must be at least 0.35. Final scores weight child
name 0.4, household head 0.2, caregiver 0.2, and DOB 0.2. Names use Jaro–Winkler;
DOB similarity decreases with day difference. Missing fields contribute zero.
A score of at least 0.70 flags both child rows with reason `near_duplicate`.
Candidate generation is approximate and not exhaustive all-pairs matching.

## Optional review decisions

To attach decisions, create a CSV with `KEY,decision`, listing each distinct
`KEY` from flagged rows where `flag_stage=stage2` exactly once. Use `keep` or
`exclude` (recommendations only):

```csv
KEY,decision
household-interview-A,keep
household-interview-B,exclude
```

Run `.venv/bin/python run_pipeline.py --output-dir outputs/review_run --review-decisions decisions.csv`.
Decisions annotate the stage 2 flagged rows; they do not reinsert them or affect
unflagged siblings. Without decisions, stage 2 review status remains pending.
No review template is exported.

## Matching limits

- Stage 2 matches exactly after normalizing case, whitespace, and placeholders;
  blanks never match. Fuzzy matching is a separate later step. No geocoding.
- Child matching uses final `dob`, without fallback to unverified dates. The DOB
  discrepancy check flags any day difference, unlike the form's two-day tolerance.
- Spatial categories are aggregated per interview: matching child name and DOB
  may come from different children. Multiple address columns count as one category.
- Grids are approximate local cells, not radius searches or official grids:
  reference latitude 7.35°N, Earth radius 6,371,000m, origin 0°/0°, floor projected
  x/y by cell size. Nearby points across boundaries may not match; wrong GPS needs review.
- Catchment checks require `--team-map teams.csv` on both runs, with unique,
  nonblank `KEY` and verified `team_catchment`. Missing GPS prevents grid matching
  but not mapped catchment matching. Device ID is never substituted for catchment.

## Add or change a step

`pipeline/runner.py` defines the execution order in `STEPS`. Add a module with
`run(context)` under `pipeline/stages/` and insert it in that list. Reusable checks
belong in `pipeline/checks/`.

- `context.records`: current shrinking working dataset.
- `context.reports`: in-memory evidence tables.
- `context.separate(mask, 'stage_name', reasons)`: retain flagged rows in memory,
  attach reasons, and pass only remaining rows on. Reasons may be a string or an
  index-aligned Series. No intermediate CSV is written.
- `pipeline/stages/export_results.py`: the only main-pipeline step that writes CSVs.

Use `context.separate` instead of dropping rows. Preserve `pipeline_row_id`, `KEY`,
and `child_KEY`; the runner checks identities and prevents double-counting/loss.
Combine a stage's reasons before separation. Add plain-language explanations for
new reason codes in `export_results.EXPLANATIONS`.

Override folders with `--input-dir PATH` and `--output-dir PATH`.

## Household and child flag levels and benchmarking

Merged rows now retain `hh_flagged`, `child_flagged`, `hh_flag_reasons`, and
`child_flag_reasons`. Interview duration and spatial flags are household-level;
DOB, repeated-child and fuzzy-child flags are child-level. Household evidence
propagates to linked children, including children separated at earlier stages.
A child-specific flag does not reject its household or siblings. `flag_stage`
continues to identify the first separating stage, and `has_flags` describes row
partition membership; scoped reasons may also include later household evidence.

Stage 3 evaluates duration/completeness against all original merged rows, including
archived children. Only current rows move to its partition. This prevents early
child-specific separation from hiding household completeness evidence. This can
change flags relative to older runs that checked duration on remaining rows only.
Child-specific matching still runs on remaining rows, as before.

Exports also include:

- `Interview_1_household_benchmark.csv`: one row per nonblank household `KEY`,
  flagged only for household reasons. A household without a positive flag is
  `not_fully_assessed` if the full household assessment did not run. Assessment
  refers to configured checks; team-catchment matching still requires a team map.
- `Interview_1_child_benchmark.csv`: one row per nonblank `child_KEY`, with own
  child evidence and inherited household evidence. Either makes it flagged.

Compare a fresh completed run against human retained lists:

```bash
.venv/bin/python -m pipeline.benchmark \
  --outputs outputs/separate_entities \
  --human-dir human_labeled \
  --out outputs/level_comparison
```

Use a new comparison output directory. The report contains household and child
precision, recall and unflagged agreement (percentages), confusion counts, and
unassessed counts. Unknown household outcomes are excluded from denominators;
zero denominators produce blank metrics. Human child IDs are reconstructed as
`KEY/child_repeat[child_index]`, checked for uniqueness and source coverage.
This assumes human `child_index` preserves original repeat numbering. Human-file
absence is a proxy for removal, not proof of rejection: confirm eligibility,
population and cleaning criteria before interpreting these as accuracy metrics.
Do not use old partition outputs with the new comparison command: regenerate the
level-specific exports in a fresh output folder first.

The benchmark tables use the same household and child source labels as the partitions.
