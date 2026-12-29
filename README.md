# CTC Red Cross | Survey and vaccine card review

The [survey pipeline](#survey-review) checks household and child records for possible duplicates, inconsistent birth dates and unusually short interviews. It exports flagged and unflagged records separately for each group. You can [compare the results with records retained during manual review](#compare-with-reviewer-decisions).

The [photo tools](#photo-review) sort vaccine card images and identify circled doses, photos showing multiple cards and possible duplicate documents. They use a separate merged survey export and can run independently of the survey pipeline.

## In this guide

- [Run the survey pipeline](#survey-review)
- [Compare pipeline results with manual review](#compare-with-reviewer-decisions)
- [Explore the photo pilot findings](#photo-review)
- [Try the photo tools](#try-the-photo-tools)

## Survey review

The pipeline reads two local CSVs, one for household interviews and one for children. No upload is required.

### Setup

Run these commands from the folder containing `run_pipeline.py`. The examples use Python 3.13. Reactivate the environment each time you open a new terminal.

<details>
<summary>macOS or Linux</summary>

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

</details>

<details>
<summary>Windows PowerShell</summary>

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

</details>

### Prepare the CSVs

Save both exports in `data/inputs/` as UTF-8 CSVs with one header row. Keep the original column names and preserve IDs as text.

```text
data/
└── inputs/
    ├── Interview_1(in)_cleaned.csv       Household interviews
    └── Interview_1-child_repeat(in).csv  Child records
```

Each file needs a unique `KEY` for every row. A child's `PARENT_KEY` links to the household's `KEY`. Multiple children can share the same `PARENT_KEY`.

<details>
<summary>Prepare a raw or combined export</summary>

If you have the raw household export, save it as `data/inputs/Interview_1(in).csv`. Run the following command once to create the cleaned household file.

```sh
python -m pipeline.prepare_input
```

If you have one combined spreadsheet, request the two original exports or split it using the original IDs. Keep one row per interview and one per child. Include households without children.

</details>

<details>
<summary>Column names, formats and survey codes</summary>

When adapting another export, match these case-sensitive field names.

| File | Purpose | Columns |
|---|---|---|
| Household | Interview ID, timing and visit details | `KEY`, `start`, `end`, `deviceid`, `interview_type`, `interview_type_1`, `interview_type_2`, `correct_hh` |
| Household | Names, address and respondent availability | `hoh_name`, `motherName`, `full_address_single`, `adult_presence`, `motherPresent`, `inHome` |
| Household | Location and GPS collection | `best_gps_for_this_dwelling`, `not_mfd_best_gps`, `mfd1_best_gps`, `require_gps_collection`, `mfd_gps_taken`, `revisit_mfd_gps_taken` |
| Child | Child ID and household link | `KEY`, `PARENT_KEY` |
| Child | Names, age and birth date checks | `NameB`, `childName1`, `childName2`, `sex`, `dob`, `dob1_and_dob2_agree`, `confirm_child_over_2y` |

- Use ISO 8601 timestamps such as `2026-09-01T09:15:00+01:00` for `start` and `end`. Keep GPS coordinates in latitude–longitude order.
- Preserve survey codes. For example, `dob1_and_dob2_agree` uses `1` for agreement and `0` for disagreement. Keep any separate day, month and year fields for dates of birth so the pipeline can compare repeated entries.

</details>

### Run the checks

```sh
python run_pipeline.py --output-dir outputs/separate_entities
```

Use a fresh output folder for each run.

### Review flagged records

Open the flagged files in `outputs/separate_entities/`.

| File | What to review |
|---|---|
| `Interview_1_household_flagged.csv` | Read `flag_explanation` for each household. Use `KEY` to locate the original interview. |
| `Interview_1_child_flagged.csv` | Check whether the reason applies to the child or comes from the household. `PARENT_KEY` links back to the household. |

Each file has a corresponding `_unflagged.csv`. Check `pipeline_status` in these files. A record marked `not_fully_assessed` still needs review. The two additional `_benchmark.csv` files summarize flags for comparison.

<details>
<summary>Team catchments and reviewer annotations</summary>

For a team catchment check, add `--team-map teams.csv` to the run command. For a second pass with reviewer annotations, see [review decisions and required columns](docs/PIPELINE.md#optional-review-decisions). The [survey guide](docs/PIPELINE.md) also explains each check and its limitations.

</details>

## Key findings and next steps

### Compare with reviewer decisions

**The pipeline was more conservative than reviewers about accepting records.** Reviewers retained 64.40% of households with every row flagged and 63.85% of flagged children. Automatically excluding flagged records would have removed many that passed manual review.

For children, we compared pipeline flags with the records reviewers kept. We treated absence from the retained list as removal. Differences in eligibility or mismatched IDs can also explain omissions.

| Measure | Result | Interpretation |
|---|---:|---|
| Agreement | 64.46% | The pipeline and reviewers agreed on 11,400 of 17,686 children. |
| Recall | 81.52% | The pipeline flagged 3,154 of the 3,869 children missing from the retained list. |
| Precision | 36.15% | Of 8,725 flagged children, 3,154 were missing from the retained list. |

<details>
<summary>Full household and child results</summary>

The original benchmark grouped households by the number of linked rows flagged. The current pipeline evaluates households and children separately, so totals may differ on a new run.

| Original pipeline result | Total | Kept by reviewers | Absent from retained list |
|---|---:|---:|---:|
| Households with no rows flagged | 161,678 | 155,966 (96.47%) | 5,712 (3.53%) |
| Households with all rows flagged | 9,502 | 6,119 (64.40%) | 3,383 (35.60%) |
| Households with some rows flagged | 112 | 93 (83.04%) | 19 (16.96%) |
| Unflagged children | 8,961 | 8,246 (92.02%) | 715 (7.98%) |
| Flagged children | 8,725 | 5,571 (63.85%) | 3,154 (36.15%) |

</details>

<details>
<summary>Compare your results with manually reviewed records</summary>

Save the records reviewers kept in `human_labeled/hh_clean_final.csv` and `human_labeled/child_clean_final.csv`. Use the same survey population and preserve the original child numbering in `child_index`. Set `--outputs` to the folder from your pipeline run.

```sh
python evaluate_pipeline.py --outputs outputs/separate_entities
```

Open `outputs/separate_entities/statistics/pipeline_statistics.csv` and the accompanying disagreement files. Use `--out outputs/comparison_2` if the report directory already exists. The [survey guide](docs/PIPELINE.md) covers the separate benchmark exports.

</details>

### Photo review

We piloted three ways to review vaccine card photos. The sorter performed well on accepted images. Detecting circled doses and duplicate documents still requires manual review.

#### Sorting vaccine cards

Of 7,656 survey photos, 260 showed something other than a vaccine card. We trained the sorter on 853 manually labeled images. **All 270 randomly sampled photos from the accepted set showed vaccine cards.** Sampling rejected and uncertain photos would help estimate how many valid cards the sorter missed.

#### Finding circled doses

We labeled 169 photos over two rounds to identify cards with Penta 1, Penta 3 and the first measles dose (MCV1) all circled in pen. The model flagged **314 of 1,942 cards (16%)**.

Of 100 randomly selected photos, reviewers could assess 88. The model classified 82 correctly (**93% accuracy**), but found only four of the ten photos with all three doses circled (**40% recall**). All four flags were correct. The six missed cases suggest the model undercounted affected cards.

#### Identifying duplicate documents

The current pilot compares handwritten names, dates and annotations to identify photos of the same card. Shared printed layouts can make different cards look alike, while changes in angle, lighting and cropping can obscure matches.

An earlier pilot grouped 20 of 48 photos into nine possible matches. Reviewers confirmed five groups, found three that mixed different documents and left one unresolved. **Five of eight resolved groups were confirmed (62.5%).** The current method still needs its own benchmark.

**Next steps** — Label more examples across devices and lighting conditions, especially cards with circled doses. Link photo findings to household and child IDs so reviewers can check them alongside survey flags.

## Try the photo tools

Start with the sorter, then choose any follow-up check. **Rerunning the sorter replaces `media_clean/`, `media_rejected/` and `media_review/`.** Keep originals and review notes separate.

<details>
<summary>Set up and sort photos</summary>

Install the photo dependencies in the [project environment](#setup). The sorter downloads the image model on its first run.

```sh
python -m pip install -r requirements-vision.txt
```

Place the following files and folder in the repository root.

| Item | Required contents |
|---|---|
| `media_raw/` | Original photos with lowercase `.jpg` extensions |
| `Interview_1_merged_cleaned.csv` | An export with `KEY`, `child_KEY`, `deviceid`, `photo_dob`, `photo_penta`, `photo2_penta` and `photo_measles`. Request this file separately from the survey pipeline outputs. |
| `photo_labels.csv` | A reviewed sample with columns `file,label`. Use exact filenames and include examples of both `card` and `not_card`. Use `unsure` for ambiguous photos. |

```sh
python computer_vision/sort_card_photos.py
```

Open `photo_classification.csv` for the decision on each image. The sorter copies accepted cards to `media_clean/`, rejected images to `media_rejected/` and uncertain cases to `media_review/` for manual review.

</details>

<details>
<summary>Check sorting quality</summary>

Run `python computer_vision/make_benchmark_sample.py` with at least 270 automatically accepted cards. Inspect `benchmark_photos/` and complete `benchmark_labels.csv`.

</details>

<details>
<summary>Find circled doses</summary>

Allow 350 eligible Penta or measles photos for two rounds and a benchmark. Keep filenames unchanged and enter `yes`, `no` or `unsure` in `my_label`. Back up completed sheets before repeating a round.

1. Run `python computer_vision/find_circled_candidates.py` and complete `circled_round1_labels.csv`. Include both positive and negative examples.
2. Run `python computer_vision/circled_next_round.py 2` and complete `circled_round2_labels.csv`.
3. Run `python computer_vision/circled_score_all.py` to generate `circled_card_results.csv`.
4. Complete `circled_benchmark_labels.csv` without consulting the predictions. Run `python computer_vision/circled_benchmark_accuracy.py` to measure agreement.

</details>

<details>
<summary>Find duplicate documents</summary>

Run `python computer_vision/identifying_feature_duplicates.py --sample-size 48`. Mark the regions in `outputs/duplicate_review/identifying_regions.csv`, then follow the [matching and grouping commands](docs/IDENTIFYING_FEATURES.md#match-and-group). Confirm proposed groups using the review PDFs.

</details>

See the [multi-card instructions](docs/COMPUTER_VISION.md#multiple-cards-in-one-photo) to find photos showing multiple cards.
