# Vaccine card photo review

Provide a local `Interview_1_merged_cleaned.csv` at the repository root with
`KEY`, `child_KEY`, `deviceid` and the photo filename columns below.
Place the corresponding images in `media_raw/` and provide manually reviewed
labels in `photo_labels.csv`. Keep all data and generated files private.

| Column | What the photo shows |
|---|---|
| `photo_dob` | Child information page (date of birth) |
| `photo_penta`, `photo2_penta` | Penta vaccine pages |
| `photo_measles` | Measles vaccine page |

The first script uses CLIP to create image embeddings and logistic regression
to sort photos. Review uncertain predictions manually. Complete each label
sheet before continuing to the next round. The circled-dose classifier looks
for three circled doses on a single photo. A card split across images may
be missed. A flag is a prompt for human review.

## Running it

Run these commands from the repository root after [creating the environment](../README.md#setup). Keep media, labels and the merged input at the root.

```
.venv/bin/python -m pip install -r requirements-vision.txt

.venv/bin/python computer_vision/sort_card_photos.py              # Task 1: sort photos
.venv/bin/python computer_vision/make_benchmark_sample.py         # Task 1: benchmark sample

.venv/bin/python computer_vision/find_circled_candidates.py       # Task 2: round 1
.venv/bin/python computer_vision/circled_next_round.py 2          # Task 2: round 2
.venv/bin/python computer_vision/circled_score_all.py             # Task 2: score everything + benchmark sample
.venv/bin/python computer_vision/circled_benchmark_accuracy.py    # Task 2: accuracy on the benchmark
```

Complete the label sheets between rounds of the circled-dose workflow. The first run of `sort_card_photos.py` computes the CLIP embeddings, which takes a few minutes. Later runs use the cache.


## Multiple cards in one photo

For the separate multi-card review, run `.venv/bin/python computer_vision/find_multi_card_candidates.py` after creating embeddings. Label the candidates before running `.venv/bin/python computer_vision/multi_card_next_round.py 2`.

## Duplicate documents across photos

After sorting, use the [identifying feature workflow](IDENTIFYING_FEATURES.md)
to sample rows marked `card` from `photo_classification.csv` and compare the
corresponding images in `media_clean/`. Reviewers mark regions before matching
and confirm any suggested groups. This step needs no circled-dose labels.
It writes private reports under `outputs/duplicate_review/` and leaves survey
flags and the sorted photos unchanged.
