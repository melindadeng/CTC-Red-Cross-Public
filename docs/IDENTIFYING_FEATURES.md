# Duplicate detection using identifying details only

The goal is to suggest photos of the same physical document using names, dates,
and annotations on the card. Shared printed forms, blank cells, vaccination
labels, and photographic backgrounds are not identifying evidence. Identical
photos and whole-image similarity do not independently trigger a flag in this
workflow. Similar handwriting is still evidence for review, not proof of identity.

## Implementation

`identifying_feature_duplicates.py` matches SIFT descriptors only inside
reviewer-selected identifying regions and only against the same feature category
(name to name, date to date, annotation to annotation). RANSAC checks geometric
consistency. By default, at least two categories must each contribute at least
four inliers, with at least 12 inliers overall, 60% inlier ratio, and 5% coverage
relative to the reviewed region areas. These are provisional thresholds.
Complete-link grouping additionally requires every pair to pass its thresholds
and the identifying-feature evidence gate. Exact-file hashes do not bypass it.

This is not automatic handwriting recognition or text interpretation. SIFT cannot
reliably distinguish handwriting from printed labels without guidance. For that
reason, the new method requires reviewed regions and never falls back to the
whole photo. Select tight areas containing filled-in identifying details, avoiding
printed labels, grid lines, standard vaccine names, backgrounds, and empty boxes.
Residual printed content can still produce false matches. Tiny or low-detail
regions may not provide enough SIFT evidence and remain unassessed.

## Prepare a sample

Run the [photo sorter](COMPUTER_VISION.md#running-it) first. From the repository
root, choose a small sample size between two and the number of sorted cards.
The example uses 48. Comparisons grow quadratically with sample size.

```sh
.venv/bin/python computer_vision/identifying_feature_duplicates.py --sample-size 48
```

This samples only rows marked `card` in `photo_classification.csv` with seed 42.
It creates `sample_manifest.csv` and `identifying_regions.csv` under
`outputs/duplicate_review/`. For a custom sample, place a CSV with columns
`file,KEY,child_KEY,photo_type` at that manifest path and use `--prepare-regions`
instead of `--sample-size 48`. Use unique filenames from `media_clean/`.
Existing sheets are protected against overwrites.

Edit `identifying_regions.csv` locally. There are three rows per photo. Add
rows for additional regions if needed. Leave unreadable details unreviewed.

Fill in these columns for usable regions:

- `file`: photo filename, as provided.
- `feature`: `name`, `date`, or `annotation`.
- `x0,y0,x1,y1`: normalized rectangle coordinates from 0 to 1, relative to the
  EXIF-oriented image. Top-left is `(0,0)`, bottom-right is `(1,1)`.
- `reviewed`: `true` only when the rectangle contains the intended identifying
  detail. Coordinates alone do not establish semantic verification.
- `notes`: optional explanation.

Example: a handwritten name in the rectangle spanning 20–65% of the image width
and 30–38% of its height uses `x0=.20,y0=.30,x1=.65,y1=.38`.

## Match and group

Run the matcher after marking regions. The second command reads its pair report.

```sh
.venv/bin/python computer_vision/identifying_feature_duplicates.py
.venv/bin/python computer_vision/conservative_duplicate_groups.py \
  --strong-inliers 20 --strong-ratio .75 --strong-coverage .10 \
  --possible-inliers 12 --possible-ratio .60 --possible-coverage .05
```

These explicit grouping thresholds are provisional. Under `outputs/duplicate_review/`,
inspect `identifying_feature_review/pair_review.csv` for evidence and assessment
status. Keep cases with insufficient evidence separate from confirmed negatives.
Review the PDFs and CSVs in `identifying_feature_groups/` before accepting any
groups. The PDFs contain full photos. Keep the entire review folder private.

For another run choose fresh output paths with `--out` and pass the new
pair report to grouping with `--csv`. Use `--help` for input overrides.
