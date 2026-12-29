"""Accuracy of the "5PP doses circled" classifier, measured on the benchmark sample.

Compares the hand labels in circled_benchmark_labels.csv (100 random photos the classifier
decided on its own, labelled without seeing its answers) with the classifier's decisions
in circled_photo_results.csv. Photos labelled unsure are left out.
"""

from pathlib import Path

import pandas as pd
from scipy.stats import beta  # used to work out the 95% range for each percentage

# Resolve the repository root independently of the working directory.
base_dir = Path(__file__).resolve().parents[1]

#  hand labels for the 100 benchmark photos (yes / no / unsure)
benchmark = pd.read_csv(base_dir / "circled_benchmark_labels.csv")

# The classifier's decision for every penta and measles photo, looked up by file name
results = pd.read_csv(base_dir / "circled_photo_results.csv").set_index("file")

# Tidy my labels (remove stray spaces, make lowercase) so "Yes " and "yes" count the same
benchmark["my_label"] = benchmark["my_label"].astype(str).str.strip().str.lower()

# Put the classifier's answer next to my answer for each benchmark photo
benchmark["model"] = benchmark["file"].map(results["circled"])


def confidence_range(hits, total):
    """95% Clopper-Pearson range for a proportion.

    With a small sample the true percentage could be higher or lower than what we measured;
    this gives the range it most likely falls in.
    """
    low = beta.ppf(0.025, hits, total - hits + 1) if hits > 0 else 0.0
    high = beta.ppf(0.975, hits + 1, total - hits) if hits < total else 1.0
    return f"{low:.0%}-{high:.0%}"


# How many benchmark photos there are, and how I labelled them
print(f"Benchmark photos: {len(benchmark)}")
print(benchmark["my_label"].value_counts().to_string())
print()

# Table comparing my labels with the classifier's answers
print("Hand label (rows) vs classifier (columns):")
print(pd.crosstab(benchmark["my_label"], benchmark["model"]).to_string())
print()

# Only use the photos I could clearly judge; unsure ones have no right answer to compare with
judged = benchmark[benchmark["my_label"].isin(["yes", "no"])]

# Count the four possible outcomes
true_pos = (
    (judged["my_label"] == "yes") & (judged["model"] == "yes")
).sum()  # circled, and it said circled
false_pos = (
    (judged["my_label"] == "no") & (judged["model"] == "yes")
).sum()  # not circled, but it said circled
false_neg = (
    (judged["my_label"] == "yes") & (judged["model"] == "no")
).sum()  # circled, but it missed it
true_neg = (
    (judged["my_label"] == "no") & (judged["model"] == "no")
).sum()  # not circled, and it said not circled
n = len(judged)

print(f"Judged yes/no: {n} (unsure left out)")

# Accuracy: out of all photos, how many it got right
print(
    f"Accuracy:  {(true_pos + true_neg) / n:.0%}  ({true_pos + true_neg}/{n}, 95% range {confidence_range(true_pos + true_neg, n)})"
)

# Precision: out of the photos it flagged as circled, how many really were
print(
    f"Precision: {true_pos / (true_pos + false_pos):.0%}  ({true_pos}/{true_pos + false_pos}, 95% range {confidence_range(true_pos, true_pos + false_pos)})"
)

# Recall: out of the photos that really were circled, how many it found
print(
    f"Recall:    {true_pos / (true_pos + false_neg):.0%}  ({true_pos}/{true_pos + false_neg}, 95% range {confidence_range(true_pos, true_pos + false_neg)})"
)

# How common circled cards are, based on my labels for this random sample
print(
    f"Share of photos circled: {(true_pos + false_neg) / n:.0%}  (95% range {confidence_range(true_pos + false_neg, n)})"
)
